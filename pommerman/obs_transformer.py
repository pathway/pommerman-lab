from pommerman import constants
from pommerman import pomsettings
from pommerman import utility
from gym import spaces
import numpy as np

from stats_help import *


def get_maybe_int_or_value(b):
    if type(b)==int: return b
    return b.value

class ObsTransformer(object):
    @staticmethod
    def featurize_full(obs):
        board = obs["board"].reshape(-1).astype(np.float32)
        bomb_blast_strength = obs["bomb_blast_strength"].reshape(-1) \
            .astype(np.float32)
        bomb_life = obs["bomb_life"].reshape(-1).astype(np.float32)
        position = utility.make_np_float(obs["position"])
        ammo = utility.make_np_float([obs["ammo"]])
        blast_strength = utility.make_np_float([obs["blast_strength"]])
        can_kick = utility.make_np_float([obs["can_kick"]])

        teammate = utility.make_np_float([obs["teammate"].value])
        enemies = utility.make_np_float([e.value for e in obs["enemies"]])
        return np.concatenate(
            (board, bomb_blast_strength, bomb_life, position, ammo,
             blast_strength, can_kick, teammate, enemies))

    @staticmethod
    def _center_sub_board(fullboard, board_size, viewsize, x, y,padval=1):
        #padval = 1  # padval 1 = rigid
        #  this doesnt work?: int(constants.Item.Rigid)  # Rigid
        short_rowpad = np.full((viewsize, board_size), padval)
        long_colpad = np.full((board_size + viewsize * 2, viewsize), padval)

        row_padded = np.concatenate((short_rowpad, fullboard, short_rowpad), axis=0)
        all_padded = np.concatenate((long_colpad, row_padded, long_colpad), axis=1)

        # print( obs["position"] )
        # print(all_padded)

        xstart = viewsize + x - viewsize
        xend = viewsize + x + viewsize + 1
        ystart = viewsize + y - viewsize
        yend = viewsize + y + viewsize + 1

        # print(xstart,xend,ystart,yend)
        part_board = all_padded[xstart:xend, ystart:yend]
        return part_board

    ''' centering '''
    @staticmethod
    def center_board(allboards, board_size, viewsize, x, y):
        subboards={}
        for key in allboards.keys():
            if key=='main': padval=1
            else: padval=0
            subboards[key] = ObsTransformer._center_sub_board(allboards[key],board_size,viewsize,x,y,padval)
        return subboards

    @staticmethod
    def load_obs():
        import pickle
        f = open('fullobs.pkl', 'rb')
        res = pickle.load(f)
        f.close()
        res['step_count']=1
        return res

    @staticmethod
    def save_obs(full_obs):
        import pickle
        print(full_obs)
        f = open('fullobs.pkl', 'wb')
        pickle.dump(full_obs, f)  # dump data to f
        f.close()


    @staticmethod
    def get_named_layers_from_board(full_obs, allboards, center):
        layer = {}

        #self.save_obs(full_obs)
        for key in allboards.keys(): 
            if type(allboards[key])==list: allboards[key]=np.array(allboards[key])

        board = allboards['main']

        # fog
        ll = board == constants.Item.Fog.value
        #print(ll)
        layer['Fog'] = ll.astype(int)
        layer['visible'] = 1 - ll.astype(int)
        fog=layer['Fog']
        vis=layer['visible']

        bomb_blast_strength_board = allboards['bomb_blast_strength']/2.0
        bomb_life_empty = (allboards['bomb_life']>0).astype(int)
        bomb_life_board = bomb_life_empty * (1.0 - (allboards['bomb_life']/10.0))

        #with np.printoptions(precision=2, suppress=True):
        #    print(bomb_life_board)
        #    print(bomb_blast_strength_board)

        # values like blast and life: (-1=unknown,0=min,1=max)
        # binary: (-1=no,0=unknown,1=yes)

        # convert 1/0 rep into -1,0,1 rep for binaries
        def convrt(el):
            return el.astype(int) #  vis * ( (el.astype(int)*2)-1 )

        # agents -- this one makes no sense
        ll = board == constants.Item.AgentDummy.value; layer['AgentDummy'] = convrt(ll)
        ll = board == constants.Item.Agent0.value; layer['Agent' + str(constants.Item.Agent0.value)] = ll.astype(int)
        ll = board == constants.Item.Agent1.value; layer['Agent' + str(constants.Item.Agent1.value)] = ll.astype(int)
        ll = board == constants.Item.Agent2.value; layer['Agent' + str(constants.Item.Agent2.value)] = ll.astype(int)
        ll = board == constants.Item.Agent3.value; layer['Agent' + str(constants.Item.Agent3.value)] = ll.astype(int)

        layer['ENEMY'] = np.zeros_like(board, dtype=np.int64)
        #print(full_obs['enemies'])
        for e in full_obs['enemies']:
            # ignore dummy agent
            if get_maybe_int_or_value(e)!=9: layer['ENEMY'] += layer['Agent' + str(get_maybe_int_or_value(e))]

        #print(layer['ENEMY'])

        # assuming agent in middle
        sidelen = board.shape[0]
        layer['SELF'] = np.zeros_like(board, dtype=np.int64)
        if center: layer['SELF'][ sidelen//2 ][  sidelen //2 ] = 1
        else: layer['SELF'][ full_obs['position'][0] ][ full_obs['position'][1] ] = 1

        layer['ALLY'] = np.zeros_like(board, dtype=np.int64)
        if get_maybe_int_or_value(full_obs['teammate']) != 9: # not the dummy
            layer['ALLY'] += layer['Agent' + str(get_maybe_int_or_value(full_obs['teammate']))]

        # basics
        ll = board == constants.Item.Passage.value; layer['Passage'] = convrt(ll)
        ll = board == constants.Item.Wood.value; layer['Wood'] = convrt(ll)
        ll = board == constants.Item.Rigid.value; layer['Rigid'] = convrt(ll)

        # should it have bomb?

        # bomb-related
        # change this
        ll = bomb_blast_strength_board > 0  # board == constants.Item.Bomb.value
        layer['Bomb'] = convrt(ll)  # create binary layer with bomb position
        # doing it this way does not suffer from confusion if agent is on top of bomb
        # in which case board does not show the bomb

        # add these to board...?
        layer['bomb_blast_strength'] = bomb_blast_strength_board
        layer['bomb_life'] = bomb_life_board

        ll = board == constants.Item.Flames.value; layer['Flames'] = convrt(ll)

        # powerup
        ll = board == constants.Item.Kick.value; layer['power_kick'] = convrt(ll)

        ll = board == constants.Item.ExtraBomb.value;layer['power_ExtraBomb'] = convrt(ll)
        ll = board == constants.Item.IncrRange.value; layer['power_IncrRange'] = convrt(ll)
        layer['power_nonkick'] = convrt(layer['power_ExtraBomb'] + layer['power_IncrRange'])

        # dedicated layers for state
        #print('blast_strength',full_obs['blast_strength'])
        layer['aux__can_kick']= np.full_like(board,dtype=np.int64, fill_value=int(full_obs['can_kick']) )
        layer['aux__blast_strength']= np.full_like(board,dtype=np.float32, fill_value=float(full_obs['blast_strength']-1.0)/3.0 ) # 0 to 1.0
        layer['aux__ammo']= np.full_like(board,dtype=np.float32, fill_value=float(full_obs['ammo'])/10.0 ) # 0 to 10

        xx,yy = stats_help.coordconv(board,)

        layer['aux__x']= xx #np.full_like(board,dtype=np.float32, fill_value=float(full_obs['position'][0])/10.0 ) # 0 to 10
        layer['aux__y']= yy #np.full_like(board,dtype=np.float32, fill_value=float(full_obs['position'][1])/10.0 ) # 0 to 10

        layer['aux__steps_full']= np.full_like(board,dtype=np.float32, fill_value=float(full_obs['step_count'])/800.0 ) # 0 to 10
        layer['aux__steps_chunk25']= np.full_like(board,dtype=np.float32, fill_value=(float(full_obs['step_count'])//25)/32.0 ) # 0 to 10; 32*25 = 800 which is max_steps
        layer['aux__steps_mod25']= np.full_like(board,dtype=np.float32, fill_value=(float(full_obs['step_count']) % 25)/24.0 ) # 0 to 10

        #print('STEP COUNT:',full_obs['step_count'])

        # Funky aux layer special values -- dont like
        '''
        layer['AUX'] = np.zeros_like(board, dtype=np.int64)
        layer['AUX'][0][0] = full_obs['ammo']
        layer['AUX'][1][0] = full_obs['can_kick']
        layer['AUX'][2][0] = full_obs['blast_strength']
        layer['AUX'][3][0] = full_obs['position'][0]
        layer['AUX'][4][0] = full_obs['position'][1]
        '''
        return layer

    @staticmethod
    def layer_keys_agent():
        return  ['Fog', 'SELF',  'ENEMY', 'ALLY', #4
                  'Wood', 'Rigid', 'power_kick', 'power_nonkick', #8
                  'Flames', 'Bomb', 'bomb_blast_strength','bomb_life', #12
                  'aux__can_kick','aux__blast_strength','aux__ammo', 'aux__x', #16
                  'aux__y','aux__steps_full','aux__steps_chunk25','aux__steps_mod25'  #20
                  ]

    def layer_keys__futron_clear():
        ''' which layers should futron zero out?'''
        return ['Fog','aux__can_kick','aux__blast_strength','aux__ammo','aux__steps_full','aux__steps_chunk25','aux__steps_mod25']
        # 'aux__x', 'aux__y'
        # decided to keep these

    @staticmethod
    def layer_keys_futron():
        return  [
                  'Flames', 'Bomb', 'bomb_blast_strength','bomb_life',
                  ]
    @staticmethod
    def layer_keys_futron22():
        return  [
                  'Flames0', 'Bomb0', 'Flames1', 'Bomb1',
                  ]

    @staticmethod
    def layer_keys_futron24():
        return  [
                  'Flames0', 'Flames1', 'Flames2-5', 'Flames5-15',
                  ]


    @staticmethod
    def layerize_board(layer):

        finals = ObsTransformer.layer_keys_agent()


        # start with first layer...
        firstlayer = finals.pop(0)
        res =np.expand_dims(layer[firstlayer],axis=0)
        for ff in finals:
            res = np.concatenate( (res,  np.expand_dims(layer[ff],axis=0)),axis=0 )
        return res


        # alive?

        # Position: (1,2)
        #
        # POWERS --
        # Ammo: int
        # Can Kick: flag
        # Blast strength: int (this agent)
        #
        # AGENTS ---
        # Enemies: list of ids
        # Teammate: id of teammate
        # Alive: list of ids




        # -- grid stats
        # Board
        # Bomb Life: grid
        # Bomb Blast Strength: grid

        # -- This agent ----
        # Position: (1,2)
        #
        # POWERS --
        # Ammo: int
        # Can Kick: flag
        # Blast strength: int (this agent)
        #
        # AGENTS ---
        # Enemies: list of ids
        # Teammate: id of teammate
        # Alive: list of ids



        # Alive: [10,11,12,13]

        #print(layer)


    @staticmethod
    def clear_futron_layers(obs):
        keys = ObsTransformer.layer_keys_agent()
        futron_clear_keys = ObsTransformer.layer_keys__futron_clear()
        for k in keys:
            if k in futron_clear_keys:
                lay=keys.index(k)
                obs[:, :, lay]=0
                # note this clears a single moment-layer (20), not full stack (44)
        return obs


    @staticmethod
    def featurize_global_board(obs):
        res = ObsTransformer.featurize_partial(obs,strat="board_3d")
        res = res['allboards']
        return res

    '''
    '''



    @staticmethod
    def featurize_partial(obs,center=False):
        #print( obs["position"], obs["board"] )

        #print('featurize_partial',obs)
        #import traceback
        #traceback.print_exc()
        #print('featurize_partial',obs['board'])

        fullboard = obs["board"]
        board = fullboard
        allboards={}
        allboards['main']=board
        allboards['bomb_blast_strength']=obs["bomb_blast_strength"]
        allboards['bomb_life']=obs["bomb_life"]


        # PLAYER-SPECIFIC non-board-shaped inputs
        position = utility.make_np_float(obs["position"])       # TODO: add crosshair layer for self
        ammo = utility.make_np_float([obs["ammo"]])
        blast_strength = utility.make_np_float([obs["blast_strength"]])
        can_kick = utility.make_np_float([obs["can_kick"]])

        #print(obs)
        #print(obs["teammate"])
        teammate = utility.make_np_float([ get_maybe_int_or_value(obs["teammate"]) ])
        enemies = utility.make_np_float([ get_maybe_int_or_value(e) for e in obs["enemies"]])  # TODO: add crosshair layer for enemies?

        # print(part_board)
        # this setting should not be hidden away like this -- pass as arg
        if center:
            # PLAYER-SPECIFIC non-board-shaped inputs
            x = obs["position"][0]
            y = obs["position"][1]

            centered_allboards = ObsTransformer.center_board(allboards,constants.BOARD_SIZE,
                int(pomsettings.pomset.args.preproc_center_viewsize), x, y)
            allboards = centered_allboards

        layers = ObsTransformer.get_named_layers_from_board(obs, allboards,center)
        allboards = ObsTransformer.layerize_board( layers )

        allboards = allboards.transpose(1, 2, 0) # put channels at the end for tensorflow

        #allboards_flat = allboards.reshape(-1).astype(np.float32)   # can we avoid flattening here?

        return {'allboards':allboards, 'position': position, 'attribs': np.array([ ammo, blast_strength, can_kick]).reshape(-1).astype(np.float32), 'teammate':teammate, 'enemies': enemies} #, layers


    @staticmethod
    def concat(a):
        return np.concatenate( (a['allboards'], a['position'], a['attribs'],a['teammate'], a['enemies']) )



    @staticmethod
    def get_shape_of( outputs ):
        pass


    @staticmethod
    def obs_space_shape():
        res = ObsTransformer.obs_example()
        return res.shape

    @staticmethod
    def obs_example():
        sample_obs = ObsTransformer.load_obs()
        res = ObsTransformer.obs_preproc_strategy(sample_obs,strat='board_3d')
        return res


    @staticmethod
    def obs_preproc_strategy(state, strat="identity"):
        if strat == "identity": return state
        if strat=="partial_flat":
            res = ObsTransformer.featurize_partial(state)
            res = ObsTransformer.concat(res)
            return res
        if strat=="board_3d":
            res = ObsTransformer.featurize_partial(state)
            res = res['allboards']
            return res
        return state


    @staticmethod
    def obs_space_shape_detailed():
        # transform sample data, to get shape.
        # seems weird but easier/more agile than trying to figure out the shape otherwise.
        sample_obs = ObsTransformer.load_obs()
        res = ObsTransformer.obs_preproc_strategy(sample_obs,strat="board_3d")
        space = spaces.Box(low=0.0,high=1.0,shape=res.shape)
        return space

    @staticmethod
    def obs_space_shape_detailed_tuple():
        # transform sample data, to get shape.
        # seems weird but easier/more agile than trying to figure out the shape otherwise.
        sample_obs = ObsTransformer.load_obs()
        res = ObsTransformer.obs_preproc_strategy(sample_obs,strat="board_3d")
        return res


    def __obs_space_shape():
        # default full-size board
        bss = constants.BOARD_SIZE ** 2

        if int(pomsettings.pomset.args.preproc_center):
            bss = (int(pomsettings.pomset.args.preproc_center_viewsize)*2 + 1) ** 2

        # make a number and order the layers??
        # or a bit vector?
        if int(pomsettings.pomset.args.preproc_layersep):
            TOTAL_LAYERS = 8 # ?? fetch from settings
            bss = bss * TOTAL_LAYERS

        if pomsettings.pomset.args.preproc_obsitems == 'BOARD':
            total_size = bss

        elif pomsettings.pomset.args.preproc_obsitems == 'ALL':
            total_size = bss + (372-121)    # bss + extra (?)

        else:
            # should never happen
            total_size = 0

        print("total_size, bss :", total_size, bss )

        min_obs = [0] * total_size
        max_obs = [len(constants.Item)] * total_size

        # TODO: supposed to capture the min and max VALUES here...
        observation_space = spaces.Box(
            np.array(min_obs), np.array(max_obs))
        return observation_space


import stats_help

#layer:-1 = all, n=single layer, [2,6,7]=few layers
def _inspect_layered_obs(obs: object, layer: object = -1, dim: object = 3, small: object = True, offset: object = 0, layer_kind: object = 'agent') -> object:

    import traceback
    #traceback.print_stack()

    #stats_help._print_object_info('_inspect_layered_obs', obs)

    if layer_kind=='agent': keys = ObsTransformer.layer_keys_agent()
    elif layer_kind=='futron': keys = ObsTransformer.layer_keys_futron()
    elif layer_kind=='futron22': keys = ObsTransformer.layer_keys_futron22()
    elif layer_kind=='futron24': keys = ObsTransformer.layer_keys_futron24()
    else: print('_inspect_layered_obs: unknown layer_kind')
    rng=range(0, len(keys))
    if layer!=-1:
        if type(layer)==list:
            rng=layer
        else:
            rng = [layer]
    for lay in rng:
        print(lay, keys[lay])
        with np.printoptions(precision=2, suppress=True):
            if small:
                if dim==3:print(obs[3:8, 3:8, lay+offset])
                if dim==4:print(obs[0, 3:8, 3:8, lay+offset])
            else:
                if dim==3:print(obs[:, :, lay+offset])
                if dim==4:print(obs[0, :, :, lay+offset])

