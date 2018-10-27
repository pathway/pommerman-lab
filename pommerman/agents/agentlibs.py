from pommerman import constants
from pommerman import pomsettings
from pommerman import utility
from gym import spaces
import numpy as np

from stats_help import *


def name_action(action):
    ord = ['stop', 'up','dn','lf','rt','bomb']
    return ord[action]

def name_tumble(tmbl):
    if tmbl<4:
        ord=["ident","rot 90","rot 180","rot -90"]
        return ord[tmbl]
    ord=["reflect + ident","reflect + rot -90","reflect + rot 180","reflect + rot 90"]
    return ord[tmbl%4]


def tumble_action(action,tmbl):
    # does not changed based on tmbl
    if action==0 or action==5:
        return action

    # first, reflect if >4
    if tmbl>=4:
        if action==3: action=4
        elif action==4: action=3
        # reduce to rotation
        tmbl = tmbl - 4

    # rotate order
    ord = [1, 4, 2, 3]
    ord_index = ord.index(action)

    new_ord_index = (ord_index + tmbl) % 4
    new_action = ord[ new_ord_index]
    return new_action



def _test_tumble_action():

    print('''
    class Action(Enum):
        Stop = 0
        Up = 1
        Down = 2
        Left = 3
        Right = 4
        Bomb = 5
    ''')

    for tmbl in range(0,8):
        for a in range(0,6):
            print("a",a,name_action(a),"tmbl",tmbl,name_tumble(tmbl), 'tumbl_action', tumble_action(a,tmbl), name_action ( tumble_action(a,tmbl)) )

_test_tumble_action()

class LocalClipTransformer:
    def txf_obs(self, obs):
        #obs['position']
        #obs['board']
        #obs['bomb_blast_strength']
        #obs['bomb_life']
        return obs

#class ScrollTransformer:
#    def tx(self, obs):


# layers
def board_tick(la):
    la['Bomb']
    # la['Flames']


'''
a=np.array([[0,1],[2,3]])
print(a)
print(np_tumbler(a,1))
print(np_tumbler_random(a))
print(np_tumbler_all(a))
print('uniq:',np_tumbler_all_uniq(a)) # this one doesnt seem to work
'''

# see  https://stackoverflow.com/questions/26646362/numpy-array-is-not-json-serializable
import codecs, json

def np_to_json(a):
    b = a.tolist() # nested lists with same data, indices
    dumps = json.dumps(b, sort_keys=True, indent=4) ### this saves the array in .json format
    return dumps

def json_to_np(obj_text):
    b_new = json.loads(obj_text)
    a_new = np.array(b_new)
    return a_new


def dict_nps_to_json(a):
    jsk={}
    for k in a.keys():
        jsk[k]=np_to_json(a[k])
    dumps = json.dumps(jsk, sort_keys=True, indent=4) ### this saves the array in .json format
    return dumps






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
        board = allboards['main']

        # fog
        ll = board == constants.Item.Fog.value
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
            if e.value!=9: layer['ENEMY'] += layer['Agent' + str(e.value)]

        #print(layer['ENEMY'])

        # assuming agent in middle
        sidelen = board.shape[0]
        layer['SELF'] = np.zeros_like(board, dtype=np.int64)
        if center: layer['SELF'][ sidelen//2 ][  sidelen //2 ] = 1
        else: layer['SELF'][ full_obs['position'][0] ][ full_obs['position'][1] ] = 1

        layer['ALLY'] = np.zeros_like(board, dtype=np.int64)
        if full_obs['teammate'].value != 9: # not the dummy
            layer['ALLY'] += layer['Agent' + str(full_obs['teammate'].value)]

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
        layer['aux__can_kick']= np.full_like(board,dtype=np.int64, fill_value=int(full_obs['can_kick']) )
        layer['aux__blast_strength']= np.full_like(board,dtype=np.int64, fill_value=full_obs['blast_strength']/4.0 ) # 0 to
        layer['aux__ammo']= np.full_like(board,dtype=np.int64, fill_value=full_obs['ammo']/10.0 ) # 0 to 10
        layer['aux__x']= np.full_like(board,dtype=np.int64, fill_value=full_obs['position'][0]/10.0 ) # 0 to 10
        layer['aux__y']= np.full_like(board,dtype=np.int64, fill_value=full_obs['position'][1]/10.0 ) # 0 to 10
        layer['aux__steps_full']= np.full_like(board,dtype=np.int64, fill_value=full_obs['step_count']/800.0 ) # 0 to 10
        layer['aux__steps_chunk25']= np.full_like(board,dtype=np.int64, fill_value=(full_obs['step_count']//25.0)/32.0 ) # 0 to 10; 32*25 = 800 which is max_steps
        layer['aux__steps_mod25']= np.full_like(board,dtype=np.int64, fill_value=(full_obs['step_count'] % 25.0)/24.0 ) # 0 to 10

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
    def layerize_board(layer):

        finals = ['Fog', 'SELF',  'ENEMY', 'ALLY', #4
                  'Wood', 'Rigid', 'power_kick', 'power_nonkick', #8
                  'Flames', 'Bomb', 'bomb_blast_strength','bomb_life', #12
                  'aux__can_kick','aux__blast_strength','aux__ammo', 'aux__x', #16
                  'aux__y','aux__steps_full','aux__steps_chunk25','aux__steps_mod25'  #20
                  ]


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
    def featurize_global_board(obs):
        pass

    '''
    '''
    @staticmethod
    def featurize_partial(obs,center=False):
        #print( obs["position"], obs["board"] )
        x=obs["position"][0]
        y=obs["position"][1]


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
        teammate = utility.make_np_float([obs["teammate"].value])
        enemies = utility.make_np_float([e.value for e in obs["enemies"]])  # TODO: add crosshair layer for enemies?

        # print(part_board)
        # this setting should not be hidden away like this -- pass as arg
        if center:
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
