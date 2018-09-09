from pommerman import constants
from pommerman import pomsettings
from pommerman import utility
from gym import spaces
import numpy as np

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

    def _center_sub_board(self, fullboard, board_size, viewsize, x, y,padval=1):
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

    def center_board(self, allboards, board_size, viewsize, x, y):
        subboards={}
        for key in allboards.keys():
            if key=='main': padval=1
            else: padval=0
            subboards[key] = self._center_sub_board(allboards[key],board_size,viewsize,x,y,padval)
        return subboards


    def layerize_board(self, full_obs, allboards):
        layer={}

        board = allboards['main']
        bomb_blast_strength_board = allboards['bomb_blast_strength']
        bomb_life_board = allboards['bomb_life']

        # agents
        ll = board == constants.Item.AgentDummy.value
        layer['AgentDummy'] = ll.astype(int)

        ll = board == constants.Item.Agent0.value
        layer['Agent'+str(constants.Item.Agent0.value)] = ll.astype(int)

        ll = board == constants.Item.Agent1.value
        layer['Agent'+str(constants.Item.Agent1.value)] = ll.astype(int)

        ll = board == constants.Item.Agent2.value
        layer['Agent'+str(constants.Item.Agent2.value)] = ll.astype(int)

        ll = board == constants.Item.Agent3.value
        layer['Agent'+str(constants.Item.Agent3.value)] = ll.astype(int)

        layer['ENEMY'] = np.zeros_like(board, dtype=np.int64)
        for e in full_obs['enemies']:
            layer['ENEMY'] += layer['Agent'+str(e.value)]

        layer['ALLY'] = np.zeros_like(board, dtype=np.int64)
        if full_obs['teammate'].value!= 9:
            layer['ALLY'] += layer['Agent'+str(full_obs['teammate'].value)]

        # basics
        ll = board == constants.Item.Passage.value
        layer['Passage'] = ll.astype(int)

        ll = board == constants.Item.Wood.value
        layer['Wood'] = ll.astype(int)

        ll = board == constants.Item.Rigid.value
        layer['Rigid'] = ll.astype(int)

        layer['SOLID'] = layer['Wood'] + layer['Rigid']

        layer['NAV'] = layer['Wood'] + layer['Rigid'] + layer['ENEMY'] + layer['ALLY']
        # should it have bomb?

        # bomb-related
        # change this
        ll = bomb_blast_strength_board > 0        #board == constants.Item.Bomb.value
        layer['Bomb'] = ll.astype(int)

        ll = board == constants.Item.Flames.value
        layer['Flames'] = ll.astype(int)

        # make a bomb list
        layer['bomb_list']=[]
        if 0:
            for r in board:
                for c in r:
                    print(r,c)


        # -- grid stats
        # Bomb Life: grid
        # Bomb Blast Strength: grid

        # -- this agent
        # Ammo: int
        # Can Kick: flag
        # Blast strength: int (this agent)
        # position: (1,2)

        #fog
        ll = board == constants.Item.Fog.value
        layer['Fog'] = ll.astype(int)


        # powerup
        ll = board == constants.Item.Kick.value
        layer['Kick'] = ll.astype(int)

        ll = board == constants.Item.ExtraBomb.value
        layer['ExtraBomb'] = ll.astype(int)

        ll = board == constants.Item.IncrRange.value
        layer['IncrRange'] = ll.astype(int)

        layer['POWER'] = layer['Kick'] + layer['ExtraBomb'] + layer['IncrRange']




        # Alive: [10,11,12,13]

        #print(layer)

        # plus NAV
        finals = ['Wood', 'ENEMY', 'POWER', 'ALLY', 'Fog', 'Flames', 'Bomb' ]
        res =np.expand_dims(layer['SOLID'],axis=0)
        #print(res)

        for ff in finals:
            res = np.concatenate( (res,  np.expand_dims(layer[ff],axis=0)),axis=0 )
            #print(res)

        #print(res)
        #layer_board = np.concatenate((np.expand_dims(n, axis=0), np.expand_dims(rr.astype(int), axis=0)), axis=0)
        return res #, layer



    '''
    return both raw tensorflow arrays, and dict-layers
    '''
    def featurize_partial(self,obs):
        #print( obs["position"], obs["board"] )
        x=obs["position"][0]
        y=obs["position"][1]
        fullboard = obs["board"]
        board = fullboard

        allboards={}
        allboards['main']=board
        allboards['bomb_blast_strength']=obs["bomb_blast_strength"]
        allboards['bomb_life']=obs["bomb_life"]

        bomb_blast_strength = obs["bomb_blast_strength"].reshape(-1) \
            .astype(np.float32)
        bomb_life = obs["bomb_life"].reshape(-1).astype(np.float32)
        position = utility.make_np_float(obs["position"])
        ammo = utility.make_np_float([obs["ammo"]])
        blast_strength = utility.make_np_float([obs["blast_strength"]])
        can_kick = utility.make_np_float([obs["can_kick"]])
        teammate = utility.make_np_float([obs["teammate"].value])
        enemies = utility.make_np_float([e.value for e in obs["enemies"]])

        # print(part_board)
        if int(pomsettings.pomset.args.preproc_center):
            allboards = self.center_board(allboards,constants.BOARD_SIZE,
                int(pomsettings.pomset.args.preproc_center_viewsize), x, y)

        layers = None
        if int(pomsettings.pomset.args.preproc_layersep):
            #board, layers = self.layerize_board( obs, board )
            board = self.layerize_board( obs, allboards)
        else:
            board=allboards['main']

        board_flat = board.reshape(-1).astype(np.float32)

        # flatten the whole thing?
        #board = part_board.reshape(-1).astype(np.float32)
        #print(board.shape)

        if pomsettings.pomset.args.preproc_obsitems=='BOARD':
            return np.concatenate(
                (board_flat,)) #, layers
        elif pomsettings.pomset.args.preproc_obsitems=='ALL':
            return np.concatenate(
                (board_flat, bomb_blast_strength, bomb_life, position, ammo,
                    blast_strength, can_kick, teammate, enemies)) #, layers
        else:
            return None #, layers

    @staticmethod
    def obs_space_shape():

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
