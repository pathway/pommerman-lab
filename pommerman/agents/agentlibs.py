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

#_test_tumble_action()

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

