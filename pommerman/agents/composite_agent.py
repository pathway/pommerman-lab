from .. import constants
from .. import characters
from . import random_agent
from . import base_agent
from . import simple_agent

import random

class CompositeAgent(base_agent.BaseAgent):
    """"""
    agents = {}

    def __init__(self, character=characters.Bomber):
        self._character = character
        self.agents['random']=random_agent.RandomAgent()
        self.agents['simple'] = simple_agent.SimpleAgent()

    def act(self, obs, action_space):
        thresh = constants.AGENT_COMPOSITE_RATIO
        # 1.0 : HARDEST always simple never random
        # 0.0:  EASIEST never simple always random
        if random.random() >= thresh:
            chosen_agent='random'

            # at least inform this agent so it can pickup where it left off
            self.agents['simple']._inform(obs)
        else:
            chosen_agent='simple'

        res = self.agents[chosen_agent].act(obs, action_space)
        return res


class NullAgent:
    is_wrap=True
    wrap_index=None


from pommerman.memtron import Memtron, Centron
from pommerman.obs_transformer import ObsTransformer

class WrapperAgent(base_agent.BaseAgent):
    """"""
    agents = {}
    inner_agent = None
    memtron = None
    centron = None

    def __init__(self, character=characters.Bomber):
        self._character = character

    def act(self, obs, action_space):

        #print('wrapper_obs',obs)
        if type(obs) == dict:  # no memtron
            ot = ObsTransformer()
            obs = ot.obs_preproc_strategy(obs,strat='board_3d')
            #print('wrapper_obs_preproc',obs)

        if obs.shape[2] == 20:  # no memtron
            if not self.memtron:
                self.memtron = Memtron(obs.shape)
            obs = self.memtron._memerate(obs)
            if not self.centron:
                self.centron = Centron()
            obs = self.centron.center(obs)

        action = self.inner_agent.act(obs, action_space)

        return action





import os
import time
import threading
import zmq
import sys
from zmq_lib import *

from .. import obs_transformer

from ..agents import stable_baselines_agent

import gym
from stable_baselines.common.vec_env import DummyVecEnv

def agent_worker_routine(worker_url, context=None):

    example_obs = obs_transformer.ObsTransformer.load_obs()
    example_obs = obs_transformer.ObsTransformer.obs_preproc_strategy(example_obs, strat='board_3d')
    obs_shape = example_obs.shape

    agent_control="ppo30"
    a = stable_baselines_agent.StableBaselinesAgentFactory(algorithm=agent_control)

    #env =
    env = gym.Env()
    env.action_space = gym.spaces.discrete.Discrete(6)

    layers = 44
    low = np.zeros([11, 11, layers])
    high = np.ones([11, 11, layers])
    env.observation_space = gym.spaces.box.Box(low, high)
    env.num_envs = 1
    dummyenv = DummyVecEnv([lambda: env])

    lr=0.0001
    agent_folder='agent-folder'

    a.initialize(dummyenv, lr)
    a.folder=agent_folder
    a.sbl_agent.pom_load_model(a.folder)  # Load should be in top level agent class, not inner class
    a.sbl_agent.inner_agent.set_learning_rate(lr)
    a.set_env(env)

    """Worker routine"""
    context = context or zmq.Context.instance()
    # Socket to talk to dispatcher
    socket = context.socket(zmq.REP)
    socket.connect(worker_url)

    pid = os.getpid()
    c=0
    while True:

        #print('RCV WAIT server pid',pid)
        observation = zmq_recv_array(socket, )
        #print('RCVd server pid',pid)
        prediction = act.predict(observation)

        #stats_help._print_object_info('prediction',prediction)
        #obs_transformer._inspect_layered_obs(prediction,dim=4,layer_kind='futron',small=False)

        #print('SENDING server pid',pid)
        zmq_send_array(socket, prediction, )
        c+=1
        if c%100==0:
            print('.', end='')
        if c%1000==0:
            sys.stdout.flush()

        #print('SENT server pid',pid)


def agent_server( port=7111):
    """Server routine"""

    url_worker = "inproc://agent_workers_"+str(port)
    url_client = "tcp://*:"+str(port)

    print(url_client)

    # Prepare our context and sockets
    context = zmq.Context.instance()

    # Socket to talk to clients
    clients = context.socket(zmq.ROUTER)
    clients.bind(url_client)

    # Socket to talk to workers
    workers = context.socket(zmq.DEALER)
    workers.bind(url_worker)

    # Launch pool of worker threads
    #for i in range(1): ## single thread for now!
    thread = threading.Thread(target=agent_worker_routine, args=(url_worker,))
    thread.start()
    #time.sleep(4)

    zmq.proxy(clients, workers)

    # We never get here but clean up anyhow
    clients.close()
    workers.close()
    context.term()




import random

import pommerman.agents.base_agent

# based on:
#  http://zguide.zeromq.org/py:mtserver
#  http://zguide.zeromq.org/py:hwclient
class AgentRemote(base_agent.BaseAgent):
    def __init__(self,ports=[7111,]):
        self.context = zmq.Context()
        self.ports = ports
        pass

    def act(self, obs):
        #  Socket to talk to server
        #print("Connecting to futron server…")
        socket = self.context.socket(zmq.REQ)

        port=random.choice(self.ports)
        socket.connect("tcp://localhost:"+str(port))

        zmq_send_array(socket, obs)
        #  Get the reply.
        action = zmq_recv_array(socket)
        #print("Received reply ") #%s [ %s ]" % (request, message))

        return action
