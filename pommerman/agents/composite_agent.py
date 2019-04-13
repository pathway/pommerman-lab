from .. import constants
from .. import characters
from . import random_agent
from . import base_agent
from . import simple_agent

import random


import logging

DEBUG_LOG=False
if DEBUG_LOG:
    LOGGER = logging.getLogger('docker')
    LOGGER.setLevel(logging.INFO)
    handler = logging.FileHandler('/var/log/docker_agent.log')
    handler.setLevel(logging.INFO)
    formatter = logging.Formatter('%(asctime)s - %(name)s - %(levelname)s - %(message)s')
    handler.setFormatter(formatter)
    LOGGER.addHandler(handler)

def logg(s1,s2=None):
    if DEBUG_LOG:
        LOGGER.info(s1+' : '+str(s2))
        LOGGER.handlers[0].flush()



class CompositeAgent(base_agent.BaseAgent):
    """
    """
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



class PommitronAgent(base_agent.BaseAgent):
    """
    """
    memtron_futron_old=None
    memtron_nofutron=None
    centron=None

    pos_hist=None
    pos_same_count=0

    def __init__(self, character=characters.Bomber,remote_agents=False,futron_is_remote=False):
        logg('PommitronAgent.__init__'+str(remote_agents)+" "+str(futron_is_remote))

        self._character = character
        self.remote_agents = remote_agents
        self.futron_is_remote = futron_is_remote

        env = gym.Env()
        env.action_space = gym.spaces.discrete.Discrete(6)

        layers=44
        low = np.zeros( [11,11,layers] )
        high = np.ones( [11,11,layers] )
        env.observation_space = gym.spaces.box.Box( low, high )
        env.num_envs = 1
        dummyenv = DummyVecEnv([lambda: env])

        if self.remote_agents:
            self._agent_start = AgentRemote(port_list_string="7300") # should use consts+dynamic list
            self._agent_kick = AgentRemote(port_list_string="7500")
        else:
            factory_start = pommerman.agents.stable_baselines_agent.StableBaselinesAgentFactory(algorithm='ppo20')
            self._agent_start = factory_start.initialize(dummyenv,0.001)
            agent_folder='agent-ppo20-burn-005-selfteam-012-001-02-a'
            #agent_folder='agent-ppo20-starter-nufut-102'
            self._agent_start.pom_load_model(agent_folder)

            #self._agent_main = factory.initialize(dummyenv,0.001)
            #agent_folder='agent-ppo20-2018-11-10-Rwoodburn-1055a-good2-avg75-test01'
            #agent_folder='agent-ppo20-teamkick3-bak3-imort03'
            #self._agent_main.pom_load_model(agent_folder)

            if False:
                factory_kick = pommerman.agents.stable_baselines_agent.StableBaselinesAgentFactory(algorithm='ppo20')
                self._agent_kick = factory_kick.initialize(dummyenv,0.001)
                agent_folder='agent-ppo20-teamkick3-bak3-imort03'
                self._agent_kick.pom_load_model(agent_folder)

        obs_example = obs_transformer.ObsTransformer.obs_example()
        self.memtron_futron_old = pommerman.memtron.Memtron(obs_example.shape,enable_futron=True,futron_is_remote=self.futron_is_remote )
        self.centron = pommerman.memtron.Centron()
        self.ot = pommerman.obs_transformer.ObsTransformer()

        # self._agent_collapse = factory.initialize(dummyenv,0.001)
        # agent_folder='agent-collapse-01'
        # self._agent_main.pom_load_model(agent_folder)

        # need to init, really just for obs space and action space

    def act(self, obs, action_space=None):
        logg('PommitronAgent.act ',type(obs))

        logg('PommitronAgent.act '+str(obs))
        # 'game_type': 2, 'game_env': 'pommerman.envs.v0:Pomme',
        # 'position': [1,9], 'blast_strength': 4, 'can_kick': False, 'teammate': 13, 'ammo': 1,
        # 'enemies': [ 10, 12, 9], 'step_count': 0}
        import copy
        org_obs = copy.deepcopy(obs)

        #print('type(obs)',type(obs))
        if type(obs)==dict:
            logg('PommitronAgent.act is dict')

            if obs['step_count']==0:
                self.pos_hist=obs['position']
            else:
                if obs['position']==self.pos_hist: self.pos_same_count+=1
                else: self.pos_same_count=0

            obs = self.ot.obs_preproc_strategy(obs,strat='board_3d')
            #print('type(obs)',type(obs))

            logg('PommitronAgent.act '+ str(type(obs)) )

        layer_obs=copy.deepcopy(obs)

        if obs.shape[2]==20: # no memtron
            logg('PommitronAgent.ready to memerate' + str(type(obs)))

            #self.memtron_futron_new = pommerman.memtron.Memtron(obs.shape,enable_futron=True,futron_model_path='futron_model_10_2p4f.keras' )
            obs_futron_old = self.memtron_futron_old._memerate(obs)
            #obs_futron_new = self.memtron_futron_new._memerate(obs)

            logg('PommitronAgent.ready to centron' + str(type(obs)))
            obs_futron_old = self.centron.center(obs_futron_old)
            #obs_futron_new = self.centron.center(obs_futron_new)

            logg('act',str(type(obs_futron_old)))

        DETERMINISTIC_UNSTUCK=False
        deterministic=True
        if DETERMINISTIC_UNSTUCK:
            if self.pos_same_count > 50: deterministic=False # doesnt really help

        if False and org_obs['step_count']>300:
            fake_step_count = org_obs['step_count'] - (org_obs['step_count']//300)*300

            board=obs_futron_old[:,:,20]
            obs_futron_old[:,:,20+17]=np.full_like(board,dtype=np.float32, fill_value= float(fake_step_count )/800.0 )
            obs_futron_old[:,:,20+18]=np.full_like(board,dtype=np.float32, fill_value=(float(fake_step_count )//25)/32.0 )
            obs_futron_old[:,:,20+19]=np.full_like(board,dtype=np.float32, fill_value=(float(fake_step_count) % 25)/24.0 ) # 0 to 10

            fake_step_count += 1
            obs_futron_old[:,:,17]=np.full_like(board,dtype=np.float32, fill_value= float(fake_step_count )/800.0 )
            obs_futron_old[:,:,18]=np.full_like(board,dtype=np.float32, fill_value=(float(fake_step_count )//25)/32.0 )
            obs_futron_old[:,:,19]=np.full_like(board,dtype=np.float32, fill_value=(float(fake_step_count) % 25)/24.0 ) # 0 to 10


        if org_obs['step_count']>500 and "v1" in org_obs['game_env'].lower(): #collaps
            agent_label='collapse'
        elif org_obs['step_count'] < 40: agent_label='start'
        elif org_obs['can_kick']: agent_label='kick'
        else: agent_label='start'

        agent_label = 'start'

        #if np.sum(obs[:,:,2])==0 and np.sum(obs[:,:,4])>0:
        #    agent_label = 'start'

        #print('enemy',np.sum(obs[:,:,2]),'wood',np.sum(obs[:,:,4]),org_obs['step_count'],agent_label)

        logg('agent_label '+agent_label)
        logg('self.remote_agents '+ str(self.remote_agents))

        if agent_label == 'start':
            if self.remote_agents:
                action = self._agent_start.act(obs_futron_old) # send dicts?
            else:
                action, _states = self._agent_start.inner_agent.predict(obs_futron_old, deterministic=deterministic)
        #if agent_label == 'collapse': action, _states = self._agent_collapse.inner_agent.predict(obs_futron_old, deterministic=deterministic)
        #if agent_label == 'main': action, _states = self._agent_main.inner_agent.predict(obs_futron_old, deterministic=deterministic)
        if agent_label == 'kick':
            obs_futron_old[:,:,12]=1
            obs_futron_old[:,:,12+20]=1
            if self.remote_agents:
                action = self._agent_kick.act(obs_futron_old)
            else:
                action, _states = self._agent_kick.inner_agent.predict(obs_futron_old, deterministic=deterministic)

        return int(action) #self._agent.act(observation, deterministic=True, action_space=action_space)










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




import zlib
import _pickle as pickle

def send_pickle(socket, obj, flags=0, protocol=-1):
    """pickle an object, and zip the pickle before sending it"""
    z = pickle.dumps(obj, protocol)
    return socket.send(z, flags=flags)

def recv_pickle(socket, flags=0, protocol=-1):
    """inverse of send_zipped_pickle"""
    z = socket.recv(flags)
    return pickle.loads(z)


from pommerman import pomsettings

from abc import ABC

import multipom

def agent_worker_routine(worker_url, context=None, thread_info=None):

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
    agent_folder=thread_info['agent-folder'] # ''agent-ppo20-teamkick2-bak1'

    # object
    pomsettings.pomset.args = ABC()
    pomsettings.pomset.args.futron = thread_info['futron']
    pomsettings.pomset.args.centron = True

    a.initialize(dummyenv, lr)
    a.folder=agent_folder
    a.sbl_agent.pom_load_model(a.folder)  # Load should be in top level agent class, not inner class
    a.sbl_agent.inner_agent.set_learning_rate(lr)
    a.set_env(dummyenv)
    a.sbl_agent.env=dummyenv

    """Worker routine"""
    context = context or zmq.Context.instance()
    # Socket to talk to dispatcher
    socket = context.socket(zmq.REP)
    socket.connect(worker_url)

    pid = os.getpid()
    c=0
    while True:

        #print('RCV WAIT server pid',pid)
        #observation = recv_pickle(socket, )
        observation = zmq_recv_array(socket)
        #print('RCVd server pid',pid)

        #print(observation)

        action, _states = a.sbl_agent.inner_agent.predict(observation,deterministic=True)

        if False:
            stats_help._print_object_info('observation', observation)
            print('')
            print('--- REMOTE AGENT -----------')
            print('LAYER1')
            obs_transformer._inspect_layered_obs(observation,dim=3,layer_kind='agent',small=False)
            print('LAYER1')
            obs_transformer._inspect_layered_obs(observation,dim=3,offset=20,layer_kind='agent',small=False)
            print('FUTRON')
            obs_transformer._inspect_layered_obs(observation,dim=3,offset=40,layer_kind='futron22',small=False)

        #print('SENDING server pid',pid)
        zmq_send_array(socket, action, )
        c+=1
        if c%100==0:
            print('.', end='')
        if c%1000==0:
            sys.stdout.flush()

        # reload every so often
        if c%multipom.REMOTE_AGENT_RELOAD_STEPS==0 and multipom.REMOTE_AGENT_RELOAD:
            print(a.sbl_agent.env)
            a.sbl_agent.pom_load_model(a.folder)

        #print('SENT server pid',pid)


def agent_server( agent_folder, port=7111, futron=True):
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
    thread_info={'agent-folder': agent_folder,'futron':futron}
    thread = threading.Thread(target=agent_worker_routine, args=(url_worker,None, thread_info))
    thread.start()
    #time.sleep(4)

    zmq.proxy(clients, workers)

    # We never get here but clean up anyhow
    clients.close()
    workers.close()
    context.term()




import random

import pommerman.agents.base_agent

from pommerman.memtron import Memtron, Centron
import pommerman.obs_transformer

# based on:
#  http://zguide.zeromq.org/py:mtserver
#  http://zguide.zeromq.org/py:hwclient
class AgentRemote(base_agent.BaseAgent):
    memtron=None
    centron=None
    c=0
    def __init__(self,character=characters.Bomber, port_list_string="7111"):
        self._character = character

        self.context = zmq.Context()
        self.ports = port_list_string.split( "|" )
        pass

    def act(self, obs,action_space=None):
        #  Socket to talk to server
        #print("Connecting to futron server…")
        socket = self.context.socket(zmq.REQ)

        port=random.choice(self.ports)
        connstr="tcp://localhost:"+str(port)
        if self.c<1:
            print('Remote: connecting to...',connstr)
        socket.connect(connstr)

        #print(obs)

        if type(obs)==dict:
            ot = pommerman.obs_transformer.ObsTransformer()
            obs = ot.obs_preproc_strategy(obs,strat='board_3d')

        if obs.shape[2]==20: # no memtron
            if not self.memtron:
                self.memtron = Memtron(obs.shape,enable_futron=bool(pomsettings.pomset.args.futron) )
            obs = self.memtron._memerate(obs)

            if int(pomsettings.pomset.args.centron):
                if not self.centron:
                    self.centron = Centron()
                obs = self.centron.center(obs)


        #send_pickle(socket, obs) # send dict
        zmq_send_array(socket, obs) # send np

        #  Get the reply.
        action = zmq_recv_array(socket)
        #print("Received reply ") #%s [ %s ]" % (request, message))
        self.c+=1
        return action
