from . import BaseAgent
from .agentlibs import *
from .. import redislib
from .. import characters
from gym import spaces
import numpy as np
from pommerman import constants
from pommerman import pomsettings
from pommerman import utility
import os
from tensorforce.execution import Runner
import tensorforce


import gym
import stable_baselines
from stable_baselines.common.vec_env import DummyVecEnv, SubprocVecEnv
from stable_baselines import A2C, PPO2
from stable_baselines.common.policies import ActorCriticPolicy, FeedForwardPolicy3
import tensorflow as tf
import time
from stable_baselines.bench import Monitor


import traceback
import sys


import tensorflow as tf
slim = tf.contrib.slim

from tensorforce.contrib.openai_gym import OpenAIGym
from pprint import pprint as pp

from pommerman.scoreboard import scoreboard


REDIS = True

#wrapped_env = TransformedEnv(env, visualize=args.render)  # using TransformedEnv, multi-agent env


# want to store: tournament score updates
# design:
# -push to list; consume list
# -who consumes and who pushes?
#     - master consumes, slaves push
#     - run whole prog as normal.
#           - but WITHOUT all WRITING to tensorboard -- need subfolder per process
#           - WITHOUT all saving agent file (corrupting)
#           - ONLY doing rollouts, collecting stats
#     - children write to redis queue; parent reads from redis queue
#     -
#     -
#     -




'''
class SinglizeMultiObsEnv:
    def __init__(self, wrap_env):
        self.wrap_env = wrap_env

    def __getattr__(self, attr):
        if attr=="wrapped_env":
            return self.wrap_env
        #traceback.print_stack(file=sys.stdout)
        return getattr(self.wrap_env,attr)

    def step(self, actions):
        obs, rewards, dones, info = self.wrapped_env.step(actions)
        return obs, rewards, dones, info


    def reset(self):
        obs = self.wrapped_env.reset()
        obs = ObsTransformer.featurize_partial(obs[0])
        obs = obs['allboards']
        return obs
'''






class StableBaselinesBridgedAgent_Pomm(object):
    episode = 0
    timestep = 0  # reffd from execution/runner.py", line 93
    modelfile = ''

    def reset(self):
        self._prev_obs = None
        pass

    '''
    def step(self, reward, observation):
        """Records the most recent transition and returns the agent's next action.
        We store the observation of the last time step since we want to store it
        with the reward.
    '''
    def featurize(self,states):
        ot = ObsTransformer()
        self._states = ot.obs_preproc_strategy(states)
        return self._states


    def _store_transition(self, last_observation, action, reward, is_terminal):
        self._replay.add(last_observation, action, reward, is_terminal)
        # add reflections/rotations
        # rotate obs: board
        # rotate obs: coords
        # rotate action

    def clear_replay(self):
        pass

    def predict(self,last_obs, observation, terminal, step_reward):
        # 1) make independent env model
        # 2) make env model part of agent model.
            # - concern of overfitting env model to agent policy at any step
        # Return:
        #    1) Prediction output state in SAME shape as input to allow multistep predict
        #    2) Predict based on deltas over delta-stack
        #    3) Prediction should itself feed into agent network
        pass

    def pom_save_model(self, folder=None):
        if folder: self.folder = folder
        self.inner_agent.save(self.folder)
        print('Agent: Saved (apparently memory is automatically saved too) to '+self.folder)

    def pom_load_model(self, folder=None):
        if folder: self.folder = folder
        try:
            self.inner_agent = PPO2.load(self.folder, env=self.env, tensorboard_log = self.log_dir ) #, learning_rate=self.lr )
                # cant set learning rate here.  lr can be a constant or a callable.  doesnt work if its constant,
                # constant LRs can only be setup during constructor and not on load()
            print('Agent: Loaded from '+self.folder)

        except Exception as e:
            print(e)
            print('Agent: Load failed from '+self.folder)
            return


def rndstr(ff):
    return "{0:.2f}".format(round(ff, 3))


from pommerman.timetron import *


import copy

class StableBaselinesRunner(tensorforce.execution.base_runner.BaseRunner):

    memtron=None

    def close(self):
        pass

    def run(self, mode, num_timesteps=None, num_episodes=None, eval_games=100, max_episode_timesteps=None, deterministic=False,
            episode_finished=None, summary_report=None, summary_interval=None, timesteps=None, episodes=None
            ):

        if mode == "TRAIN":

            print(' __ Train mode ______________________________________________________________________ ')

            obs_shape=ObsTransformer.obs_space_shape()
            memtron_env = MemtronEnv( self.agent.env, obs_shape )
            self.agent.env = memtron_env
            ep_rewmean = self.agent.inner_agent.learn(log_interval=100000,total_timesteps=max_episode_timesteps*episodes, tb_log_name = 'sbl_agent') #, tb_log_continue=True )

            #if ep_rewmean > 0.2:
            #    print('GOOD: saving')
            self.agent.pom_save_model()
            #else:
            #    print('POOR: reloading')
            #    self.agent.pom_load_model()

        if mode == "EVAL":

            print(' === Eval mode ===')

            rq = redislib.redpom_q()
            #self.agent.env.envs[0].env.gym.model._end_if_training_agent_dies=False
            obs = self.agent.env.reset()

            if not self.memtron:
                self.memtron = Memtron(obs.shape)

            step_r=[]
            ep_r=[]
            games=0.0

            res = scoreboard.init()
            total_res = scoreboard.init()

            #memtron = Memtron(obs)

            games = 0
            while games <= eval_games:
                # action, _states = self.agent.factory.act(obs,deterministic=deterministic)
                # prepare input
                # last, y = y[-1], y[:-1]

                # ingest this memory, and recall past memories/future predictions

                # agent predicting actions (returning internal states)

                _prev_last_obs = copy.deepcopy(obs)
                obs = self.memtron._memerate(obs)
                action, _states = self.agent.inner_agent.predict(obs)

                # submit actions to env
                obs, rewards, dones, info = self.agent.env.step(action)
                step_r.append(rewards[0])

                if hasattr(pomsettings.pomset,'global_obs'): glob_obs= pomsettings.pomset.global_obs
                else: glob_obs=None
                self.memtron._remember_transition(_prev_last_obs, action, obs, rewards[0], dones[0], glob_obs)
                # ingest this transition

                team_mode = 'TEAM'

                if dones[0]:

                    #memtron.episode_reset()
                    games +=1
                    ep_r.append(sum(step_r) / float(len(step_r)) )
                    i = info[0]

                    alive_ids = i['alive']
                    for my_id in [0,1,2,3]:

                        # indiv evaluation
                        if team_mode=='INDIV':
                            if my_id in alive_ids and i['result'] == constants.Result.Tie: k = 'tie'
                            if my_id in alive_ids and i['result'] == constants.Result.Win: k = 'win'
                            if my_id not in alive_ids: k = 'lose'

                        elif team_mode=='TEAM':
                            # team evaluation
                            if i['result']== constants.Result.Tie: k='tie'
                            elif my_id in info[0]['winners'] and i['result']== constants.Result.Win: k='win'
                            elif my_id not in info[0]['winners'] and i['result']== constants.Result.Win: k='lose'

                        res[my_id][k] = 1
                        ee = self.agent.env # vecenv
                        ee = ee.envs[0] # monitor
                        ee = ee.env.gym
                        cs = ee._agents[my_id].config_string
                        res[my_id]['config'] = cs
                        total_res[my_id]['config'] = cs


                    if REDIS:
                        # send to redis q
                        rq.enq('eval',res)

                    total_res = scoreboard.add( total_res, res )
                    print(total_res)
                    res = scoreboard.init()

                    print("")
                    print('#\t W\t T\t L\t games\t',games)
                    SCORE_WIN = 1.0
                    SCORE_LOSE= -1.0
                    SCORE_TIE = 0.0
                    for idx,r in enumerate(total_res):
                        score = r['win']*SCORE_WIN + r['tie'] * SCORE_TIE + r['lose'] * SCORE_LOSE

                        if games: ratio = score/games
                        else: ratio = 0.0
                        print(idx,'\t',r['win'],'\t',r['tie'],'\t',r['lose'],'\t', rndstr(score), rndstr(ratio), '%20s' % r['config'])

                        if games:
                            print(idx, ' \t ',rndstr(r['win']/games),'\t',  rndstr(r['tie']/games),'\t', rndstr(r['lose']/games),  )

        if False: # REDIS:
            while True:
                q = rq.deq('eval')
                if not q: break
                print(q)

        return


    def __init__(self, agent, environment, repeat_actions=1, history=None):
        super().__init__(agent, environment, repeat_actions, history)


import time
import keras
from keras import backend as K
import math

class Pom_BridgedAgent_StableBaselines_A2C( stable_baselines.A2C, StableBaselinesBridgedAgent_Pomm):
    pass


class Pom_BridgedAgent_StableBaselines_PPO( StableBaselinesBridgedAgent_Pomm):
    inner_agent = None



import os

from .. import timetron

class StableBaselinesAgentFactory(BaseAgent):
    agent_image = 'agent-sbl'

    folder = None
    learner = True
    sbl_agent = None
    algorithm = None
    _prev_obs = None

    memtron = None

    def __init__(self, character=characters.Bomber,algorithm='ppo'):
        super(StableBaselinesAgentFactory, self).__init__(character)
        self.algorithm = algorithm

        print('StableBaselinesAgentFactory __init__', self, self.__repr__(),'PID:',os.getpid())

    def set_file(self,filename):
        self.folder=filename
        self.sbl_agent.folder=filename

    def predict_future(self, states ):
        return states_t_plus_1



    def featurize(self,states):
        ot = ObsTransformer()
        self._states = ot.obs_preproc_strategy(states,'board_3d')
        return self._states

    def act(self, states, deterministic=False, action_space=None):
        obs = self.featurize(states)

        if not self.memtron:
            self.memtron = Memtron(obs.shape)

        obs = self.memtron._memerate(obs)
        # obs = memtron....

        if 0:
            print('ACT self:',self, self.__repr__() ,'PID:',os.getpid())
            print('ACT self.sbl_agent:',self.sbl_agent, self.sbl_agent.__repr__() ,'PID:',os.getpid())
            print('ACT self.sbl_agent.inner_agent:',self.sbl_agent.inner_agent, self.sbl_agent.inner_agent.__repr__() ,'PID:',os.getpid())
        action, _states = self.sbl_agent.inner_agent.predict(obs)
        self._prev_obs = obs

        return action


    def get_runner(self, env):
        runner = StableBaselinesRunner(agent=self.sbl_agent, environment=env)
        return runner

    def initialize(self, env, lr):

        if type(env.action_space) == spaces.Tuple:
            actions = {
                str(num): {
                    'type': int,
                    'num_actions': space.n
                } for num, space in enumerate(env.action_space.spaces)
            }
        else:
            actions = dict(type='int', num_actions=env.action_space.n)

        #config = tf.ConfigProto(allow_soft_placement=True)
        #config.gpu_options.allow_growth = False
        #self._sess = tf.Session('', config=config)

        # default shapes
        out_width = env.action_space.n

        LEARNER_INPUT_LAYERS = 40
        env.observation_space = spaces.Box( high=1.0, low=0.0, shape=(11,11,LEARNER_INPUT_LAYERS))


        #dopamine.agents.dqn.dqn_agent.OBSERVATION_SHAPE = input_shape[0]    # dopamine OBSERVATION_SHAPE can be a tuple
        #dopamine.agents.dqn.dqn_agent.STACK_SIZE = 1  # number of complete past frames

        log_dir = "./999_a2c_cartpole_tensorboard"

        if self.algorithm == "a2c":
            policy_net = FeedForwardPolicy3
            self.sbl_agent = Pom_BridgedAgent_StableBaselines_A2C(policy_net, env, ent_coef=0.1, verbose=1,
                          tensorboard_log=log_dir, learning_rate=lr)

        if self.algorithm == "ppo":
            policy_net = FeedForwardPolicy3
            self.sbl_agent = Pom_BridgedAgent_StableBaselines_PPO()
            self.sbl_agent.inner_agent = PPO2(policy_net, env, verbose=1,tensorboard_log=log_dir, learning_rate=lr )
            self.sbl_agent.factory = self
            if 0:
                print('self.sbl_agent.inner_agent PPO2 CONSTRUCTED',self.__repr__(),self.sbl_agent.__repr__(), self.sbl_agent.inner_agent.__repr__(),'PID:',os.getpid())

        if self.algorithm == "lstm1":
            policy_net = RecurPolicy3
            self.sbl_agent = Pom_BridgedAgent_StableBaselines_PPO()
            self.sbl_agent.inner_agent = PPO2(policy_net, env, verbose=1,tensorboard_log=log_dir, learning_rate=lr )
            self.sbl_agent.factory = self
            if 0:
                print('self.sbl_agent.inner_agent LSTM CONSTRUCTED',self.__repr__(),self.sbl_agent.__repr__(), self.sbl_agent.inner_agent.__repr__(),'PID:',os.getpid())

        # TODO: not clear if this is needed
        #self.sbl_agent.inner_agent.observation_space = spaces.Box( high=1.0, low=0.0, shape=(11,11,42))

        self.sbl_agent.env = env
        self.sbl_agent.lr = lr
        self.sbl_agent.log_dir = log_dir

        return self.sbl_agent



