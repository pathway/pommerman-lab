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
    def __init__(self, gym, visualize=False):
        self.gym = gym
        self.visualize = visualize

    def execute(self, actions):
        if self.visualize:
            self.gym.render()

        obs = self.gym.get_observations()
        all_actions = self.gym.act(obs)
        all_actions.insert(self.gym.training_agent, actions)
        state, reward, terminal, _ = self.gym.step(all_actions)
        agent_state = self.gym.featurize(state[self.gym.training_agent])
        agent_reward = reward[self.gym.training_agent]
        return agent_state, terminal, agent_reward

    def reset(self):
        obs = self.gym.reset()
        agent_obs = self.gym.featurize(obs[3])
        return agent_obs

    def _transform_obs(self,obs):
        #print(type(obs))

        if type(obs)==list:
            #print(obs[0]['position'])
            #print(obs[0]['board'])
            pass
        else:
            #print(obs)
            pass

        #sys.exit()
        return obs

    def _transform_actions(self,actions):
        return actions

    def _transform_rewards(self,rewards):
        #r = [ rr * -1 for rr in rewards]
        r = rewards
        return r

    def _step(self,all_actions):
        txactions= self._transform_actions(all_actions)
        state, reward, terminal, _ = self.gym.step(txactions)
        return state, reward, terminal, _

    # used by tensorforce. here, actions are training_agent actions.
    # actions from non-learners come from self.gym.act
    def execute(self, actions):
        if self.visualize:
            self.gym.render()

        obs = self.gym.get_observations()
        #print(' --- obs ------')
        #print(obs)

        # note this is global transformation, if we want per-agent transform that
        # would be needed on the agent itself
        txobs = self._transform_obs(obs)

        # get actions from non-learners
        all_actions = self.gym.act(txobs)
        # add learner action
        all_actions.insert(self.gym.training_agent, actions)

        # wrap gym env step
        state, reward, terminal, _ = self._step(all_actions)

        # this assumes only 1 agent is learning at a time
        #agent_state = self.gym.featurize(state[self.gym.training_agent])
        agent_state = state[self.gym.training_agent]

        # transform entire reward vector
        txreward = self._transform_rewards(reward)

        if 0:
            print('agent: ',self.gym.training_agent)
            print('reward: ',reward,type(reward))
            print('txreward: ',txreward,type(txreward))
            print('agent_reward = txreward[self.gym.training_agent]: ',txreward[self.gym.training_agent])

        agent_reward = txreward[self.gym.training_agent]

        return agent_state, terminal, agent_reward



    def reset(self):
        obs = self.gym.reset()
        #agent_obs = self.gym.featurize(obs[self.gym.training_agent])
        #txobs = self._transform_obs(agent_obs)

		# TODO: why was this index 3?
        return obs[self.gym.training_agent]

    '''






class StableBaselinesBridgedAgent_Pomm(object):
    episode = 0
    timestep = 0  # reffd from execution/runner.py", line 93
    modelfile = ''

    def reset(self):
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

class StableBaselinesRunner(tensorforce.execution.base_runner.BaseRunner):

    def close(self):
        pass

    def run(self, mode, num_timesteps=None, num_episodes=None, eval_games=100, max_episode_timesteps=None, deterministic=False,
            episode_finished=None, summary_report=None, summary_interval=None, timesteps=None, episodes=None
            ):

        if mode == "TRAIN":

            print(' === Train mode ===')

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
            step_r=[]
            ep_r=[]
            games=0.0

            res = scoreboard.init()
            total_res = scoreboard.init()

            games = 0
            while games <= eval_games:
                #action, _states = self.agent.factory.act(obs,deterministic=deterministic)
                action, _states = self.agent.inner_agent.predict(obs)
                obs, rewards, dones, info = self.agent.env.step(action)
                step_r.append(rewards[0])
                if dones[0]:
                    games +=1
                    ep_r.append(sum(step_r) / float(len(step_r)) )
                    i = info[0]

                    alive_ids = i['alive']
                    for my_id in [0,1,2,3]:
                        if my_id in alive_ids and i['result']== constants.Result.Tie: k='tie'
                        if my_id in alive_ids and i['result']== constants.Result.Win: k='win'
                        if my_id not in alive_ids: k='lose'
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


        """
        Args:
            timesteps (int): Deprecated; see num_timesteps.
            episodes (int): Deprecated; see num_episodes.
        """
        #print('DopamineRunner')

        # figure out whether we are using the deprecated way of "episode_finished" reporting
        old_episode_finished = False

        #writer = tf.summary.FileWriter("tf_output_logdir", self.agent._sess.graph)
        #writer.add_summary(summary)

        episodes_done_now = 0

        # Keep track of episode reward and episode length for statistics.
        self.start_time = time.time()

        #init_op = tf.initialize_all_variables()
        #init_op = tf.global_variables_initializer()

        if num_episodes is not None:
            num_episodes += self.agent.episode

        if num_timesteps is not None:
            num_timesteps += self.agent.timestep

        step_number=0

        # Update global counters -- continue training
        self.global_episode = self.agent.episode  # global value (across all agents)
        self.global_timestep = self.agent.timestep  # global value (across all agents)


        # episode loop
        while True:
            self.agent.reset()

            #print('episode loop')

            episode_start_time = time.time()
            initial_observation = self.environment.reset()

            # env = self.environment
            feat_obs = self.agent.featurize(initial_observation)
            action = self.agent.begin_episode(feat_obs,deterministic=deterministic)


            episode_reward = 0
            self.current_timestep = 0
            step_reward = 0


            terminal = False
            # time step (within episode) loop

            last_obs = initial_observation

            while True:
                self.environment.gym._q_values_cache = self.agent._q_values_cache
                observation, terminal, step_reward  = self.environment.execute(action)

                # allow agent to learn model
                self.agent.predict(last_obs, observation, terminal, step_reward )

                feat_obs = self.agent.featurize(observation)

                if max_episode_timesteps is not None and self.current_timestep >= max_episode_timesteps:
                    terminal = True

                # tensorforce: AGENT
                #self.agent.observe(terminal=terminal, reward=reward)

                self.global_timestep += 1
                self.current_timestep += 1
                episode_reward += step_reward

                if terminal:
                    self.agent.end_episode(step_reward)
                    # If we lose a life but the episode is not over, signal an artificial
                    # end of episode to the agent.
                    break
                else:

                    action = self.agent.step(step_reward, feat_obs, deterministic=deterministic)

                    #last_obs = observation
                #for variable in slim.get_model_variables():
                #    tf.summary.histogram(variable.op.name, variable)

            # action=self.agent.step(reward=step_reward, observation=observation) # ???


            # these were not needed until I added keras-rl
            self.global_episode += 1
            self.agent.episode +=1
            episodes_done_now += 1

            # Update our episode stats.
            time_passed = time.time() - episode_start_time
            self.episode_rewards.append(episode_reward)
            self.episode_timesteps.append(self.current_timestep)
            self.episode_times.append(time_passed)

            if  (episodes_done_now >= episodes) or \
                    (num_timesteps is not None and self.global_timestep >= num_timesteps) or \
                    self.agent.should_stop():
                break
            else:
                action = self.agent.begin_episode(feat_obs)

        writer.close()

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


class StableBaselinesAgentFactory(BaseAgent):
    agent_image = 'agent-sbl'

    folder = None
    learner = True
    sbl_agent = None
    algorithm = None

    def __init__(self, character=characters.Bomber,algorithm='ppo'):
        super(StableBaselinesAgentFactory, self).__init__(character)
        self.algorithm = algorithm

        print('StableBaselinesAgentFactory __init__', self, self.__repr__(),'PID:',os.getpid())

    def set_file(self,filename):
        self.folder=filename
        self.sbl_agent.folder=filename

    def featurize(self,states):
        ot = ObsTransformer()
        self._states = ot.obs_preproc_strategy(states,'board_3d')
        return self._states


    def act(self, states, deterministic=False, action_space=None):
        obs = self.featurize(states)
        if 0:
            print('ACT self:',self, self.__repr__() ,'PID:',os.getpid())
            print('ACT self.sbl_agent:',self.sbl_agent, self.sbl_agent.__repr__() ,'PID:',os.getpid())
            print('ACT self.sbl_agent.inner_agent:',self.sbl_agent.inner_agent, self.sbl_agent.inner_agent.__repr__() ,'PID:',os.getpid())
        action, _states = self.sbl_agent.inner_agent.predict(obs)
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
        #input_shape = ObsTransformer.obs_space_shape_detailed()

        #board_input_shape = ObsTransformer.obs_space_shape_detailed()[0]
        #env.observation_space = spaces.box.Box( high=1.0, low=0.0, shape=board_input_shape)
        env.observation_space = ObsTransformer.obs_space_shape_detailed()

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

        self.sbl_agent.env = env
        self.sbl_agent.lr = lr
        self.sbl_agent.log_dir = log_dir

        return self.sbl_agent



