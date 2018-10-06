from . import BaseAgent
from .agentlibs import *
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
from stable_baselines import A2C
from stable_baselines.common.policies import ActorCriticPolicy, FeedForwardPolicy2
import tensorflow as tf
import time
from stable_baselines.bench import Monitor


import traceback
import sys


import tensorflow as tf
slim = tf.contrib.slim


from tensorforce.contrib.openai_gym import OpenAIGym

from pprint import pprint as pp


#wrapped_env = TransformedEnv(env, visualize=args.render)  # using TransformedEnv, multi-agent env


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

    def act(self, states, deterministic):
        self.featurize(states)
        return self._select_action()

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

    def pom_save_model(self, folder):
        self.sbl_agent.save(folder)

        print('Agent: Saved (apparently memory is automatically saved too)')

    def pom_load_model(self, folder):
        try:
            self.sbl_agent.load(folder) # add more attribs?  env=env, tensorboard_log="./999_a2c_cartpole_tensorboard/", learning_rate=LR)
            print('Agent: Loaded')

        except:
            print('Agent: Load failed')
            return

    #Dopamine runner does not use these
    def observe(self, terminal, reward):
        pass
    def should_stop(self):
        return False



class StableBaselinesRunner(tensorforce.execution.base_runner.BaseRunner):

    def close(self):
        pass

    def run(self, num_timesteps=None, num_episodes=None, max_episode_timesteps=None, deterministic=False,
            episode_finished=None, summary_report=None, summary_interval=None, timesteps=None, episodes=None
            ):

        self.agent.learn(total_timesteps=max_episode_timesteps*episodes)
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









import time
import keras
from keras import backend as K
import math

class Pom_BridgedAgent_StableBaselines_A2C( stable_baselines.A2C, StableBaselinesBridgedAgent_Pomm):

    def _network_template(self, state, num_quantiles):
        r"""Builds an Implicit Quantile ConvNet.

		Takes state and quantile as inputs and outputs state-action quantile values.

		Args:
		  state: A `tf.placeholder` for the RL state.
		  num_quantiles: int, number of quantile inputs.

		Returns:
		  _network_type object containing quantile value outputs of the network.
		"""

        weights_initializer = slim.variance_scaling_initializer(
            factor=1.0 / np.sqrt(3.0), mode='FAN_IN', uniform=True)

        state_net = tf.cast(state, tf.float32)
        state_net = slim.flatten(state_net)
        # net = slim.fully_connected(net, 32)
        state_net = slim.fully_connected(state_net, 64)
        state_net = slim.fully_connected(state_net, 64)

        '''
        state_net = tf.div(state_net, 255.)
        state_net = slim.conv2d(
            state_net, 32, [8, 8], stride=4,
            weights_initializer=weights_initializer)
        state_net = slim.conv2d(
            state_net, 64, [4, 4], stride=2,
            weights_initializer=weights_initializer)
        state_net = slim.conv2d(
            state_net, 64, [3, 3], stride=1,
            weights_initializer=weights_initializer)
        state_net = slim.flatten(state_net)
        '''

        state_net_size = state_net.get_shape().as_list()[-1]
        state_net_tiled = tf.tile(state_net, [num_quantiles, 1])

        batch_size = state_net.get_shape().as_list()[0]
        quantiles_shape = [num_quantiles * batch_size, 1]
        quantiles = tf.random_uniform(
            quantiles_shape, minval=0, maxval=1, dtype=tf.float32)

        quantile_net = tf.tile(quantiles, [1, self.quantile_embedding_dim])
        pi = tf.constant(math.pi)
        quantile_net = tf.cast(tf.range(
            1, self.quantile_embedding_dim + 1, 1), tf.float32) * pi * quantile_net
        quantile_net = tf.cos(quantile_net)
        quantile_net = slim.fully_connected(quantile_net, state_net_size,
                                            weights_initializer=weights_initializer)
        # Hadamard product.
        net = tf.multiply(state_net_tiled, quantile_net)

        net = slim.fully_connected(
            net, 512, weights_initializer=weights_initializer)
        quantile_values = slim.fully_connected(
            net,
            self.num_actions,
            activation_fn=None,
            weights_initializer=weights_initializer)

        return self._get_network_type()(quantile_values=quantile_values,
                                        quantiles=quantiles)





class StableBaselinesAgentFactory(BaseAgent):
    agent_image = 'agent-sbl'

    learner = True
    sbl_agent = None
    algorithm = None

    def __init__(self, character=characters.Bomber,algorithm='a2c'):
        super(StableBaselinesAgentFactory, self).__init__(character)
        self.algorithm = algorithm

    def act(self, obs, action_space):
        """This agent has its own way of inducing actions. See train_with_tensorforce."""
        return self.sbl_agent.act(obs)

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
            optimizer = tf.train.AdamOptimizer(learning_rate=lr)

            policy_net = FeedForwardPolicy2
            LR = 0.00001

            self.sbl_agent = Pom_BridgedAgent_StableBaselines_A2C(policy_net, env, ent_coef=0.1, verbose=1, tensorboard_log=log_dir, learning_rate=LR)
            '''
                (self._sess, num_actions=env.action_space.n,
                min_replay_history = 32,    # minimize to batch size allows learning right away. good for bombdodger, unclear if good for more complex envs
                target_update_period=100,   # 100: great. 1000: works  10: blazing fast learn (at least at beg), 10k: slower?
                epsilon_train=0.05,  # was 0.01.  But 0.5 and 0.00001 both work to some extent ((?)
                epsilon_eval=0.001,
                epsilon_decay_period=3000,  # too high doesnt help.
                optimizer=optimizer,
                update_period=2,    # 4: default.  1:  . 50: bad learning.  Interact with learning rate?
                update_horizon=4, # n-step
                #OBSERVATION_SHAPE=input_shape,STACK_SIZE=1,
                vmax = 2.0
            )
            '''



        ##self._sess.run(tf.global_variables_initializer())

        # not used
        self.sbl_agent.lr=LR
        # print('Memory (full, total):',self.sbl_agent._replay.memory.get_stats())

        return self.sbl_agent


