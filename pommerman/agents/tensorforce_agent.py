"""
A Work-In-Progress agent using Tensorforce
"""
from . import BaseAgent
from .agentlibs import *
from .. import characters
from gym import spaces
import tensorforce
from tensorforce.agents import PPOAgent, DQNNstepAgent, DQNAgent
import numpy as np
from pommerman import constants
from pommerman import pomsettings
from pommerman import utility
import os
from tensorforce.execution import Runner

import types

def reset_method(target):
    pass


class WrappedAgent(object):

    # this is v0 env featurizer

    '''
    First time through: we get all agents obs [list]
    Second time throuh: we get only one agents obs [dict] ???
    '''
    def act(self, states, deterministic=False, independent=False, fetch_tensors=None, buffered=True):
        ot = ObsTransformer()
        featurized_states = ot.featurize_partial(states)
        return super(WrappedAgent, self).act(featurized_states , deterministic, independent, fetch_tensors, buffered)



class TensorforceSavableModel:
    def pom_save_model(self, agentlabel):
        print("Saving agent ", agentlabel)
        self.save_model(agentlabel + '/')

    def pom_load_model(self, agentlabel):
        # print(ss)

        # make folder, or load agent
        try:
            os.mkdir(agentlabel)
            print("NEW agent ", agentlabel)
        except FileExistsError:
            print("Loading agent ", agentlabel)
            try:
                self.restore_model(agentlabel + '/')
            except:
                print("FAILED loading agent ", agentlabel)
        return

    pass


class PPOAgentWrapped(TensorforceSavableModel,WrappedAgent,PPOAgent):
    pass

class DQNAgentWrapped(TensorforceSavableModel,WrappedAgent,DQNAgent):
    pass

class DQNNstepAgentWrapped(TensorforceSavableModel,WrappedAgent,DQNNstepAgent):
    pass



class TensorForceAgent(BaseAgent):
    """The TensorForceAgent. Acts through the algorith, not here."""
    learner = True
    agent_image = 'agent-tf'

    def __init__(self, character=characters.Bomber, algorithm='ppo'):
        super(TensorForceAgent, self).__init__(character)
        self.algorithm = algorithm

    def act(self, obs, action_space):
        """This agent has its own way of inducing actions. See train_with_tensorforce."""
        return None

    def get_runner(self, env):
        runner = Runner(agent=self.agent, environment=env)
        return runner

    def initialize(self, env, lr=0.0001):

        if type(env.action_space) == spaces.Tuple:
            actions = {
                str(num): {
                    'type': int,
                    'num_actions': space.n
                } for num, space in enumerate(env.action_space.spaces)
            }
        else:
            actions = dict(type='int', num_actions=env.action_space.n)

        print("shape : ",ObsTransformer.obs_space_shape().shape)

        if self.algorithm == "ppo":

            agent= PPOAgentWrapped(
                states=dict(type='float', shape=ObsTransformer.obs_space_shape().shape ),
                actions=actions,
                discount=0.99,
                double_q_model=True,
                network=[
                    #dict(type='dense', size=64),
                    dict(type='dense', size=32),
                    #dict(type='dense', size=64),
                    #dict(type='dense', size=64)
                ],
                #baseline=None, #dict(type='mlp',sizes= [64,] ),
                #batching_capacity=5000,
                batching_capacity=10000, # last run: 1000
                step_optimizer=dict(type='adam', learning_rate=lr),
                #baseline_mode='states',
                #gae_lambda=0.97
            )

        if self.algorithm == "dqn":
            agent =  DQNAgentWrapped(
                states=dict(type='float', shape=ObsTransformer.obs_space_shape().shape),
                actions=actions,
                batching_capacity=10000,
                target_sync_frequency=10,
                double_q_model=True,
                network=[
                    dict(type='dense', size=32),
                    #dict(type='dense', size=32),
                    #dict(type='dense', size=64),
                    #dict(type='dense', size=64)
                    ],
                optimizer=dict(type='adam', learning_rate=lr) )


        '''
        update_mode=dict(
            unit='timesteps',
            batch_size=32,
            frequency=4
        ),
        memory=dict(
            type='replay',
            include_next_states=True,
            capacity=(5000 * 32)
        ),
        batching_capacity=50000,
        double_q_model = True,
        optimizer=dict(type='adam', learning_rate=1e-3)
        '''

        if self.algorithm == "ndqn":
            agent = DQNNstepAgentWrapped(
                states=dict(type='float', shape=ObsTransformer.obs_space_shape().shape),
                actions=actions,
                network=[
                    dict(type='dense', size=32),
                    #dict(type='dense', size=32),
                    #dict(type='dense', size=64),
                    #dict(type='dense', size=64)
                ],
                batching_capacity=10000,
                target_sync_frequency=100,
                double_q_model=True,
                optimizer=dict(type='adam', learning_rate=lr))

        if agent:
            self.agent = agent
            self.agent.lr = lr
            return self.agent

        return None




    def __getattr__(self, attr):
        return super().__getattr__(attr)





import keras
from keras.models import Sequential
from keras.layers import Dense, Activation, Flatten, Convolution2D, Permute, Add, Lambda
from keras.optimizers import Adam
import keras.backend as K


import rl.agents.dqn
from rl.policy import LinearAnnealedPolicy, BoltzmannQPolicy, EpsGreedyQPolicy, GreedyQPolicy
from rl.memory import SequentialMemory
from rl.core import Processor
from rl.callbacks import FileLogger, ModelIntervalCheckpoint
from keras.layers import Dense, Input, GlobalMaxPooling1D, InputLayer, Conv2D, Conv1D, Reshape,MaxPooling1D,  MaxPooling2D, BatchNormalization, Subtract
from keras import backend as K

regime_params_base = {
	'gamma': 0.98,
	'epsilon-train': 0.2,
	'epsilon-chaos': 0.2,
	'delta_window':0.2,
	'learning_rate': 1e-3,
	'memory_batch_size': 128, 'steps_warmup': 1, 'steps_target_model_update': 500, 'steps_per_iter': 200,
	'test_rounds': 50,
	'memory_iterations_per_save': 3,
	'reward_invalid_move': -2.0
}

import types





class AgentBridge_KerasRL_Pomm(object):
    episode = 0
    timestep = 0  # reffd from execution/runner.py", line 93
    modelfile = ''

    def reset(self):
        pass

    def act(self, states,deterministic):
        ot = ObsTransformer()
        featurized_states = ot.featurize_partial(states)
        return self.forward(featurized_states)

    def observe(self, terminal, reward):
        # dqn-agent internals
        learning_mode=True
        if learning_mode:
            return self.backward(reward,terminal)
        else:
            metrics = [np.nan for _ in self.metrics_names]
            return metrics

    def should_stop(self):
        return False

    def pom_save_model(self,folder):
        modelfile = folder + '/modelfile.bin'
        self.save_weights(modelfile, overwrite=True)
        print('Agent: Saved (need to save memory too)')

    def pom_load_model(self,folder):
        try:
            modelfile = folder + '/modelfile.bin'
            self.load_weights(modelfile )
            print('Agent: Loaded')
        except:
            print('Agent: Load failed')
            return




class KRL_BridgedAgent( rl.agents.dqn.DQNAgent, AgentBridge_KerasRL_Pomm):
    pass






class KerasRLAgent(BaseAgent):

    agent_image = 'agent-krl'

    learner = True
    algorithm = None
    krl_agent = None

    def __init__(self, character=characters.Bomber, algorithm='dqn'):
        super(KerasRLAgent, self).__init__(character)
        self.algorithm = algorithm

    def act(self, obs, action_space):
        """This agent has its own way of inducing actions. See train_with_tensorforce."""
        return self.krl_agent.act(obs)


    def initialize(self, env):
        if type(env.action_space) == spaces.Tuple:
            actions = {
                str(num): {
                    'type': int,
                    'num_actions': space.n
                } for num, space in enumerate(env.action_space.spaces)
            }
        else:
            actions = dict(type='int', num_actions=env.action_space.n)

        if self.algorithm == "dqn":
            regime_params = regime_params_base
            out_width=env.action_space.n

            input_shape = ObsTransformer.obs_space_shape().shape
            input_x = Input(shape=(1,) + input_shape)
            #x = Reshape((1, 2, 2))(x)

            # When instantiating agent network, multiply board
            # by -1 or +1 depending on which side agent is playing.
            # This allows agent to otherwise be ambivalent to side.
            x = Flatten()(input_x)
            x = BatchNormalization()(x)
            x = Activation('relu')(x)
            x = Dense(32)(x)
            x = BatchNormalization()(x)
            x = Activation('relu')(x)
            x = Dense(out_width)(x)
            predictions = Activation('linear')(x)

            model = keras.models.Model(inputs=input_x, outputs=predictions)

            # see https://github.com/keras-rl/keras-rl/blob/master/examples/duel_dqn_cartpole.py
            memory = SequentialMemory(limit=500000, window_length=1)

            '''
            test_policy = ValidGreedyQPolicy()
            test_policy = ValidGreedyQPolicy()
            test_policy.env=env
            policy = ValidEpsGreedyQPolicy(0.1)
            policy.env=env
            '''

            policy = EpsGreedyQPolicy(regime_params['epsilon-train'])
            # policy = ValidEpsGreedyQPolicy(0.1)
            policy.env = env

            test_policy = None
            # GreedyQPolicy

            self.krl_agent = KRL_BridgedAgent(model=model, batch_size=regime_params['memory_batch_size'], gamma=regime_params['gamma'],
                           nb_actions=env.action_space.n, memory=memory, nb_steps_warmup=regime_params['steps_warmup'],
                           target_model_update=regime_params['steps_target_model_update'], policy=policy, test_policy=test_policy,
                           enable_double_dqn=True) #, enable_dueling_dqn=True )

            self.krl_agent.lr=regime_params['learning_rate']
            self.krl_agent.compile(optimizer=Adam(lr=self.krl_agent.lr), metrics=['mae'])

            self.krl_agent.reset = types.MethodType(reset_method, self.krl_agent)
            self.krl_agent.episode=0
            self.krl_agent.training = True

        return self.krl_agent


    def set_learning_rate(self,lr):
        print('Setting LR to ',lr)
        self.krl_agent.lr = lr
        self.krl_agent.compile(optimizer=Adam(lr=self.krl_agent.lr), metrics=['mae'])





















import tensorflow as tf
slim = tf.contrib.slim
import dopamine
import dopamine.agents.rainbow.rainbow_agent
import dopamine.agents.implicit_quantile.implicit_quantile_agent
import dopamine.agents.dqn.dqn_agent



class DopamineBridgedAgent_Pomm(object):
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
        self._states = ot.featurize_partial(states)
        return self._states

    def act(self, states, deterministic):
        self.featurize(states)
        return self._select_action()




    def observe(self, terminal, reward):
        # dqn-agent internals
        learning_mode = False # True
        if learning_mode:
          return self.step(reward, self._state) #, terminal)
        else:
          metrics = [np.nan for _ in self.metrics_names]
          return metrics

    def should_stop(self):
      return False

    def pom_save_model(self, folder):
      #modelfile = folder + '/modelfile.bin'
      self.bundle_and_checkpoint(folder, 1)
      print('Agent: Saved (apparently memory is automatically saved too)')

    def pom_load_model(self, folder):
      try:
          #modelfile = folder + '/modelfile.bin'
          if self.unbundle(folder, 1 , {} ):
              print('Agent: Loaded (supposedly memory is automatically loaded too)')
      except:
          print('Agent: Load failed')
          return


import time
import keras
from keras import backend as K
import math

#class Pom_BridgedAgent_Dopamine( dopamine.agents.rainbow.rainbow_agent.RainbowAgent, DopamineBridgedAgent_Pomm):
class Pom_BridgedAgent_DopamineIQ( dopamine.agents.implicit_quantile.implicit_quantile_agent.ImplicitQuantileAgent, DopamineBridgedAgent_Pomm):
    _num_atoms = 51 # probabilty buckets

    def _old_network_template(self, state):
        """Builds the convolutional network used to compute the agent's Q-values.
		Args:
		  state: `tf.Tensor`, contains the agent's current state.
		Returns:
		  net: _network_type object containing the tensors output by the network.
		"""
        # net = tf.div(net, 255.)
        # net = slim.conv2d(net, 32, [8, 8], stride=4)
        # net = slim.conv2d(net, 64, [4, 4], stride=2)
        # net = slim.conv2d(net, 64, [3, 3], stride=1)
        # net = slim.conv2d(net, 32, [8, 8], stride=4)

        net = tf.cast(state, tf.float32)
        net = slim.flatten(net)
        # net = slim.fully_connected(net, 32)
        net = slim.fully_connected(net, 64)
        net = slim.fully_connected(net, 64)
        q_values = slim.fully_connected(net, self.num_actions, activation_fn=None)

        return self._get_network_type()(q_values)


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


#class Pom_BridgedAgent_Dopamine( dopamine.agents.rainbow.rainbow_agent.RainbowAgent, DopamineBridgedAgent_Pomm):
class Pom_BridgedAgent_DopamineRainbow( dopamine.agents.rainbow.rainbow_agent.RainbowAgent, DopamineBridgedAgent_Pomm):
    _num_atoms = 11 # probabilty buckets

    def _old_network_template(self, state):
        """Builds the convolutional network used to compute the agent's Q-values.
		Args:
		  state: `tf.Tensor`, contains the agent's current state.
		Returns:
		  net: _network_type object containing the tensors output by the network.
		"""
        # net = tf.div(net, 255.)
        # net = slim.conv2d(net, 32, [8, 8], stride=4)
        # net = slim.conv2d(net, 64, [4, 4], stride=2)
        # net = slim.conv2d(net, 64, [3, 3], stride=1)
        # net = slim.conv2d(net, 32, [8, 8], stride=4)

        net = tf.cast(state, tf.float32)
        net = slim.flatten(net)
        # net = slim.fully_connected(net, 32)
        net = slim.fully_connected(net, 64)
        net = slim.fully_connected(net, 64)
        q_values = slim.fully_connected(net, self.num_actions, activation_fn=None)

        return self._get_network_type()(q_values)

    def _network_template(self, state):
        weights_initializer = slim.variance_scaling_initializer(
        factor=1.0 / np.sqrt(3.0), mode='FAN_IN', uniform=True)

        net = tf.cast(state, tf.float32)
        net = slim.flatten(net)
        net = slim.fully_connected(net, 64)

        '''
        net = tf.div(net, 255.)
        net = slim.conv2d(
        net, 32, [8, 8], stride=4, weights_initializer=weights_initializer)
        net = slim.conv2d(
        net, 64, [4, 4], stride=2, weights_initializer=weights_initializer)
        net = slim.conv2d(
        net, 64, [3, 3], stride=1, weights_initializer=weights_initializer)
        net = slim.flatten(net)
        net = slim.fully_connected(
        net, 512, weights_initializer=weights_initializer)
        '''

        net = slim.fully_connected(
        net,
        self.num_actions * self._num_atoms,
        activation_fn=None,
        weights_initializer=weights_initializer)

        logits = tf.reshape(net, [-1, self.num_actions, self._num_atoms])
        probabilities = tf.contrib.layers.softmax(logits)
        q_values = tf.reduce_sum(self._support * probabilities, axis=2)
        return self._get_network_type()(q_values, logits, probabilities)



class Pom_BridgedAgent_DopamineDqn(dopamine.agents.dqn.dqn_agent.DQNAgent, DopamineBridgedAgent_Pomm):

    _num_atoms = 1 #51 # probabilty buckets

    def _network_template(self, state):
        """Builds the convolutional network used to compute the agent's Q-values.
        Args:
          state: `tf.Tensor`, contains the agent's current state.
        Returns:
          net: _network_type object containing the tensors output by the network.
        """
        #net = tf.div(net, 255.)
        #net = slim.conv2d(net, 32, [8, 8], stride=4)
        #net = slim.conv2d(net, 64, [4, 4], stride=2)
        #net = slim.conv2d(net, 64, [3, 3], stride=1)
        #net = slim.conv2d(net, 32, [8, 8], stride=4)

        net = tf.cast(state, tf.float32)
        net = slim.flatten(net)
        #net = slim.fully_connected(net, 32)
        net = slim.fully_connected(net, 64)
        net = slim.fully_connected(net, 64)
        q_values = slim.fully_connected(net, self.num_actions, activation_fn=None)

        return self._get_network_type()(q_values)



class DopamineRunner(tensorforce.execution.base_runner.BaseRunner):

    def close(self):
        pass

    def run(self, num_timesteps=None, num_episodes=None, max_episode_timesteps=None, deterministic=False,
            episode_finished=None, summary_report=None, summary_interval=None, timesteps=None, episodes=None
            ):
        """
        Args:
            timesteps (int): Deprecated; see num_timesteps.
            episodes (int): Deprecated; see num_episodes.
        """
        #print('DopamineRunner')

        # figure out whether we are using the deprecated way of "episode_finished" reporting
        old_episode_finished = False

        episodes_done_now = 0

        # Keep track of episode reward and episode length for statistics.
        self.start_time = time.time()

        #init_op = tf.initialize_all_variables()
        init_op = tf.global_variables_initializer()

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
            while True:
                #print('within-episode loop')
                #print(state)

                # dopamine: runner
                # see:

                observation, terminal, step_reward  = self.environment.execute(action)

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


class DopamineAgentFactory(BaseAgent):
    agent_image = 'agent-dopamine'

    learner = True
    dopamine_agent = None
    algorithm = None

    def __init__(self, character=characters.Bomber,algorithm='rainbow'):
        super(DopamineAgentFactory, self).__init__(character)
        self.algorithm = algorithm

    def act(self, obs, action_space):
        """This agent has its own way of inducing actions. See train_with_tensorforce."""
        return self.dopamine_agent.act(obs)

    def get_runner(self, env):
        runner = DopamineRunner(agent=self.dopamine_agent, environment=env)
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

        self._sess = tf.Session('', config=tf.ConfigProto(allow_soft_placement=True))

        if self.algorithm == "rainbow":
            out_width=env.action_space.n

            input_shape = ObsTransformer.obs_space_shape().shape

            dopamine.agents.dqn.dqn_agent.OBSERVATION_SHAPE = input_shape[0]
            dopamine.agents.dqn.dqn_agent.STACK_SIZE = 1 #

            # see:
            # top level training: https://github.com/google/dopamine/blob/master/dopamine/atari/train.py ->
            # calls: https://github.com/google/dopamine/blob/master/dopamine/atari/run_experiment.py

            # originally this used rmsoptimizer
            optimizer = tf.train.AdamOptimizer(learning_rate=lr)

            self.dopamine_agent = Pom_BridgedAgent_DopamineRainbow(self._sess, num_actions=env.action_space.n,
                min_replay_history = 32,    # minimize to batch size allows learning right away. good for bombdodger, unclear if good for more complex envs
                target_update_period=100,   # 100: great. 1000: works  10: blazing fast learn (at least at beg), 10k: slower?
                epsilon_train=0.05,  # was 0.01.  But 0.5 and 0.00001 both work to some extent ((?)
                epsilon_eval=0.001,
                epsilon_decay_period=3000,  # too high doesnt help.
                optimizer=optimizer,
                update_period=2,    # 4: default.  1:  . 50: bad learning.  Interact with learning rate?
                update_horizon=4, # n-step
                vmax = 2.0
            )

            #agent._replay_scheme = 'uniform'
            self.dopamine_agent._replay_scheme = 'prioritized'

        if self.algorithm == "iq":
            out_width=env.action_space.n

            input_shape = ObsTransformer.obs_space_shape().shape

            dopamine.agents.dqn.dqn_agent.OBSERVATION_SHAPE = input_shape[0]
            dopamine.agents.dqn.dqn_agent.STACK_SIZE = 1 #

            # see:
            # top level training: https://github.com/google/dopamine/blob/master/dopamine/atari/train.py ->
            # calls: https://github.com/google/dopamine/blob/master/dopamine/atari/run_experiment.py

            # originally this used rmsoptimizer
            optimizer = tf.train.AdamOptimizer(learning_rate=lr)

            self.dopamine_agent = Pom_BridgedAgent_DopamineIQ(self._sess, num_actions=env.action_space.n,
                kappa=1.0,
                num_tau_samples=32,
                num_tau_prime_samples=32,
                num_quantile_samples=32,
                quantile_embedding_dim=4 #64
                #min_replay_history = 32,    # minimize to batch size allows learning right away. good for bombdodger, unclear if good for more complex envs
                #target_update_period=100,   # 100: great. 1000: works  10: blazing fast learn (at least at beg), 10k: slower?
                #epsilon_train=0.05,  # was 0.01.  But 0.5 and 0.00001 both work to some extent ((?)
                ##epsilon_eval=0.001,
                #epsilon_decay_period=3000,  # too high doesnt help.
                #optimizer=optimizer,
                ##update_period=2,    # 4: default.  1:  . 50: bad learning.  Interact with learning rate?
                #update_horizon=4 # n-step
            )


        if self.algorithm == "dqn":
            out_width=env.action_space.n

            input_shape = ObsTransformer.obs_space_shape().shape

            dopamine.agents.dqn.dqn_agent.OBSERVATION_SHAPE = input_shape[0]
            dopamine.agents.dqn.dqn_agent.STACK_SIZE = 1 #

            # see:
            # top level training: https://github.com/google/dopamine/blob/master/dopamine/atari/train.py ->
            # calls: https://github.com/google/dopamine/blob/master/dopamine/atari/run_experiment.py

            self._sess = tf.Session('', config=tf.ConfigProto(allow_soft_placement=True))

            # originally this used rmsoptimizer
            optimizer = tf.train.AdamOptimizer(learning_rate=lr)

            self.dopamine_agent = Pom_BridgedAgent_DopamineDqn(self._sess, num_actions=env.action_space.n,
                min_replay_history = 32,    # minimize
                target_update_period=100,   # 100: great. 1000: works  10: blazing fast learn (at least at beg), 10k: slower?
                epsilon_train=0.05,  # was 0.01.  But 0.5 and 0.00001 both work to some extent ((?)
                epsilon_eval=0.001,
                epsilon_decay_period=3000,  # too high doesnt help.
                optimizer=optimizer,
                update_period=2,    # 4: default.  1:  . 50: bad learning.  Interact with learning rate?
                update_horizon=4 # n-step
            ) #, enable_dueling_dqn=True )


            # eval_mode == False # means training
            #self.dopamine_agent.eval_mode = False


        self._sess.run(tf.global_variables_initializer())
        K.set_session(self._sess)
        # not used
        self.dopamine_agent.lr=lr


        return self.dopamine_agent


