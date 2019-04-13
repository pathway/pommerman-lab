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
        self.__replay.memory.reset()    # should work on both circular and prioritized replays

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
      #modelfile = folder + '/modelfile.bin'
      self.bundle_and_checkpoint(folder, 1)
      print('Agent: Saved (apparently memory is automatically saved too)')

    def pom_load_model(self, folder):
        try:
            #modelfile = folder + '/modelfile.bin'
            if self.unbundle(folder, 1 , {} ):
                print('Agent: Loaded (supposedly memory is automatically loaded too)')
                print('Memory (full, total):',self._replay.memory.get_stats())

        except:
            print('Agent: Load failed')
            return

    #Dopamine runner does not use these
    def observe(self, terminal, reward):
      pass
    def should_stop(self):
      return False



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

        writer = tf.summary.FileWriter("tf_output_logdir", self.agent._sess.graph)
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

#class Pom_BridgedAgent_Dopamine( dopamine.agents.rainbow.rainbow_agent.RainbowAgent, DopamineBridgedAgent_Pomm):
class Pom_BridgedAgent_DopamineIQ( dopamine.agents.implicit_quantile.implicit_quantile_agent.ImplicitQuantileAgent, DopamineBridgedAgent_Pomm):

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


#class Pom_BridgedAgent_Dopamine( dopamine.agents.rainbow.rainbow_agent.RainbowAgent, DopamineBridgedAgent_Pomm):
class Pom_BridgedAgent_DopamineRainbow( dopamine.agents.rainbow.rainbow_agent.RainbowAgent, DopamineBridgedAgent_Pomm):

    _num_atoms = 11 # probabilty buckets

    def _network_template(self, state):
        weights_initializer = slim.variance_scaling_initializer(
        factor=1.0 / np.sqrt(3.0), mode='FAN_IN', uniform=True)

        net = tf.cast(state, tf.float32)
        net = slim.flatten(net)
        net = slim.fully_connected(net, 64)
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
        return self._get_network_type()(q_values )



import collections

class Pom_BridgedAgent_DopamineDqn_RickRoller(Pom_BridgedAgent_DopamineDqn):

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
        aux_values = slim.fully_connected(net, self.num_actions, activation_fn=None)

        return self._get_network_type()(q_values, aux_values )

    def post_setup(self):
        self._output_aux = self._net_outputs.aux_output_1

    def _get_network_type(self):
        return collections.namedtuple('DQN_network', ['q_values','aux_output_1'])

    def _build_train_op(self):
        """Builds a training op.

		Returns:
		  train_op: An op performing one step of training from replay data.
		"""
        replay_action_one_hot = tf.one_hot(
            self._replay.actions, self.num_actions, 1., 0., name='action_one_hot')
        replay_chosen_q = tf.reduce_sum(
            self._replay_net_outputs.q_values * replay_action_one_hot,
            reduction_indices=1,
            name='replay_chosen_q')

        target = tf.stop_gradient(self._build_target_q_op())
        loss = tf.losses.huber_loss(
            target, replay_chosen_q, reduction=tf.losses.Reduction.NONE)

        #loss2 = tf.losses.huber_loss( self._replay.states , self._replay.next_states , reduction=tf.losses.mean_squared_error )

        return self.optimizer.minimize(tf.reduce_mean(loss)) #+loss2))

    def _select_action_deterministic(self):
        # tf.Print(self._net_outputs, self.state)
        # tf.Print(self._net_outputs.q_values)
        # print('q_values:',q_values)
        # print('q_values:',self._net_outputs.q_values)
        res = self._sess.run([self._q_argmax, self._q_values,self._output_aux], {self.state_ph: self.state})

        self._output_aux_cache = res[2][0]
        #print('_output_aux_cache :',self._output_aux_cache )
        self._q_values_cache = res[1][0]
        # for idx, val in enumerate(self._q_values_cache):
        self._q_values_dict = {'stop': self._q_values_cache[0],
                               'lf': self._q_values_cache[1],
                               'dn': self._q_values_cache[2],
                               'lf': self._q_values_cache[3],
                               'rt': self._q_values_cache[4],
                               'bom': self._q_values_cache[5]
                               }
        #print(self._q_values_dict)
        return res[0]

    def _select_action(self, deterministic=False):
        return self._select_epsilon_sigma_action(deterministic)

    def _select_epsilon_sigma_action(self, deterministic=False):
        """Select an action from the set of available actions.

        Chooses an action randomly with probability self._calculate_epsilon(), and
        otherwise acts greedily according to the current Q-value estimates.

        Returns:
        int, the selected action.
        """
        det_action = self._select_action_deterministic()
        #if deterministic:
        #    return det_action

        self.epsilon_current = self.epsilon_eval if self.eval_mode else self.epsilon_fn(
            self.epsilon_decay_period,
            self.training_steps,
            self.min_replay_history,
            self.epsilon_train)

        #print(self._q_values_cache)
        q_max = np.max(self._q_values_cache)
        q_min = np.min(self._q_values_cache)
        q_delta = q_max-q_min

        # not used
        #self.sigma_floor = 0.1
        #self.sigma_current = 2.0*(self.epsilon_current + self.sigma_floor) * q_max
        #noise = np.random.normal(0.0, self.sigma_current, 1)


        DELTA_RATIO = 0.75
        Q_HARDFLOOR = 0.0 # never allow any action under this Q value

        sampled_floor = q_min + q_delta*DELTA_RATIO # np.abs(np.random.normal(0.0, self.sigma_current, 1)[0])
        #print(sampled_floor)

        allowed=[]
        iter = np.nditer(self._q_values_cache, flags=['f_index'])
        while not iter.finished:
            if iter[0] >= sampled_floor and iter[0] >= Q_HARDFLOOR:
                allowed.append(iter.index)
            iter.iternext()

        if allowed: sigma_action = random.choice(allowed)
        else: sigma_action = det_action

        #print('q:',self._q_values_dict,'sampled_floor:',sampled_floor,'allowed:',allowed)

        #print('epsilon',self.epsilon_current)
        '''
        if random.random() <= self.epsilon_current:
            # Choose a random action from those with Q value
            # within random X : q_sigma deviations away from the Q_max
            return random.randint(0, self.num_actions - 1)
        else:
        '''
        if deterministic:
            return sigma_action # self._select_action_deterministic()

        if random.random() <= self.epsilon_current:
            return random.randint(0, self.num_actions - 1)

        return sigma_action



class DopamineAgentFactory(BaseAgent):
    agent_image = 'agent-dopamine'

    learner = True
    dopamine_agent = None
    algorithm = None

    def __init__(self, character=characters.Bomber,algorithm='rickroller'):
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

        # default shapes
        out_width = env.action_space.n
        input_shape = ObsTransformer.obs_space_shape_detailed()

        dopamine.agents.dqn.dqn_agent.OBSERVATION_SHAPE = input_shape[0]    # dopamine OBSERVATION_SHAPE can be a tuple
        dopamine.agents.dqn.dqn_agent.STACK_SIZE = 1  # number of complete past frames


        if self.algorithm == "rainbow":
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
                #OBSERVATION_SHAPE=input_shape,STACK_SIZE=1,
                vmax = 2.0
            )


        if self.algorithm == "iq":
            optimizer = tf.train.AdamOptimizer(learning_rate=lr)
            self.dopamine_agent = Pom_BridgedAgent_DopamineIQ(self._sess, num_actions=env.action_space.n,
                kappa=1.0,
                num_tau_samples=32,
                num_tau_prime_samples=32,
                num_quantile_samples=32,
                quantile_embedding_dim=4 #64
            )


        if self.algorithm == "dqn":
            # originally this used rmsoptimizer
            optimizer = tf.train.AdamOptimizer(learning_rate=lr)
            self.dopamine_agent = Pom_BridgedAgent_DopamineDqn(self._sess, num_actions=env.action_space.n,
                min_replay_history = 32,    # minimize
                target_update_period=100,   # 100: great. 1000: works  10: blazing fast learn (at least at beg), 10k: slower?
                epsilon_train=0.05,  # was 0.01.  But 0.5 and 0.00001 both work to some extent ((?)
                epsilon_eval=0.001,
                epsilon_decay_period=5000,  # too high doesnt help.
                optimizer=optimizer,
                update_period=2,    # 4: default.  1:  . 50: bad learning.  Interact with learning rate?
                update_horizon=4, # n-step
                #OBSERVATION_SHAPE = input_shape, STACK_SIZE = 1,
            ) #, enable_dueling_dqn=True )

        if self.algorithm == "rickroller":
            self.agent_image = 'agent-rick'

            # originally this used rmsoptimizer
            print("")
            print("  _,.-'~'-.,__,.-'~'-.,__,.-'~'-.,__,.-'~'-.,__,.-'~'-.,_")
            print("")
            print("        R.I.C.K. R o L l A       (╯°□°）╯︵ ┻━┻ ")
            print("")
            print("  _,.-'~'-.,__,.-'~'-.,__,.-'~'-.,__,.-'~'-.,__,.-'~'-.,_")
            print("")

            # Reasonably Incompetent Champion Karateka
            # Reinforcement Learning Agent
            optimizer = tf.train.AdamOptimizer(learning_rate=lr)
            self.dopamine_agent = Pom_BridgedAgent_DopamineDqn_RickRoller(self._sess, num_actions=env.action_space.n,
                min_replay_history=32,  # minimize
                target_update_period=100,
                # 100: great. 1000: works  10: blazing fast learn (at least at beg), 10k: slower?
                epsilon_train=0.05,
                # was 0.01.  But 0.5 and 0.00001 both work to some extent ((?)
                epsilon_eval=0.001,
                epsilon_decay_period=5000,  # too high doesnt help.
                optimizer=optimizer,
                update_period=2,
                # 4: default.  1:  . 50: bad learning.  Interact with learning rate?
                update_horizon=4  # n-step
                )  # , enable_dueling_dqn=True )
            self.dopamine_agent.post_setup()

            # eval_mode == False # means training
            #self.dopamine_agent.eval_mode = False


        if self.algorithm == "rubicon":
            self.agent_image = 'agent-rubicon'

            dopamine.agents.dqn.dqn_agent.OBSERVATION_SHAPE = input_shape  # dopamine OBSERVATION_SHAPE

        # originally this used rmsoptimizer
            print("")
            print("  <<>> <<>> <<>> <<>> <<>> r u b i c o n <<>> <<>> <<>> <<>> <<>>  ")
            print("")
            print("{0}   _ _ _\n{0}  /_/_/_/\\\n{0} /_/_/_/\/\\\n{0}/_/_/_/\/\/\\\n{0}\_\_\_\/\/\/\n{0} \_\_\_\/\/\n{0}  \_\_\_\/".format("                           "))
            print("")
            print("")
            print("  <<>> <<>> <<>> <<>> <<>> r u b i c o n <<>> <<>> <<>> <<>> <<>>  ")
            print("")


            # Reasonably Incompetent Champion Karateka
            # Reinforcement Learning Agent
            optimizer = tf.train.AdamOptimizer(learning_rate=lr)
            self.dopamine_agent = Pom_BridgedAgent_DopamineDqn_Rubicon(self._sess, num_actions=env.action_space.n,
                min_replay_history=600,  # minimize
                target_update_period=1000,
                # 100: great. 1000: works  10: blazing fast learn (at least at beg), 10k: slower?
                epsilon_train=0.1,
                # was 0.01.  But 0.5 and 0.00001 both work to some extent ((?)
                epsilon_eval=0.001,
                epsilon_decay_period=1000,  # too high doesnt help.
                optimizer=optimizer,
                update_period=20,
                # 4: default.  1:  . 50: bad learning.  Interact with learning rate?
                update_horizon=1  # n-step
                )  # , enable_dueling_dqn=True )
            #self.dopamine_agent.post_setup()

            # eval_mode == False # means training
            #self.dopamine_agent.eval_mode = False




        self._sess.run(tf.global_variables_initializer())

        # not used
        self.dopamine_agent.lr=lr

        print('Memory (full, total):',self.dopamine_agent._replay.memory.get_stats())

        return self.dopamine_agent





class Pom_BridgedAgent_DopamineDqn_Rubicon(dopamine.agents.dqn.dqn_agent.DQNAgent, DopamineBridgedAgent_Pomm):

    def featurize(self,states):
        ot = ObsTransformer()
        states_dict = ot.featurize_partial(states)
        self._states = states_dict['allboards'] # only use board tensor as obs
        return self._states


    def _network_template(self, state):
        """Builds the convolutional network used to compute the agent's Q-values.
        Args:
          state: `tf.Tensor`, contains the agent's current state.
        Returns:
          net: _network_type object containing the tensors output by the network.
        """
        #print(net)

        # input with viewsize=4: 1, 11, 9, 9, 1

        # (batch, depth, height, width, channels)
        net = tf.cast(state, tf.float32)
        net = slim.conv3d(net, 3, [11, 5, 5], stride=[11,2,2], padding="VALID")
        net = slim.flatten(net)
        #net = slim.fully_connected(net,8)
        q_values = slim.fully_connected(net, self.num_actions, activation_fn=None)
        res =  self._get_network_type()(q_values )

        # summarize onscreen at startup
        model_vars = tf.trainable_variables()
        slim.model_analyzer.analyze_vars(model_vars, print_info=True)
        #for variable in slim.get_model_variables():
        #    tf.summary.histogram(variable.op.name, variable)
        #tf.contrib.layers.summarize_tensors()

        return res

