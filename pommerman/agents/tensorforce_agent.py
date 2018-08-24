"""
A Work-In-Progress agent using Tensorforce
"""
from . import BaseAgent
from .agentlibs import *
from .. import characters
from gym import spaces
from tensorforce.agents import PPOAgent, DQNNstepAgent, DQNAgent
import numpy as np
from pommerman import constants
from pommerman import pomsettings
from pommerman import utility
import os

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
                network=[
                    #dict(type='dense', size=32),
                    #dict(type='dense', size=32),
                    #dict(type='dense', size=64),
                    dict(type='dense', size=64)
                ],
                #baseline=None, #dict(type='mlp',sizes= [64,] ),
                #batching_capacity=5000,
                batching_capacity=1000, # last run: 1000
                step_optimizer=dict(type='adam', learning_rate=lr),
                #baseline_mode='states',
                #gae_lambda=0.97
            )

        if self.algorithm == "dqn":
            agent =  DQNAgentWrapped(
                states=dict(type='float', shape=ObsTransformer.obs_space_shape().shape),
                actions=actions,
                network=[
                    dict(type='dense', size=64),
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
            return DQNNstepAgent(
                states=dict(type='float', shape=ObsTransformer.obs_space_shape().shape),
                actions=actions,
                network=[
                    dict(type='dense', size=32),
                    dict(type='dense', size=32),
                    #dict(type='dense', size=64),
                    #dict(type='dense', size=64)
                ],
                batching_capacity=5000,
                #batching_capacity=1000,
                optimizer=dict(type='adam', learning_rate=1e-4))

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


class BridgedAgent( rl.agents.dqn.DQNAgent, AgentBridge_KerasRL_Pomm):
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

            self.krl_agent = BridgedAgent(model=model, batch_size=regime_params['memory_batch_size'], gamma=regime_params['gamma'],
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


