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







class CompositeValueAgent(base_agent.BaseAgent):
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
