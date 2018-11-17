"""Implementation of a simple deterministic agent using Docker."""

from pommerman import agents
from pommerman.runner import DockerAgentRunner

import pommerman
import pommerman.agents
import pommerman.agents.stable_baselines_agent

from pommerman.cli.cliutil import *


from pommerman import pomsettings
from abc import ABC
pomsettings.pomset.args = ABC()
#object
pomsettings.pomset.args.futron = False
pomsettings.pomset.args.centron = True

import gym
import numpy as np
from stable_baselines.common.vec_env import DummyVecEnv

import pommerman.obs_transformer
import stats_help
import pommerman.memtron

DETERMINISTIC_UNSTUCK = True


class MyAgent(DockerAgentRunner):
    '''An example Docker agent class'''
    memtron=None
    centron=None

    pos_hist=None
    pos_same_count=0

    def __init__(self):
        env = gym.Env()
        env.action_space = gym.spaces.discrete.Discrete(6)

        layers=44
        low = np.zeros( [11,11,layers] )
        high = np.ones( [11,11,layers] )
        env.observation_space = gym.spaces.box.Box( low, high )
        env.num_envs = 1
        dummyenv = DummyVecEnv([lambda: env])

        factory = pommerman.agents.stable_baselines_agent.StableBaselinesAgentFactory(algorithm='ppo20')

        self._agent_start = factory.initialize(dummyenv,0.001)
        agent_folder='agent-ppo20-starter'
        self._agent_start.pom_load_model(agent_folder)

        self._agent_main = factory.initialize(dummyenv,0.001)
        agent_folder='agent-ppo20-2018-11-10-Rwoodburn-1055a-good2-avg75-test01'
        self._agent_main.pom_load_model(agent_folder)

        self._agent_kick = factory.initialize(dummyenv,0.001)
        agent_folder='agent-ppo20-teamkick3'
        self._agent_main.pom_load_model(agent_folder)

        # self._agent_collapse = factory.initialize(dummyenv,0.001)
        # agent_folder='agent-collapse-01'
        # self._agent_main.pom_load_model(agent_folder)

        # need to init, really just for obs space and action space

    def act(self, obs, action_space):

        # 'game_type': 2, 'game_env': 'pommerman.envs.v0:Pomme',
        # 'position': [1,9], 'blast_strength': 4, 'can_kick': False, 'teammate': 13, 'ammo': 1,
        # 'enemies': [ 10, 12, 9], 'step_count': 0}
        import copy
        org_obs = copy.deepcopy(obs)

        #print('type(obs)',type(obs))
        if type(obs)==dict:
            if obs['step_count']==0:
                self.pos_hist=obs['position']
            else:
                if obs['position']==self.pos_hist: self.pos_same_count+=1
                else: self.pos_same_count=0

            ot = pommerman.obs_transformer.ObsTransformer()
            obs = ot.obs_preproc_strategy(obs,strat='board_3d')
            #print('type(obs)',type(obs))

        if obs.shape[2]==20: # no memtron
            if not self.memtron:
                self.memtron = pommerman.memtron.Memtron(obs.shape,enable_futron=False )
            obs = self.memtron._memerate(obs)
            if not self.centron:
                self.centron = pommerman.memtron.Centron()
            obs = self.centron.center(obs)

        deterministic=True
        if DETERMINISTIC_UNSTUCK:
            if self.pos_same_count > 10: deterministic=False # doesnt really help

        if org_obs['step_count']>500 and "v1" in org_obs['game_env'].lower(): #collaps
            #action, _states = self._agent_collapse.inner_agent.predict(obs, deterministic=deterministic)
            pass
        elif org_obs['step_count']<50:
            action, _states = self._agent_start.inner_agent.predict(obs, deterministic=deterministic)
        elif org_obs['can_kick']:
            action, _states = self._agent_kick.inner_agent.predict(obs, deterministic=deterministic)
        else:
            action, _states = self._agent_main.inner_agent.predict(obs, deterministic=deterministic)

        return int(action) #self._agent.act(observation, deterministic=True, action_space=action_space)


def main():
    '''Inits and runs a Docker Agent'''
    agent = MyAgent()
    agent.run(port=12000)


if __name__ == "__main__":
    main()
