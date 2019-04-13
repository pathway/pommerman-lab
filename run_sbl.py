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
pomsettings.pomset.args.futron = True
pomsettings.pomset.args.futron_is_remote = False
pomsettings.pomset.args.centron = True

import gym
import numpy as np
from stable_baselines.common.vec_env import DummyVecEnv

import pommerman.obs_transformer
import stats_help
import pommerman.memtron
import logging

DEBUG_LOG=False
if DEBUG_LOG:
    import logging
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


class MyAgent(DockerAgentRunner):
    '''An example Docker agent class'''
    agent=None

    def __init__(self):
        self.agent=pommerman.agents.composite_agent.PommitronAgent(remote_agents=False,futron_is_remote=False)

    def act(self, obs, action_space):
        logg('MyAgent.act',obs)
        logg('MyAgent.agent',self.agent)
        a= self.agent.act(obs,action_space)
        logg('MyAgent.agent acted',a)
        return a


def main():
    '''Inits and runs a Docker Agent'''
    agent = MyAgent()
    agent.run(port=10080)


if __name__ == "__main__":
    main()
