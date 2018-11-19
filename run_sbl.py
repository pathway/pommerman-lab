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


class MyAgent(DockerAgentRunner):
    '''An example Docker agent class'''
    agent=None

    def __init__(self):
        self.agent=pommerman.agents.composite_agent.PommitronAgent()

    def act(self, obs, action_space):
        a= self.agent.act(obs,action_space)
        return a


def main():
    '''Inits and runs a Docker Agent'''
    agent = MyAgent()
    agent.run(port=12000)


if __name__ == "__main__":
    main()
