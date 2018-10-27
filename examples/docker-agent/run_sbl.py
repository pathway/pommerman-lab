"""Implementation of a simple deterministic agent using Docker."""

from pommerman import agents
from pommerman.runner import DockerAgentRunner

import pommerman
import pommerman.agents
import pommerman.agents.stable_baselines_agent

class MyAgent(DockerAgentRunner):
    '''An example Docker agent class'''

    def __init__(self):
        self._agent = pommerman.agents.stable_baselines_agent.StableBaselinesAgentFactory()

    def act(self, observation, action_space):
        return self._agent.act(observation, action_space)


def main():
    '''Inits and runs a Docker Agent'''
    agent = MyAgent()
    agent.run()


if __name__ == "__main__":
    main()
