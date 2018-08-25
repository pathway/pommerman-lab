from .. import constants
from .. import characters
from . import random_agent
from . import base_agent
from . import simple_agent

import random

class ZombieAgent(base_agent.BaseAgent):
	""""""
	agents = {}
	step = 0
	agent_image = 'agent-zombie'

	def __init__(self, character=characters.Bomber):
		self._character = character

	def act(self, obs, action_space):
		self.step += 1
		return constants.Action.Stop.value
