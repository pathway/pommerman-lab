from .. import constants
from .. import characters
from . import random_agent
from . import base_agent
from . import simple_agent

import random

class CompositeAgent(base_agent.BaseAgent):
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