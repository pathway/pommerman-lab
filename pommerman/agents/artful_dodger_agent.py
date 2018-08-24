from .. import constants
from .. import characters
from . import random_agent
from . import base_agent
from . import simple_agent

from .agentlibs import *

import random

class ArtfulDodgerAgent(base_agent.BaseAgent):
	""""""
	step = 0
	agent_image = 'agent-dodger'

	def __init__(self, character=characters.Bomber):
		self._character = character

	def _act_probs(self, obs, action_space=None):

		# look ahead in time

		# see what moves are safe

		# return probs
		acts=[]

	def _act(self, obs, action_space = None):
		return random.randint(0,5)
		probs = self._act_probs(obs,action_space)
		actn = probs.sample()
		return actn



	def act(self, states, action_space = None):
		ot = ObsTransformer()
		featurized_states = ot.featurize_partial(states)
		return self._act(featurized_states )
