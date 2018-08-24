from .. import constants
from .. import characters
from . import random_agent
from . import base_agent
from . import simple_agent

import random

class MouseAgent(base_agent.BaseAgent):
	""""""
	agents = {}
	step = 0
	agent_image = 'agent-mouse'

	def __init__(self, character=characters.Bomber):
		self._character = character

	def act(self, obs, action_space):
		acts=[]

		iters = 5

		for i in range(0,iters):
			acts.append( constants.Action.Down.value)
			acts.append( constants.Action.Left.value)

		for i in range(0,iters):
			acts.append( constants.Action.Up.value)
			acts.append( constants.Action.Left.value)

		for i in range(0, iters):
			acts.append( constants.Action.Up.value )
			acts.append( constants.Action.Right.value )

		for i in range(0, iters):
			acts.append( constants.Action.Down.value )
			acts.append( constants.Action.Right.value )

		r = acts[ self.step % len(acts) ]
		self.step += 1
		return r
