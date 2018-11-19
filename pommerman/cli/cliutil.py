import argparse
import os
from tensorforce.contrib.openai_gym import OpenAIGym
import json

from pommerman.agents.agentlibs import *
import pommerman.obs_transformer

def save_agent(agent,agentlabel):
	print("Saving agent ",agentlabel)
	agent.save_model(agentlabel+'/')


def load_agent(agent,agentlabel):
	#print(ss)

	# make folder, or load agent
	try:
		os.mkdir(agentlabel)
		print("NEW agent ",agentlabel)
	except FileExistsError:
		print("Loading agent ",agentlabel)
		try:
			agent.restore_model(agentlabel+'/')
		except:
			print("FAILED loading agent ",agentlabel)
	return agent

def get_args():
	parser = argparse.ArgumentParser(description="Playground Flags.")
	parser.add_argument("--game",
						default="pommerman",
						help="Game to choose.")
	parser.add_argument("--procs", default="50", help="Threads")
	parser.add_argument("--memtron", default="1", help="Memtron")
	parser.add_argument("--futron", default="0", help="Futron")
	parser.add_argument("--futron_is_remote", default="0", help="Futron remote")
	parser.add_argument("--centron", default="1", help="Centron")
	parser.add_argument("--reward1_str", default="1.0*std", help="Reward")

	parser.add_argument("--maxeplen", default="800", help="Max episode length")
	parser.add_argument("--autokick", default="0", help="All agents always have kick? y/n")
	parser.add_argument("--randblaststrength", default="0", help="Random starting blaststrength")
	parser.add_argument("--eval_games", default="100", help="Threads")
	parser.add_argument("--env",
						default="PommeFFACompetition-v0",
						help="Configuration to execute. See env_ids in "
							 "configs.py for options.")
	parser.add_argument("--mode",
						default="EVAL",
						help="EVAL or TRAIN")
	parser.add_argument("--agent_label",
						default="learner-agent-01",
						help="Human label for storing/loading this agent.")
	parser.add_argument("--lr", default=0.0001, help="Learning Rate")
	parser.add_argument("--deathtron_mode", default='R', help="Deathtron starts(R),writes(W)?")
	parser.add_argument("--deathtron_folder", default=0, help="Deathtron writes?")

	parser.add_argument("--agents",
						default="tensorforce::ppo,test::agents.SimpleAgent,"
								"test::agents.SimpleAgent,test::agents.SimpleAgent",
						help="Comma delineated list of agent types and docker "
							 "locations to run the agents.")
	parser.add_argument("--agent_layout",default='standard',help='Agent layout: standard, random, shuffle_corners')
	parser.add_argument("--agent_breath",default=True,help='Give agents breathing room at start?')
	parser.add_argument("--agent_passage",default=False,help='Give agents wooden passages?')
	parser.add_argument("--agent_env_vars",
						help="Comma delineated list of agent environment vars "
							 "to pass to Docker. This is only for the Docker Agent."
							 " An example is '0:foo=bar:baz=lar,3:foo=lam', which "
							 "would send two arguments to Docker Agent 0 and one to"
							 " Docker Agent 3.",
						default="")
	parser.add_argument("--record_pngs_dir",
						default=None,
						help="Directory to record the PNGs of the game. "
							 "Doesn't record if None.")
	parser.add_argument("--record_json_dir",
						default=None,
						help="Directory to record the JSON representations of "
							 "the game. Doesn't record if None.")
	parser.add_argument("--render",
						default=False,
						action='store_true',
						help="Whether to render or not. Defaults to False.")
	parser.add_argument("--game_state_file",
						default=None,
						help="File from which to load game state. Defaults to "
							 "None.")

	parser.add_argument("--num_timesteps_k", default=1, help="Total timesteps (thousands)")


	parser.add_argument("--preproc_obsitems", default='ALL', help="Observables")

	parser.add_argument("--preproc_center", default=1, help="Center input obs?")
	parser.add_argument("--preproc_center_viewsize", default='4', help="Center: Artificial range of view")

	parser.add_argument("--preproc_layersep", default=1, help="Separate input layers?")


	# env kwargs settings
	parser.add_argument("--num_rigid", default=36, help="Num rigid")
	parser.add_argument("--num_wood", default=36, help="Num wood")
	parser.add_argument("--num_items", default=20, help="Num items")
	parser.add_argument("--board_size", default=11, help="Boardsize, default=11")
	parser.add_argument("--num_bonus_powerups", default=0, help="Powerups just sitting around")
	parser.add_argument("--num_bonus_bombs", default=0, help="Bombs just sitting around")
	parser.add_argument("--num_bomb_drops", default=0, help="Extra bombs that get dropped every")

	parser.add_argument("--start_ammo", default=1, help="Default starting ammo per agent")
	parser.add_argument("--delta_ammo", default=1, help="Regen ammo per agent")
	parser.add_argument("--shuffle_agents", default=False, help="Shuffle agent order")

	parser.add_argument("--rllibconfig",
						help="")

	# from rllib
	parser.add_argument(
		"--redis-address", default=None, type=str,
		help="The Redis address of the cluster.")
	parser.add_argument(
		"--ray-num-cpus", default=None, type=int,
		help="--num-cpus to pass to Ray. This only has an affect in local mode.")
	parser.add_argument(
		"--ray-num-gpus", default=None, type=int,
		help="--num-gpus to pass to Ray. This only has an affect in local mode.")
	parser.add_argument(
		"--experiment-name", default="default", type=str,
		help="Name of the subdirectory under `local_dir` to put results in.")
	#parser.add_argument(
	#	"--env", default=None, type=str, help="The gym environment to use.")
	parser.add_argument(
		"--queue-trials", action='store_true',
		help=(
			"Whether to queue trials when the cluster does not currently have "
			"enough resources to launch one. This should be set to True when "
			"running on an autoscaling cluster to enable automatic scale-up."))
	parser.add_argument(
		"-f", "--config-file", default=None, type=str,
		help="If specified, use config options from this file. Note that this "
			 "overrides any trial-specific options set via flags above.")
	parser.add_argument("--scheduler", default="FIFO", type=str,)
	parser.add_argument("--scheduler_config", default="{}", type = json.loads,)


	args = parser.parse_args()

	return args





def clean_up_agents(agents):
	"""Stops all agents"""
	return [agent.shutdown() for agent in agents]


# Turns MULTIAGENT ENV into SINGLE AGENT ENV
# Assumes agent numbered self.gym.training_agent is the only one training :(

class WrappedEnv(OpenAIGym):
	def __init__(self, gym, visualize=False):
		self.gym = gym
		self.visualize = visualize

		self.action_space = self.gym.action_space               # TODO: return only single space
		# self.observation_space = self.gym.observation_space     # TODO: return only single space

		self.observation_space = pommerman.obs_transformer.ObsTransformer.obs_space_shape_detailed()

		self.reward_range = self.gym.reward_range               # TODO: return only single space
		self.metadata = self.gym.metadata               # TODO: return only single space
		self.spec = self.gym.spec                           # TODO: return only single space

	def execute(self, actions):
		if self.visualize:
			self.gym.render()

		obs = self.gym.get_observations()
		all_actions = self.gym.act(obs)
		all_actions.insert(self.gym.training_agent, actions)
		state, reward, terminal, info = self.gym.step(all_actions)
		agent_state = self.gym.featurize(state[self.gym.training_agent])

		# reward for specific agent is determined here.
		# INSERT team reward
		# 1) determine who is in our team
		# 2) get reward for all team members
		# 3) aggregate team reward
		# 4) balance individual + team reward
		agent_reward_indiv = reward[self.gym.training_agent]

		team02_avg_rewards = (reward[0] + reward[2]) / 2.0
		team13_avg_rewards = (reward[1] + reward[3]) / 2.0

		# TODO: this must be set somewhere else
		selfish_factor = 1.0	# 1.0=fully selfish, 0.0=fully team

		if self.gym.training_agent in [0,2]: my_team_avg_reward = team02_avg_rewards
		elif self.gym.training_agent in [1,3]: my_team_avg_reward = team13_avg_rewards
		else: die("bad")

		agent_reward = (selfish_factor*agent_reward_indiv) + ((1.0-selfish_factor)*my_team_avg_reward)

		return agent_state, terminal, agent_reward, info



	def reset(self):
		obs = self.gym.reset()
		agent_obs = self.gym.featurize(obs[self.gym.training_agent]) # CHANGED from 3
		return agent_obs



from .. import pomsettings

from .. import obs_transformer

class TransformedEnv(WrappedEnv):

	def __getattr__(self, attr):
		if attr=='gym_id': return self.gym.spec.id
		return getattr(self.gym, attr)

	def _transform_obs(self,obs):
		#print(type(obs))

		if type(obs)==list:
			#print(obs[0]['position'])
			#print(obs[0]['board'])
			pass
		else:
			#print(obs)
			pass

		#sys.exit()
		return obs

	def _transform_actions(self,actions):
		return actions

	def _transform_rewards(self,rewards):
		#r = [ rr * -1 for rr in rewards]
		r = rewards
		return r


	def step(self,action):  # single-agent step
		agent_state, terminal, agent_reward, info = self.execute(action)

		# save raw state
		pomsettings.pomset.agent_obs_raw = agent_state

		# this ObsTransformer is also an env filter...
		state = pommerman.obs_transformer.ObsTransformer.featurize_partial(agent_state)

		state = state['allboards']

		return state, agent_reward, terminal,  info

	def _step(self,all_actions): # inner step with ALL actions, obs, rewards
		txactions= self._transform_actions(all_actions)
		state, reward, terminal, info = self.gym.step(txactions)
		return state, reward, terminal, info

	# used by tensorforce. here, actions are training_agent actions.
	# actions from non-learners come from self.gym.act
	def execute(self, actions):
		if self.visualize:
			self.gym.render()

		obs = self.gym.get_observations()

		#print(' --- obs ------')
		#print(obs)

		# note this is global transformation, if we want per-agent transform that
		# would be needed on the agent itself
		txobs = self._transform_obs(obs)

		# get actions from non-learners
		all_actions = self.gym.act(txobs)
		# add learner action
		all_actions.insert(self.gym.training_agent, actions)

		# wrap gym env step
		state, reward, terminal, info = self._step(all_actions)

		# this assumes only 1 agent is learning at a time
		#agent_state = self.gym.featurize(state[self.gym.training_agent])
		agent_state = state[self.gym.training_agent]

		#state = ObsTransformer.featurize_partial(agent_state)
		#state = state['allboards']


		# transform entire reward vector
		txreward = self._transform_rewards(reward)

		if 0:
			print('agent: ',self.gym.training_agent)
			print('reward: ',reward,type(reward))
			print('txreward: ',txreward,type(txreward))
			print('agent_reward = txreward[self.gym.training_agent]: ',txreward[self.gym.training_agent])

		agent_reward = txreward[self.gym.training_agent]

		return agent_state, terminal, agent_reward, info



	def reset(self):
		obs = self.gym.reset()
		agent_obs = obs[self.gym.training_agent]
		obs = pommerman.obs_transformer.ObsTransformer.featurize_partial(agent_obs)
		obs = obs['allboards']

		#agent_obs = self.gym.featurize(obs[self.gym.training_agent])
		#txobs = self._transform_obs(agent_obs)

		# TODO: why was this index 3?
		return obs
