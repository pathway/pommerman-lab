import argparse
import os
from tensorforce.contrib.openai_gym import OpenAIGym


def save_agent(agent,ss):
    print("Saving agent ",ss)
    agent.save_model(ss+'/')


def load_agent(agent,ss):
    #print(ss)

    # make folder, or load agent
    try:
        os.mkdir(ss)
        print("NEW agent ",ss)
    except FileExistsError:
        print("Loading agent ",ss)
        try:
            agent.restore_model(ss+'/')
        except:
            print("FAILED loading agent ",ss)
    return agent

def get_args():
	parser = argparse.ArgumentParser(description="Playground Flags.")
	parser.add_argument("--game",
	                    default="pommerman",
	                    help="Game to choose.")
	parser.add_argument("--config",
	                    default="PommeFFACompetition-v0",
	                    help="Configuration to execute. See env_ids in "
	                         "configs.py for options.")
	parser.add_argument("--agent_label",
	                    default="learner-agent-01",
	                    help="Human label for storing/loading this agent.")
	parser.add_argument("--agents",
	                    default="tensorforce::ppo,test::agents.SimpleAgent,"
	                            "test::agents.SimpleAgent,test::agents.SimpleAgent",
	                    help="Comma delineated list of agent types and docker "
	                         "locations to run the agents.")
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
	parser.add_argument("--nep_per_loop", default=10, help="Num episodes per loop, default 10.")
	parser.add_argument("--loops", default=10, help="Num loops, default 10.")
	parser.add_argument("--composite_agent_ratio", default=0.0, help="Composite agent difficulty, 0.0 easy 1.0 hard.")
	args = parser.parse_args()
	return args





def clean_up_agents(agents):
    """Stops all agents"""
    return [agent.shutdown() for agent in agents]


class WrappedEnv(OpenAIGym):
    def __init__(self, gym, visualize=False):
        self.gym = gym
        self.visualize = visualize

    def execute(self, actions):
        if self.visualize:
            self.gym.render()

        obs = self.gym.get_observations()
        all_actions = self.gym.act(obs)
        all_actions.insert(self.gym.training_agent, actions)
        state, reward, terminal, _ = self.gym.step(all_actions)
        agent_state = self.gym.featurize(state[self.gym.training_agent])
        agent_reward = reward[self.gym.training_agent]
        return agent_state, terminal, agent_reward

    def reset(self):
        obs = self.gym.reset()
        agent_obs = self.gym.featurize(obs[3])
        return agent_obs



class TransformedEnv(WrappedEnv):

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

    def _step(self,all_actions):
        txactions= self._transform_actions(all_actions)
        state, reward, terminal, _ = self.gym.step(txactions)
        return state, reward, terminal, _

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
        state, reward, terminal, _ = self._step(all_actions)

        # this assumes only 1 agent is learning at a time
        #agent_state = self.gym.featurize(state[self.gym.training_agent])
        agent_state = state[self.gym.training_agent]

        # transform entire reward vector
        txreward = self._transform_rewards(reward)

        if 0:
            print('agent: ',self.gym.training_agent)
            print('reward: ',reward,type(reward))
            print('txreward: ',txreward,type(txreward))
            print('agent_reward = txreward[self.gym.training_agent]: ',txreward[self.gym.training_agent])

        agent_reward = txreward[self.gym.training_agent]

        return agent_state, terminal, agent_reward



    def reset(self):
        obs = self.gym.reset()
        #agent_obs = self.gym.featurize(obs[self.gym.training_agent])
        #txobs = self._transform_obs(agent_obs)

		# TODO: why was this index 3?
        return obs[self.gym.training_agent]
