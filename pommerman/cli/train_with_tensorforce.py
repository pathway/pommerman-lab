"""Train an agent with TensorForce.

Call this with a config, a game, and a list of agents, one of which should be a
tensorforce agent. The script will start separate threads to operate the agents
and then report back the result.

An example with all three simple agents running ffa:
python train_with_tensorforce.py \
 --agents=tensorforce::ppo,test::agents.SimpleAgent,test::agents.SimpleAgent,test::agents.SimpleAgent \
 --config=PommeFFACompetition-v0
"""
import atexit
import functools
import os

import timeit
import time


from .. import constants

import argparse
import docker
from tensorforce.execution import Runner
from tensorforce.contrib.openai_gym import OpenAIGym
import gym
import numpy as np

from .. import helpers, make
from ..agents import TensorForceAgent

import pandas as pd

import collections
from statistics import mean



client = docker.from_env()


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
        #print(' --- obs ------')
        #print(obs)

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


def main():
    parser = argparse.ArgumentParser(description="Playground Flags.")
    parser.add_argument("--game",
                        default="pommerman",
                        help="Game to choose.")
    parser.add_argument("--config",
                        default="PommeFFACompetition-v0",
                        help="Configuration to execute. See env_ids in "
                        "configs.py for options.")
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

    config = args.config
    record_pngs_dir = args.record_pngs_dir
    record_json_dir = args.record_json_dir
    agent_env_vars = args.agent_env_vars
    game_state_file = args.game_state_file

    # TODO: After https://github.com/MultiAgentLearning/playground/pull/40
    #       this is still missing the docker_env_dict parsing for the agents.
    agents = [
        helpers.make_agent_from_string(agent_string, agent_id+1000)
        for agent_id, agent_string in enumerate(args.agents.split(","))
    ]

    env = make(config, agents, game_state_file)
    training_agent = None

    for agent in agents:
        if type(agent) == TensorForceAgent:
            training_agent = agent
            env.set_training_agent(agent.agent_id)
            break

    if args.record_pngs_dir:
        assert not os.path.isdir(args.record_pngs_dir)
        os.makedirs(args.record_pngs_dir)
    if args.record_json_dir:
        assert not os.path.isdir(args.record_json_dir)
        os.makedirs(args.record_json_dir)

    # Create a Proximal Policy Optimization agent
    agent = training_agent.initialize(env)

    atexit.register(functools.partial(clean_up_agents, agents))
    wrapped_env = WrappedEnv(env, visualize=args.render)

    runner = Runner(agent=agent, environment=wrapped_env)

    envlabel = 'ffa-po'
    rl_lib = 'tfc'      # tensorforce
    agent_algo = 'ppo'  # algo
    agent_net = '6464'    # architecture
    board_size = '9'    # read actual board size please
    env_opp = 'comp'   # opponent agents

    maxlen_perf_q = 3
    perf_q = collections.deque()

    constants.AGENT_COMPOSITE_RATIO = float(args.composite_agent_ratio)

    ss = 'E'+envlabel+'_L'+rl_lib+'_A'+agent_algo+'_N'+agent_net+'_B'+board_size+'_O'+env_opp
    print(ss)
    dir = ss+'/'
    csv_fn = dir + ss+'.csv'

    print(ss)

    # make folder, or load agent
    try:
        os.mkdir(ss)
        print("NEW agent...")
    except FileExistsError:
        print("Loading agent...")
        try:
            agent.restore_model(ss+'/')
        except:
            print("FAILED loading agent...")


    # continue stats where we left off
    try:
        rdf = pd.read_csv(csv_fn,index_col=False)
        loop = rdf['loop'].iloc[-1]
        n_eps = rdf['eps'].iloc[-1]
    except:
        rdf=pd.DataFrame(columns=['loop','eps','avg_reward','opp','comp_ratio','secs'])
        n_eps=0
        loop=0

    loops=int(args.loops)
    nep_per_loop=int(args.nep_per_loop)

    for i in range(0,loops):

        c1 = timeit.default_timer()
        runner.run(episodes=nep_per_loop, max_episode_timesteps=2000)
        c2 = timeit.default_timer()
        delta_seconds = c2-c1

        n_eps += nep_per_loop

        avg_reward = np.mean(runner.episode_rewards)
        print("Rewards: ", avg_reward, runner.episode_rewards)
        #print("Timesteps: ", runner.episode_timesteps)
        #print("Times: ",runner.episode_times)

        rdf = rdf.append({'loop': loop, 'eps': n_eps, 'avg_reward':  avg_reward, 'opp': env_opp, 'comp_ratio': constants.AGENT_COMPOSITE_RATIO, 'secs': delta_seconds }, ignore_index=True)

        perf_q.append(avg_reward)
        if len(perf_q)>maxlen_perf_q:
            perf_q.popleft()

        ratio_ratio = 0.95

        if len(perf_q)==maxlen_perf_q:
            recent_avg_reward = mean(perf_q)
            recent_min_avg_reward = min(perf_q)
            print('lastfew_avg_reward: ', recent_avg_reward, 'recent_min_avg_reward :', recent_min_avg_reward )
            if recent_avg_reward  >= 0.6 and recent_min_avg_reward>=0.4:
                inv_ratio = 1.0 - constants.AGENT_COMPOSITE_RATIO
                inv_ratio *= ratio_ratio
                constants.AGENT_COMPOSITE_RATIO = (1.0 - inv_ratio)
                print('COMPOSITE_AGENT: INC constants.AGENT_COMPOSITE_RATIO to ',constants.AGENT_COMPOSITE_RATIO)
                perf_q.clear()
            elif recent_avg_reward  < 0.4 or recent_min_avg_reward<0.2:
                constants.AGENT_COMPOSITE_RATIO *= ratio_ratio
                print('COMPOSITE_AGENT: DEC constants.AGENT_COMPOSITE_RATIO to ',
                      constants.AGENT_COMPOSITE_RATIO)
                perf_q.clear()

        loop+=1
        runner.reset()
        print(rdf)


    print("Saving agent...")
    agent.save_model(ss+'/')


    # makes it hard to append to
    #rdf = rdf.rename(columns={'avg_reward': 'ar_'+ss, })
    rdf.to_csv(csv_fn,index=False)


    try:
        runner.close()
    except AttributeError as e:
        pass



if __name__ == "__main__":
    if 0:
        import cProfile
        cProfile.run('main()','cprofile_stats.out')
    else:
        main()
