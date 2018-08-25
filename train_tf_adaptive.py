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
import sys
import random

import timeit
import time


import argparse
import docker
from tensorforce.execution import Runner
from tensorforce.contrib.openai_gym import OpenAIGym
import gym
import numpy as np

import pandas as pd

import collections
from statistics import mean



client = docker.from_env()

from pommerman.cli.cliutil import *


def main():
    args = get_args()

    env_label = args.env

    from pommerman import pomsettings
    pomsettings.pomset.args = args

    from pommerman import constants
    from pommerman import helpers, make
    from pommerman.agents import TensorForceAgent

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

    if args.shuffle_agents:
        random.shuffle(agents)

    # this does not work: constants.NUM_WOOD = 0
    # because this constant has already been copied into gym registry kwargs in above __init__ calls

    for a in agents:
        a._character.start_ammo = int(args.start_ammo)
        a._character.delta_ammo = int(args.delta_ammo)
        #print(a)

    # override env settings
    spec = gym.spec(env_label)
    spec._kwargs['board_size']=int(args.board_size)
    spec._kwargs['num_wood']=int(args.num_wood)
    spec._kwargs['num_rigid']=int(args.num_rigid)
    spec._kwargs['num_items']=int(args.num_items)

    env = make(env_label, agents, game_state_file)
    env._num_bonus_powerups = int(args.num_bonus_powerups)
    env._num_bonus_bombs = int(args.num_bonus_bombs)
    env._num_bomb_drops = float(args.num_bomb_drops)

    training_agent = None

    found_training_agent=False
    for agent in agents:
        if agent.learner:   # assume only 1 agent has learner=True
            training_agent = agent
            env.set_training_agent(agent.agent_id)
            found_training_agent=True
            break

    if not found_training_agent: print("ERROR: LEARNING AGENT NOT FOUND"); sys.exit(1)

    if args.record_pngs_dir:
        assert not os.path.isdir(args.record_pngs_dir)
        os.makedirs(args.record_pngs_dir)
    if args.record_json_dir:
        assert not os.path.isdir(args.record_json_dir)
        os.makedirs(args.record_json_dir)

    # args.lr = pow(10.0, random.randint(-6, -4))
    lr = float(args.lr)

    # some agents need to be initialized this way (generally, learning agents)
    print('Learning rate',lr)
    agent = training_agent.initialize(env,lr)

    atexit.register(functools.partial(clean_up_agents, agents))
    wrapped_env = TransformedEnv(env, visualize=args.render)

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

    agent_label = args.agent_label
    if agent_label:
        #ss+='_'+agent_label
        ss=agent_label

    # try to load
    agent.pom_load_model(ss)

    # continue stats where we left off
    #rdf, loop, n_eps = load_history_stats(ss)

    dir = ss+'/'
    csv_fn = dir + ss+'.csv'
    cwd = os.getcwd()
    print('CWD:',cwd)
    try:
        try:
            os.mkdir(ss)
            print("NEW agent dir", ss)
        except FileExistsError:
            print("Existing agent dir", ss)
        except Exception as e: print(e)

        rdf = pd.read_csv(csv_fn,index_col=False)
        loop = rdf['loop'].iloc[-1] +1
        n_eps = rdf['eps'].iloc[-1]
    except:
        rdf=pd.DataFrame(columns=['loop','eps','avg_reward','opp','comp_ratio','secs','avg_steps','lr'])
        n_eps=0
        loop=0

    loops=int(args.loops)
    nep_per_loop=int(args.nep_per_loop)

    for i in range(0,loops):

        # training run
        c1 = timeit.default_timer()
        runner.run(episodes=nep_per_loop, max_episode_timesteps=200,deterministic = False)
        c2 = timeit.default_timer()

        delta_seconds_train = c2-c1
        avg_reward_train = np.mean(runner.episode_rewards)
        avg_steps_train = sum(runner.episode_timesteps) / nep_per_loop

        runner.reset()

        # now: evaluation run
        c1 = timeit.default_timer()
        runner.run(episodes=nep_per_loop, max_episode_timesteps=200,deterministic = True)
        c2 = timeit.default_timer()

        delta_seconds = c2-c1

        n_eps += nep_per_loop

        avg_reward = np.mean(runner.episode_rewards)
        print("Rewards: ", avg_reward, runner.episode_rewards)
        #print("Timesteps: ", runner.episode_timesteps)
        #print("Times: ",runner.episode_times)

        avg_steps = sum(runner.episode_timesteps) / nep_per_loop

        rdf = rdf.append({'loop': loop,
                'eps': n_eps,
                'avg_reward':  avg_reward,  # evaluation run
                'avg_reward_train':  avg_reward_train,  # evaluation run
                'opp': env_opp,
                'comp_ratio': constants.AGENT_COMPOSITE_RATIO,
                'secs': delta_seconds,
                'secs_train': delta_seconds_train,
                'avg_steps':avg_steps,
                'lr':agent.lr }, ignore_index=True)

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

        # update stats log
        rdf.to_csv(csv_fn,index=False)


    #save_agent(agent,ss)
    agent.pom_save_model(ss)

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
