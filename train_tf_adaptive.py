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

from stable_baselines.bench import Monitor
from stable_baselines.common.vec_env import DummyVecEnv, SubprocVecEnv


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

    # Agent constructors are called in here
    agents = [
        helpers.make_agent_from_string(agent_string, agent_id+1000)
        for agent_id, agent_string in enumerate(args.agents.split(","))
    ]


    # --- BUILD ENV



    agent_label = args.agent_label
    if agent_label:
        #ss+='_'+agent_label
        ss=agent_label
    else:
        ss = 'agent-saved-test'
    agent_pickle_file=agent_label+'.pkl'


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
    env.model._reward_system = args.rewards



    global global_env
    global_env = env
    training_agent_factory = None
    found_training_agent=False
    for agent in agents:

        if agent.learner and not found_training_agent:   # assume only 1 agent has learner=True
            training_agent_factory = agent
            env.set_training_agent(agent.agent_id)
            training_agent=agent
            found_training_agent=True # only do this once

    if not found_training_agent: print("ERROR: LEARNING AGENT NOT FOUND"); sys.exit(1)



    env = TransformedEnv(env, visualize=args.render) # using TransformedEnv, multi-agent env
    log_dir = './monitor_log'
    env = Monitor(env, log_dir, allow_early_resets=True)
    if not args.render:
        NUM_PROCS = 60
        # this means cloudpickling the env and sending that to workers.
        # note agents are not properly constructed yet.
        env = SubprocVecEnv([lambda: env] * NUM_PROCS)  # The algorithms require a vectorized environment to run
    else:
        env = DummyVecEnv([lambda: env]) # single-proc if we are rendering


    # args.lr = pow(10.0, random.randint(-6, -4))
    # some agents need to be initialized this way (generally, learning agents)
    global global_lr
    global_lr = float(args.lr)
    lr = global_lr
    print('Learning rate',lr)


    # now initialize all agents
    for a in agents:
        a.initialize(env,lr)
        if a.learner:   # assume only 1 agent has learner=True
            a.sbl_agent.folder = agent_label
            a.sbl_agent.pom_load_model()



    if args.shuffle_agents:
        random.shuffle(agents)

    # this does not work: constants.NUM_WOOD = 0
    # because this constant has already been copied into gym registry kwargs in above __init__ calls

    for a in agents:
        a._character.start_ammo = int(args.start_ammo)
        a._character.delta_ammo = int(args.delta_ammo)
        #print(a)

    if args.record_pngs_dir:
        assert not os.path.isdir(args.record_pngs_dir)
        os.makedirs(args.record_pngs_dir)
    if args.record_json_dir:
        assert not os.path.isdir(args.record_json_dir)
        os.makedirs(args.record_json_dir)


    atexit.register(functools.partial(clean_up_agents, agents))

    agent_runner = training_agent_factory.get_runner(env)

    maxlen_perf_q = 3
    perf_q = collections.deque()



    # continue stats where we left off
    #rdf, loop, n_eps = load_history_stats(ss)

    dir = agent_label+'/'
    csv_fn = dir + 'train_hist.csv'
    cwd = os.getcwd()
    print('CWD:',cwd)
    try:
        try:
            os.mkdir(dir)
            print("NEW agent dir", dir)
        except FileExistsError:
            print("Existing agent dir", dir)
        except Exception as e: print(e)

        rdf = pd.read_csv(csv_fn,index_col=False)
        loop = rdf['loop'].iloc[-1] +1  # increment from last
        n_eps = rdf['eps'].iloc[-1]     # pickup where we left off
        n_steps = rdf['steps'].iloc[-1]     # pickup where we left off
    except:
        rdf=pd.DataFrame(columns=['loop','eps', 'steps', 'avg_reward_det','avg_steps_det','secs_det',
            'avg_reward_nondet','avg_steps_nondet','secs_nondet',
            'lr','epsilon'])
        n_eps=0
        n_steps=0
        loop=0

    loops=int(args.loops)
    nep_per_loop=int(args.nep_per_loop)

    for i in range(0,loops):

        # TODO: allow these to be turned on and off

        # deterministic (exploitation) run
        c1 = timeit.default_timer()
        agent_runner.run(episodes=nep_per_loop, max_episode_timesteps=200,deterministic = True)
        c2 = timeit.default_timer()
        delta_seconds_det= c2-c1
        avg_reward_det = np.mean(agent_runner.episode_rewards)
        avg_steps_det= sum(agent_runner.episode_timesteps) / nep_per_loop
        agent_runner.reset()

        # nondeterministic, exploration run
        c1 = timeit.default_timer()
        agent_runner.run(episodes=nep_per_loop, max_episode_timesteps=200,deterministic = False)
        c2 = timeit.default_timer()
        delta_seconds_nondet = c2-c1
        avg_reward_nondet = np.mean(agent_runner.episode_rewards)
        n_steps_added = sum(agent_runner.episode_timesteps)
        avg_steps_nondet = n_steps_added / nep_per_loop
        agent_runner.reset()

        n_eps += nep_per_loop
        n_steps += n_steps_added

        print("Rewards: ", avg_reward_nondet, agent_runner.episode_rewards)
        #print("Timesteps: ", agent_runner.episode_timesteps)
        #print("Times: ",agent_runner.episode_times)

        if not hasattr(training_agent, 'epsilon_current'):
            training_agent.epsilon_current=-1.0

        rdf = rdf.append({'loop': loop,
                'eps': n_eps,
                'steps': n_steps,

                          'avg_reward_det':  avg_reward_det,  # evaluation run
                'secs_det': delta_seconds_det,
                'avg_steps_det': avg_steps_det,

                'avg_reward_nondet':  avg_reward_nondet,  # evaluation run
                'secs_nondet': delta_seconds_nondet,
                'avg_steps_nondet': avg_steps_nondet,

                'lr': 0.0, #training_agent.lr,
                'epsilon': training_agent.epsilon_current }, ignore_index=True)

        '''
        perf_q.append(avg_reward_det)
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
        '''

        loop+=1
        print(rdf)

        # update stats log
        ##rdf.to_csv(csv_fn,index=False)
        ##TODO: repair this?

    #save_agent(agent,ss)
    training_agent.pom_save_model()

    try:
        agent_runner.close()
    except AttributeError as e:
        pass



if __name__ == "__main__":
    if 0:
        import cProfile
        cProfile.run('main()','cprofile_stats.out')
    else:
        main()
