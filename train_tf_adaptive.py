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

import subprocess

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
from stable_baselines.common.vec_env import DummyVecEnv, SubprocVecEnv, VecEnvWrapper, VecEnv, DummyVecEnv

import tensorflow as tf
import tensorflow.contrib.eager as tfe

client = docker.from_env()

from pommerman.cli.cliutil import *


import pommerman.timetron

import hashlib
def file_hash(fn):
    return hashlib.md5(open(fn,'rb').read()).hexdigest()




def main():
    #tf.enable_eager_execution()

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
    ss=agent_label+'.pkl'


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


    # args.lr = pow(10.0, random.randint(-6, -4))
    # some agents need to be initialized this way (generally, learning agents)
    global global_lr
    global_lr = float(args.lr)
    lr = global_lr
    print('Learning rate',lr)

    if args.render:
        NUM_PROCS = 1
    else:
        NUM_PROCS = int(args.procs)


    # now initialize all agents
    # we want the vectorized env
    #dummyenv = DummyVecEnv([lambda: env])
    #dummyenv.num_envs = NUM_PROCS  # force this value so that agent knows correct number of procs for later

    from baselines.common.vec_env.vec_frame_stack import VecFrameStack

    # does MemTron go here instead?
    env = TransformedEnv(env, visualize=args.render) # using TransformedEnv, multi-agent env

    #env = DummyVecEnv([lambda: env])  # single-proc if we are rendering
    #env = VecFrameStack(env,2)

    log_dir = ss
    env = Monitor(env, log_dir, allow_early_resets=True)

    '''
    example_obs = ObsTransformer.load_obs()
    example_obs = ObsTransformer.obs_preproc_strategy(example_obs, strat='board_3d')
    base_env = pommerman.timetron.MemtronEnv(env,example_obs)
    '''

    base_env = env

    if not args.render and int(args.procs):
        # SubprocVecEnv initialization includes cloudpickling the env and sending that to workers.
        # Note agents are not properly constructed yet.
        #env = DummyVecEnv([lambda: base_env ]) # single-proc if we are rendering
        env = SubprocVecEnv()  # The algorithms require a vectorized environment to run
        env.initialize([lambda: base_env ] * NUM_PROCS) # split out initialization just in case, doesnt help

    else:
        env = DummyVecEnv([lambda: base_env ]) # single-proc if we are rendering



    env.action_space = base_env.action_space
    env.observation_space = base_env.observation_space
    env.num_envs = max(1,NUM_PROCS)
    for a in agents:
        # tf.sess is started here once for each learning agent... as long as PPO2.__init___(_init_setup_model=True)
        # even without that does not help.
        a.initialize(env, lr)  # DUMMY ENV to be replaced...

        if a.learner:  # assume only 1 agent has learner=True
            if not a.folder:
                a.set_file(ss)

            # ANOTHER tf.sess is started here once for each learning agent... inside PPO2.load
            a.sbl_agent.pom_load_model(a.folder)    # Load should be in top level agent class, not inner class



    if not args.render:
        # SubprocVecEnv initialization includes cloudpickling the env and sending that to workers.
        pass

    '''
    for a in agents:
        if a.learner:
            a.sbl_agent.inner_agent.env = env
            a.sbl_agent.inner_agent.num_envs = NUM_PROCS
    '''

        # fixup


    '''
    # now replace the REAL env... *sigh*
    for a in agents:
        if a.learner:   # assume only 1 agent has learner=True
            a.sbl_agent.inner_agent.n_envs = env.num_envs
            a.sbl_agent.inner_agent.env = env
    '''



    if args.shuffle_agents:
        random.shuffle(agents)

    # this does not work: constants.NUM_WOOD = 0
    # because this constant has already been copied into gym registry kwargs in above __init__ calls

    for a in agents:
        a._character.start_ammo = int(args.start_ammo)
        a._character.delta_ammo = int(args.delta_ammo)
        #print(a)

    #agents[0].agent_image = 'agent-tf'


    if args.record_pngs_dir:
        assert not os.path.isdir(args.record_pngs_dir)
        os.makedirs(args.record_pngs_dir)
    if args.record_json_dir:
        assert not os.path.isdir(args.record_json_dir)
        os.makedirs(args.record_json_dir)


    atexit.register(functools.partial(clean_up_agents, agents))

    maxlen_perf_q = 3
    perf_q = collections.deque()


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

    #mode = "TRAIN"


    agent_runner = training_agent_factory.get_runner(env)

    for i in [1]: # range(0,loops):

        # TODO: allow these to be turned on and off

        # nondeterministic, exploration run


        c1 = timeit.default_timer()
        agent_runner.run(mode=args.mode, episodes=nep_per_loop, eval_games=int(args.eval_games), max_episode_timesteps=200,deterministic = False)
        c2 = timeit.default_timer()
        delta_seconds_nondet = c2-c1
        avg_reward_nondet = np.mean(agent_runner.episode_rewards)
        n_steps_added = sum(agent_runner.episode_timesteps)
        avg_steps_nondet = n_steps_added / nep_per_loop
        agent_runner.reset()


        n_eps += nep_per_loop
        #n_steps += n_steps_added


        '''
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
        #print(rdf)
        '''

        loop+=1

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
