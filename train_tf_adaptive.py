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

from pommerman import agents

#import tensorflow as tf
#import tensorflow.contrib.eager as tfe

#client = docker.from_env()

from pommerman.cli.cliutil import *


import pommerman.obs_transformer

import pommerman.memtron

import hashlib
def file_hash(fn):
    return hashlib.md5(open(fn,'rb').read()).hexdigest()

from kaleidoscope_env import KaleidoscopeVecEnv

import tensorflow as tf
tf.Session(config=tf.ConfigProto(log_device_placement=True))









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

    pomsettings.pomset.args.reward1 = pommerman.forward_model.parse_reward_string(pomsettings.pomset.args.reward1_str)
    print("Reward system: ",pomsettings.pomset.args.reward1)

    # TODO: After https://github.com/MultiAgentLearning/playground/pull/40
    #       this is still missing the docker_env_dict parsing for the agents.

    # Agent constructors are called in here
    agent_list = []
    for agent_id, agent_string in enumerate(args.agents.split(",")):
        agent_obj = helpers.make_agent_from_string(agent_string, agent_id+1000)
        print(type(agent_obj))
        if hasattr(agent_obj,'wrap_index'):
            wrapper_agent = agents.WrapperAgent()
            wrap_index = agent_obj.wrap_index
            wrapper_agent.inner_agent = agent_list[ wrap_index ]
            wrapper_agent.config_string = wrapper_agent.inner_agent.config_string
            agent_obj = wrapper_agent
        agent_list.append( agent_obj )

    # --- BUILD ENV
    agent_label = args.agent_label
    if agent_label:
        #ss+='_'+agent_label
        ss=agent_label
    else:
        ss = 'agent-saved-test'
    agent_folder = agent_label
    agent_pickle = agent_label+'/agent.pkl'
    #ss=agent_label+'.pkl'


    # override env settings
    spec = gym.spec(env_label)
    spec._kwargs['board_size']=int(args.board_size)
    spec._kwargs['num_wood']=int(args.num_wood)
    spec._kwargs['num_rigid']=int(args.num_rigid)
    spec._kwargs['num_items']=int(args.num_items)

    env = make(env_label, agent_list, game_state_file)
    env._num_bonus_powerups = int(args.num_bonus_powerups)
    env._num_bonus_bombs = int(args.num_bonus_bombs)
    env._num_bomb_drops = float(args.num_bomb_drops)



    global global_env
    global_env = env
    training_agent_factory = None
    found_training_agent=False
    for agent in agent_list:

        if agent.learner:   # assume only 1 agent has learner=True

            if not found_training_agent:
                training_agent_factory = agent
                env.set_training_agent(agent.agent_id)
                pomsettings.pomset.training_agent_index = agent.agent_id
                print('Write: Training agent is: ',pomsettings.pomset.training_agent_index)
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

    print(env.action_space)
    print(env.observation_space)

    #env = DummyVecEnv([lambda: env])  # single-proc if we are rendering

    log_dir = agent_folder
    env = Monitor(env, log_dir, allow_early_resets=True)
    base_env = env

    pomsettings.pomset.args.memtron = int(pomsettings.pomset.args.memtron)
    pomsettings.pomset.args.futron = int(pomsettings.pomset.args.futron)
    pomsettings.pomset.args.centron = int(pomsettings.pomset.args.centron )


    if pomsettings.pomset.args.memtron:
        example_obs = pommerman.obs_transformer.ObsTransformer.load_obs()
        example_obs = pommerman.obs_transformer.ObsTransformer.obs_preproc_strategy(example_obs, strat='board_3d')
        obs_shape = example_obs.shape
        memtron_env = pommerman.memtron.MemtronEnv(env, obs_shape,enable_futron=pomsettings.pomset.args.futron)

        base_env = memtron_env

    if pomsettings.pomset.args.centron:
        print('CENTRON: ON')
        ce_env = pommerman.memtron.CentronEnv(base_env)
        base_env=ce_env
    else:
        print('CENTRON: OFF')


    if not args.render and int(args.procs):
        # SubprocVecEnv initialization includes cloudpickling the env and sending that to workers.
        # Note agents are not properly constructed yet.
        #env = DummyVecEnv([lambda: base_env ]) # single-proc if we are rendering
        env = SubprocVecEnv([lambda: base_env ] * NUM_PROCS)  # The algorithms require a vectorized environment to run
        #env.initialize() # split out initialization just in case, doesnt help
    else:
        env = DummyVecEnv([lambda: base_env ]) # single-proc if we are rendering

    env.action_space = base_env.action_space
    env.observation_space = base_env.observation_space
    env.num_envs = max(1,NUM_PROCS)

    KALEID_ENV=False
    if KALEID_ENV:
        env = KaleidoscopeVecEnv(env)

    for a in agent_list:
        # tf.sess is started here once for each learning agent... as long as PPO2.__init___(_init_setup_model=True)
        # even without that does not help.
        a.initialize(env, lr)  # DUMMY ENV to be replaced...

        if a.learner:  # assume only 1 agent has learner=True
            if not a.folder:
                a.set_folder(agent_folder)

            dir = agent_folder + '/'
            cwd = os.getcwd()
            print('CWD:', cwd)
            try:
                os.mkdir(dir)
                print("NEW agent dir", dir)
            except FileExistsError:
                print("Existing agent dir", dir)
            except Exception as e:
                print(e)

            # ANOTHER tf.sess is started here once for each learning agent... inside PPO2.load
            a.sbl_agent.pom_load_model(a.folder)    # Load should be in top level agent class, not inner class
            a.sbl_agent.inner_agent.set_learning_rate(lr)
            a.set_env( env )


    if args.shuffle_agents:
        random.shuffle(agent_list)

    # this does not work: constants.NUM_WOOD = 0
    # because this constant has already been copied into gym registry kwargs in above __init__ calls

    for a in agent_list:
        a._character.start_ammo = int(args.start_ammo)
        a._character.delta_ammo = int(args.delta_ammo)

    if args.record_pngs_dir:
        assert not os.path.isdir(args.record_pngs_dir)
        os.makedirs(args.record_pngs_dir)
    if args.record_json_dir:
        assert not os.path.isdir(args.record_json_dir)
        os.makedirs(args.record_json_dir)


    atexit.register(functools.partial(clean_up_agents, agent_list))

    maxlen_perf_q = 3
    perf_q = collections.deque()



    train_hist_csv_fn = dir + 'train_hist.csv'
    n_steps=0


    try:
        rdf = pd.read_csv(train_hist_csv_fn, index_col=False)
        n_steps = rdf['steps'].iloc[-1]  # pickup where we left off
    except:
        rdf = pd.DataFrame(
            columns=['steps', 'steps_delta', 'mins', 'eps_r_mean', 'eps_r_std', 'eps_len_mean', 'eps_len_std', 'lr',
                     'rew'])
        rdf.to_csv(train_hist_csv_fn, index=False)

    # continue stats where we left off
    #rdf, loop, n_eps = load_history_stats(ss)



    num_timesteps_k=int(args.num_timesteps_k)

    agent_runner = training_agent_factory.get_runner(env)

    if True:

        # TODO: allow these to be turned on and off

        # nondeterministic, exploration run

        c1 = timeit.default_timer()
        eval_games=100
        res = agent_runner.run(mode=args.mode, num_timesteps=num_timesteps_k*1000,deterministic = True, eval_games=eval_games)
        c2 = timeit.default_timer()
        delta_mins = (c2-c1)/60.0

        n_steps_added = num_timesteps_k*1000

        n_steps += n_steps_added


        if args.mode=='TRAIN':
            dictt={
                'steps': n_steps,
                'steps_delta': n_steps_added,
                'eps_r_mean':agent_runner.perf_dict['ep_r_mean'],
                'eps_r_std':agent_runner.perf_dict['ep_r_std'],
                'eps_len_mean':agent_runner.perf_dict['ep_len_mean'],
                'eps_len_std':agent_runner.perf_dict['ep_len_std'],
                'mins': delta_mins,'e'
                'lr': training_agent.sbl_agent.lr,
                'rew': pomsettings.pomset.args.reward1_str, }
        else:
            dictt={
                'eval_games': eval_games,
                'eval_score_std': res,
                'mins': delta_mins,
            #'epsilon': training_agent.epsilon_current
                          }

        try:
            rdf = pd.read_csv(train_hist_csv_fn, index_col=False)
            rdf = rdf.append(dictt, ignore_index=True)
            rdf.to_csv(train_hist_csv_fn,index=False)
        except Exception as e:
            print('Failed reading/writing train_hist_csv')
            print(e,str(e))
            pass


        #print(rdf)

        agent_runner.reset()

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
