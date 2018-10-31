from subprocess import call
import random
from pprint import pprint as pp
import sys

import stats_help

# Completely deterministic
def build_cmd( env_label, agent_label='test-agent-01',
               agent_method="ppo", lr=0.0004, steps_k=100, agent_framework='sbl',
               opt_wood=True,
               mode='EVAL_REND', opponent_set='basic', rew='std', autokick=True, selfish=1.0):
    # never change
    cmds = ["python", "train_tf_adaptive.py"]

    #if special=='normal':
    #cmds += ["--num_bonus_powerups=0","--num_bonus_bombs=0","--num_bomb_drops=0.0","--start_ammo=1","--delta_ammo=1" ]
    #elif special=='bombout':
    cmds += ["--num_bonus_powerups=0","--num_bonus_bombs=0","--num_bomb_drops=0.5","--start_ammo=1","--delta_ammo=1" ]

    cmds += ["--agent_layout=corner_shuffle","--agent_breath=True","--agent_passage=True"]
    cmds += ["--preproc_obsitems=ALL","--preproc_center_viewsize=4","--preproc_center=0","--preproc_layersep=1"]

    if autokick:
        cmds += ["--autokick=1"]
    else:
        cmds += ["--autokick=0"]

    #
    cmds += ["--num_timesteps_k="+str(steps_k),]


    #cmds += ["--lr=0.4",]
    cmds += ["--lr="+str(lr)]

    # this is overridden by code atm
    cmds += ["--rewards=murder-std",]

    cmds += ["--agent_label="+agent_label,]

    # build opponent list
    if True: #opponent_set == 'basic':
        #opp = ["test::agents.SimpleAgent","test::agents.StimpyAgent","test::agents.StimpyAgent"]

        opp = ["test::agents.StimpyAgent","test::agents.StimpyAgent","test::agents.StimpyAgent"]

        #opp = ["test::agents.SimplePeaceAgent","test::agents.SimplePeaceAgent","test::agents.SimplePeaceAgent"]
        #opp = ["test::agents.SimpleAgent","test::agents.StimpyAgent","test::agents.StimpyAgent"]
        #opp = ["test::agents.SimpleAgent","player::arrows","test::agents.StimpyAgent"]
    else:
        opp = []
        opp += ["sbl::ppo+agent-pommeteam41+agent-sbl", ]
        opp += ["sbl::ppo+agent-pommeteam41+agent-sbl", ]
        opp += ["sbl::ppo+agent-pommeteam41+agent-sbl", ]

    #elif opponent_set == 'self1':

    opp_str=",".join(opp)

    agent_framework="sbl"
    cmds += ["--agents="+agent_framework+"::"+agent_method+"+"+agent_label+"+agent-sbl,"+opp_str]

    if mode=='EVAL':
        cmds += ["--mode=EVAL","--procs=0" ]
    if mode=='EVAL_REND':
        cmds += ["--mode=EVAL","--procs=0" ]
        cmds += ["--render" ]

    if mode=='TRAIN_LOC':
        cmds += ["--mode=TRAIN","--procs=0" ]
    if mode=='TRAIN_REM1':
        cmds += ["--mode=TRAIN","--procs=1" ]
    if mode=='TRAIN_REM2':
        cmds += ["--mode=TRAIN","--procs=2" ]
    if mode=='TRAIN_REM5':
        cmds += ["--mode=TRAIN","--procs=5" ]
    if mode=='TRAIN_REM10':
        cmds += ["--mode=TRAIN","--procs=10" ]
    if mode=='TRAIN_REM20':
        cmds += ["--mode=TRAIN","--procs=20" ]
    if mode=='TRAIN_REM' or mode=='TRAIN':
        cmds += ["--mode=TRAIN","--procs=60" ]

    if opt_wood:
        cmds += ["--num_rigid=36","--num_wood=36","--num_items=20",]
    else:
        cmds += ["--num_rigid=36", "--num_wood=0", "--num_items=0",]

    cmds += ["--env="+env_label]
    print(cmds)
    pp(cmds)

    return cmds



'''
#opp += ["sbl::ppo+agent-PommeTeamCompetition+agent-sbl",]
opp=[]
opp += ["test::agents.StimpyAgent",]
opp += ["sbl::ppo+agent-PommeTeamCompetition+agent-sbl",]
opp += ["test::agents.SimpleAgent",]





Traceback (most recent call last):
File "/home/robin/miniconda3/envs/tf36/lib/python3.6/multiprocessing/process.py", line 258, in _bootstrap
self.run()
File "/home/robin/miniconda3/envs/tf36/lib/python3.6/multiprocessing/process.py", line 93, in run
self._target(*self._args, **self._kwargs)
File "/usr/local/HAMMER/DYNAMIC/SRC/pathway/rl-EXTERNAL/stable-baselines/stable_baselines/common/vec_env/subproc_vec_env.py", line 26, in _worker
observation, reward, done, info = env.step(data)
File "/usr/local/HAMMER/DYNAMIC/SRC/pathway/pommerman-playground/pommerman/memtron.py", line 832, in step
agent_obs, terminal, agent_reward, info = self.inner_env.step(action)
File "/usr/local/HAMMER/DYNAMIC/SRC/pathway/rl-EXTERNAL/stable-baselines/stable_baselines/bench/monitor.py", line 86, in step
observation, reward, done, info = self.env.step(action)
File "/usr/local/HAMMER/DYNAMIC/SRC/pathway/pommerman-playground/pommerman/cli/cliutil.py", line 238, in step
agent_state, terminal, agent_reward, info = self.execute(action)
File "/usr/local/HAMMER/DYNAMIC/SRC/pathway/pommerman-playground/pommerman/cli/cliutil.py", line 270, in execute
all_actions = self.gym.act(txobs)
File "/usr/local/HAMMER/DYNAMIC/SRC/pathway/pommerman-playground/pommerman/envs/v0.py", line 186, in act
return self.model.act(agents, obs, self.action_space)
File "/usr/local/HAMMER/DYNAMIC/SRC/pathway/pommerman-playground/pommerman/forward_model.py", line 173, in act
ret.append(act_ex_communication(agent))
File "/usr/local/HAMMER/DYNAMIC/SRC/pathway/pommerman-playground/pommerman/forward_model.py", line 152, in act_ex_communication
return agent.act(obs[agent.agent_id], action_space=action_space)
File "/usr/local/HAMMER/DYNAMIC/SRC/pathway/pommerman-playground/pommerman/agents/stable_baselines_agent.py", line 523, in act
action, _states = self.sbl_agent.inner_agent.predict(obs)
AttributeError: 'NoneType' object has no attribute 'inner_agent'

'''

'''
Issues:
- how to break in between?
- how to manually inspect training performance in between?
- how can the script inspect training perf in between?
- how to loop correctly?
- how to pick up where we left off?


# Ideal Design

- specify run in terms of:
    - win performance on FFA, Team
    - wallclock time
    - "train until 20% against 3 simpleagents"
    - "train upto 5 hours, or until 20% against 3 simpleagents"
    - need to have perf measured regularly

- smoothly transition reward
    - over wallclock time
    - move from reward A to B, over 5 hours

#class kick_regime:
#class surviver_regime:

'''

class murder_regime:

    agent_framework='sbl'
    agent_method='lstm1'

    #
    # Runs full tournaments
    #
    def get_perf_ffa(self, opp='simple'):
        # build_cmd(mode='EVAL',...)
        return 0.1

    def get_perf_team(self, opp='simple'):
        # build_cmd(mode='EVAL',...)
        return 0.1


    def bootcamp_ffa(self, agent_label, mode, lr, steps_k, rand, min_perf, max_time_hrs=0.5, max_episode_len=800):
        start_time = 0
        cur_time = 0
        limit_time = 0

        do_loop=True
        while do_loop:
            do_loop = False

            perf = self.get_perf_ffa(opp='simple')
            # perf = get_perf_team(opp='simple')
            if perf > min_perf:
                print('Done with training level ...')
                break
            if cur_time - start_time > limit_time:
                print('Max training time reached...')
                break

            start_time = 0
            compute_time_ratio = 0.2

            # sometimes use collapsing walls
            # note that in team env, std rewards are team rewards
            boolrand_autokick=stats_help.weighted_choice([True, False],[0.3,0.7], rand)
            boolrand_wood=stats_help.weighted_choice([True, False],[0.2,0.8], rand)

            # needs progression
            selfish_ratio = 0.1

            # TODO: This part is critical
            ratio=0.1
            rew1=('murder-std',ratio)
            rew2=('std',(1.0-ratio))
            rew = 'murder-std'

            #choices = ['PommeFFACompetitionFastPO-v0', 'PommeFFAPO-v1','PommeTeamCompetition-v0']
            #weights = [0.50, 0.25, 0.25]
            #env_label = 'PommeTeamCompetition-v0'   #weighted_choice(choices,weights)
            env_label = 'PommeFFACompetitionFastPO-v0'   #weighted_choice(choices,weights)

            # do we need to both:
            # track performance under specific current reward signal
            # track performance on BASELINE env

            cmds = build_cmd(
                env_label=env_label,
                mode=mode,
                agent_label=agent_label,
                lr=lr,
                steps_k=steps_k,
                agent_framework=self.agent_framework,
                agent_method=self.agent_method,
                rew=rew,
                opt_wood=boolrand_wood,
                autokick=boolrand_autokick)
            call(cmds)
            # get results...
            # call eval...
            # read csv file...



    def train(self,agent_label,mode,rand,lr,steps_k):
        self.agent_label=agent_label

        # aggression
        self.bootcamp_ffa(agent_label, mode, lr, steps_k, rand,  min_perf=0.2, max_time_hrs=1.0, max_episode_len=200)

        # full-length
        #self.bootcamp_ffa(agent_label,mode, rand, min_perf=0.6,max_time_hrs=1.0, max_episode_len=800)


    '''
    def bootcamp_team(min_perf=0.2, max_time_hrs=0.5):
        start_time = 0
        cur_time = 0
        limit_time = 0

        while True:
            # perf = self.get_perf_ffa(opp='simple')
            perf = get_perf_team(opp='simple')
            if perf > min_perf:
                print('Done with training level ...')
                break
            if cur_time - start_time > limit_time:
                print('Max training time reached...')
                break

            start_time = 0
            compute_time_ratio = 0.2

            # sometimes use collapsing walls WEIGHTED
            env=random.choice( ['PommeTeamCompetition-v0','PommeFFACompetitionFastPO-v1',] )

            # note that in team env, std rewards are team rewards
            boolrand_autokick=False
            boolrand_wood=True
            if autokick:
                kick_reward = 0
            else:
                kick_reward = 1
            selfish_ratio = 0.1

            rew1=('murder-std',ratio)
            rew2=('std',(1.0-ratio))

            cmds = build_cmd(agent_label=agent_label,rew=rew,opt_wood=boolrand_wood,autokick=boolrand_autokick)
            call(cmds)
    '''


'''
Agent label should have full config.

framework,algo,rewards,training regime.

Then we can easily train up specific types of agents.
Then we upgrade the train framework as we go along.
'''


#agent_sublabel='pommeteam'
agent_sublabel=sys.argv[1] #'recurly'
mode=sys.argv[2] # TRAIN, EVAL, EVAL_REND
rand=bool(int(sys.argv[3])) # 0/1
lr=float(sys.argv[4]) #
steps_k=int(sys.argv[5]) #

print("lr",lr)
agent_label='agent-'+agent_sublabel

if agent_sublabel.startswith('pommeteam'):
    reg = murder_regime()
    reg.agent_method='ppo'

if agent_sublabel.startswith('ppo5'):
    reg = murder_regime()
    reg.agent_method='ppo5'

if agent_sublabel.startswith('ppo10'):
    reg = murder_regime()
    reg.agent_method='ppo10'

elif agent_sublabel.startswith('recurly'):
    reg = murder_regime()
    reg.agent_method='lstm1'

elif agent_sublabel.startswith('lstm10'):
    reg = murder_regime()
    reg.agent_method='lstm10'


else:
    print('agent_sublabel: pommeteam, recurly, ...')

reg.train(agent_label,mode,rand,lr,steps_k)



'''
#create_docker()
#test_docker()

for it in range(0,1000):
    rew='murder-std'
    cmds = build_cmd(agent_label=agent_label,opt_wood=True,opt_team=True,rew=rew)
    call(cmds)

    cmds = build_cmd(agent_label=agent_label,opt_wood=True,opt_team=True,rew=rew, selfish=0.9)
    call(cmds)

for it in range(0,1000):
    rew='std'
    cmds = build_cmd(agent_label=agent_label,opt_wood=True,opt_team=True,rew=rew)
    call(cmds)

    cmds = build_cmd(agent_label=agent_label,opt_wood=True,opt_team=True,rew=rew, selfish=0.1)
    call(cmds)

'''
