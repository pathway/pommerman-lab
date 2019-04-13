from subprocess import call
import random
from pprint import pprint as pp
import sys

import stats_help
import json

import multipom

def get_port_str(base, c):
    strlist = [ str(base + i) for i in range(0,c)]
    return "|".join(strlist)

# Completely deterministic
def build_cmd( env_label, agent_label='test-agent-01',
               agent_method="ppo", lr=0.0004, steps_k=100, agent_framework='sbl',
               opt_wood=True, randblaststrength=False, opp_set='basic',
               mode='EVAL_REND', specials=[], opponent_set='basic', rew_stage=1, autokick=False, selfish=1.0):
    # never change
    cmds = ["python", "train_tf_adaptive.py"]

    # always
    cmds += ["--num_bonus_bombs=0","--delta_ammo=1","--num_rigid=36",  ]
    cmds += ["--preproc_obsitems=ALL","--preproc_center_viewsize=5","--preproc_center=0","--preproc_layersep=1"]

    #specials=[]
    #specials=['bombdodger',]
    if 'bombdodger' in specials:
        cmds += ["--num_bomb_drops=0.5",]
    else:
        cmds += ["--num_bomb_drops=0.0", ]

    if 'bonus-powerups' in specials:
        cmds += ["--num_bonus_powerups=20",]
    else:
        cmds += ["--num_bonus_powerups=0",]

    if 'mega-ammo' in specials:
        cmds += ["--start_ammo=10",]
    else:
        cmds += ["--start_ammo=1",]

    if opt_wood:
        cmds += ["--num_wood=36","--num_items=20",]
        cmds += ["--agent_passage=True"]
        cmds += ["--agent_layout=corner_shuffle",]
        cmds += ["--agent_breath=True", ]
    else:
        cmds += [ "--num_wood=0", "--num_items=0",]
        cmds += ["--agent_passage=False"]
        cmds += ["--agent_layout=random",]
        cmds += ["--agent_breath=False",]

    if autokick:
        cmds += ["--autokick=1"]
    else:
        cmds += ["--autokick=0"]


    if randblaststrength:
        cmds += ["--randblaststrength=1"]
    else:
        cmds += ["--randblaststrength=0"]



    #
    cmds += ["--num_timesteps_k="+str(steps_k),]


    #cmds += ["--lr=0.4",]
    cmds += ["--lr="+str(lr)]

    cmds += ["--agent_label="+agent_label,]

    if opp_set == 'basic':
        opp = []
        opp += ["test::agents.SimpleAgent",]
        opp += ["test::agents.StimpyAgent",]
        #opp += ["wrap::0"]
        opp += ["test::agents.StimpyAgent"]


    elif opp_set=='pacifist':
        opp = ["test::agents.SimplePeaceAgent","test::agents.SimplePeaceAgent","test::agents.SimplePeaceAgent"]

        #opp  = [ "test::agents.StimpyAgent","test::agents.StimpyAgent",]
        #opp += [ "test::agents.StimpyAgent"]
    elif opp_set=='wrap1':
        opp = []
        opp += [ "test::agents.StimpyAgent"]
        opp += [ "wrap::0"]
        #pp += [ "test::agents.SimpleAgent"]
        opp += [ "test::agents.StimpyAgent"]
    elif opp_set == 'wrap2':
        opp = []
        opp += ["test::agents.StimpyAgent"]
        opp += ["wrap::0"]
        opp += [ "wrap::0"]
        #opp += [ "wrap::0"]
    elif opp_set == 'wrap3':
        opp = []
        opp += ["wrap::0"]
        opp += ["wrap::0"]
        opp += ["wrap::0"]
    elif opp_set == 'rem1':
        opp = []
        opp += ["test::agents.StimpyAgent"]
        portstr=get_port_str(multipom.PORT_AGENT_START,multipom.PROCS_AGENT); opp += ["remote::{}++agent-kick".format(portstr)]
        opp += ["test::agents.SimpleAgent"]
    elif opp_set == 'rem2':
        opp = []
        opp += ["test::agents.StimpyAgent"]
        portstr=get_port_str(multipom.PORT_AGENT_START,multipom.PROCS_AGENT); opp += ["remote::{}++agent-kick".format(portstr)]
        portstr=get_port_str(multipom.PORT_AGENT_KICK,multipom.PROCS_AGENT); opp += ["remote::{}++agent-kick".format(portstr)]

    elif opp_set == 'rem3':
        opp = []

        portstr=get_port_str(multipom.PORT_AGENT_KICK,multipom.PROCS_AGENT)
        opp += ["remote::{}++agent-kick".format(portstr)]

        portstr=get_port_str(multipom.PORT_AGENT_KICK,multipom.PROCS_AGENT)
        opp += ["remote::{}++agent-sbl".format(portstr)]

        portstr=get_port_str(multipom.PORT_AGENT_KICK,multipom.PROCS_AGENT)
        opp += ["remote::{}++agent-kick".format(portstr)]

    elif opp_set == 'rem4':
        opp = []

        portstr = get_port_str(multipom.PORT_AGENT_START, multipom.PROCS_AGENT)
        opp += ["remote::{}++agent-kick".format(portstr)]

        portstr = get_port_str(multipom.PORT_AGENT_START, multipom.PROCS_AGENT)
        opp += ["remote::{}++agent-sbl".format(portstr)]

        portstr = get_port_str(multipom.PORT_AGENT_START, multipom.PROCS_AGENT)
        opp += ["remote::{}++agent-kick".format(portstr)]

        #opp += ["player::arrows"]
        '''
        portstr=get_port_str(multipom.PORT_AGENT_MAIN,multipom.PROCS_AGENT)
        opp += ["remote::{}++agent-main".format(portstr)]

        portstr=get_port_str(multipom.PORT_AGENT_START,multipom.PROCS_AGENT)
        opp += ["remote::{}++agent-start".format(portstr)]
        '''

    elif opp_set == 'rem5':
        opp = []

        #opp += ["player::arrows"]
        portstr = get_port_str(multipom.PORT_AGENT_START, multipom.PROCS_AGENT)

        # randomly order
        if random.randint(0,1):
            opp += ["test::agents.StimpyAgent"]

            opp1 = ["remote::{}++agent-sbl".format(portstr)]
            opp += opp1
        else:
            opp1 = ["remote::{}++agent-morpheus".format(portstr)]
            opp += opp1

            opp += ["test::agents.StimpyAgent"]

        portstr = get_port_str(multipom.PORT_AGENT_START, multipom.PROCS_AGENT)
        opp += ["remote::{}++agent-kick".format(portstr)]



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
    elif mode.startswith('TRAIN_REM'):
        before,after = mode.split(':')
        procs = int(after)
        cmds += ["--mode=TRAIN","--procs="+str(procs) ]

    cmds += ["--env="+env_label]

    if rew_stage == -99:    reward1_str = "0.1*woodburn+0.1*pueater+0.5*std+0.5*theydie-ffa+0.2*kickcool+10.0*bombman"

    #if rew_stage == -94:    reward1_str = "5.0*woodburn+1.0*pueater+5.0*std+3.0*theydie-team+500.0*bombman"
    if rew_stage == -94:    reward1_str = "1.0*bombman"  # purebomb

    if rew_stage==-88:      reward1_str = "0.1*woodburn+0.1*pueater+0.5*std+0.5*theydie-ffa+1.0*kickcool+0.0*bombman+1.0*murder"

    if rew_stage==-2:       reward1_str = "0.02*woodburn+0.03*pueater+0.10*survival-time"

    #if rew_stage==-1:       reward1_str = "1.0*getkick+1.0*woodburn+1.0*pueater+1.0*survival-time" # burn
    if rew_stage==-15:       reward1_str = "1.0*getkick+0.4*woodburn+0.4*pueater+2*std+7*theydie-team+1.0*kickcool+3.0*murder+0.5*bombman" # collapse

    if rew_stage==-14:       reward1_str = "1.0*getkick+0.4*woodburn+0.4*pueater+2*std+7*theydie-team+5.0*kickcool+3.0*murder+5.0*bombman" # burn team KICK

    if rew_stage==-131:      reward1_str = "1.0*getkick+0.1*woodburn+0.2*pueater+7*std+7*theydie-team+0.1*kickcool+7.0*murder+0.0*bombman+0.5*anti-jostler" # burn
    if rew_stage==-130:      reward1_str = "1.0*getkick+0.4*woodburn+0.4*pueater+6*std+3*theydie-team+1.0*kickcool+5.0*murder+0.0*bombman+0.5*anti-jostler" # burn

    if rew_stage==-13:       reward1_str = "1.0*getkick+0.4*woodburn+0.4*pueater+2*std+7*theydie-team+1.0*kickcool+3.0*murder+1.0*bombman" # burn
    if rew_stage==-12:       reward1_str = "1.0*getkick+0.4*woodburn+0.4*pueater+3*std+6*theydie-team+1.0*kickcool+3.0*murder+0.5*bombman" # burn
    if rew_stage==-11:       reward1_str = "1.0*getkick+0.6*woodburn+0.3*pueater+6*std+2*theydie-team+0.5*kickcool+1.0*murder" # burn

    if rew_stage==-1:       reward1_str = "1.0*getkick+1.0*woodburn+0.3*pueater+0.5*std+0.5*theydie-team" # burn

    elif rew_stage == 0:    reward1_str = "0.2*woodburn+0.3*pueater+0.1*std+0.1*theydie-ffa"
    elif rew_stage == 1:    reward1_str = "0.2*woodburn+0.3*pueater+0.2*std+0.2*theydie-ffa" #+0.1*validmove"
    elif rew_stage == 2:    reward1_str = "0.2*woodburn+0.3*pueater+0.3*std+0.3*theydie-ffa"
    elif rew_stage == 3:    reward1_str = "0.2*woodburn+0.3*pueater+0.5*std+0.5*theydie-ffa+0.1*kickcool"
    elif rew_stage == 4:    reward1_str = "0.1*woodburn+0.1*pueater+0.6*std+0.6*theydie-ffa+0.2*kickcool"
    elif rew_stage == 10:   reward1_str = "0.1*kickcool+0.3*woodburn+0.3*pueater+0.0*valid_anxious+0.0*survival-time+0.2*std+0.2*theydie-ffa+0.0*bombman"
    elif rew_stage == 20:   reward1_str = "0.2*kickcool+0.2*woodburn+0.0*valid_anxious+0.0*survival-time+0.33*std+0.33*theydie-ffa+0.0*bombman"
    #pomsettings.pomset.args.reward1_str = "0.3*kickcool+0.1*woodburn+0.5*valid_anxious+0.0*survival-time+0.33*std+0.33*theydie-ffa+0.0*bombman"
    #pomsettings.pomset.args.reward1_str = "0.3*kickcool+0.1*woodburn+0.5*valid+0.0*survival-time+0.5*std+0.2*theydie-ffa+0.0*bombman"
    #pomsettings.pomset.args.reward1_str = "0.0*kickcool+0.0*woodburn+0.0*valid+0.0*survival-time+0.5*std+0.0*theydie-ffa+0.0*bombman"

    elif rew_stage == 93: reward1_str = "0.5*woodburn+1.0*pueater+5.0*std+3.0*murder+1.0*theydie-team+4.0*kicker"  # team kick
    elif rew_stage == 94: reward1_str = "0.5*woodburn+1.0*pueater+5.0*std+2.0*theydie-team+3.0*kicker"  # team kick

    elif rew_stage == 95: reward1_str = "0.1*woodburn+0.5*pueater+5.0*std+5.0*theydie-team+5.0*kicker"  # team kick

    elif rew_stage == 96: reward1_str = "0.1*woodburn+0.5*pueater+1.0*std+1.0*theydie-team+5.0*kicker"    # team kick
    elif rew_stage==97:    reward1_str = "0.2*woodburn+0.1*pueater+0.5*std+0.5*theydie-ffa+0.5*kickcool"
    elif rew_stage==98:    reward1_str = "0.05*woodburn+0.05*pueater+0.5*std+0.5*theydie-ffa+0.1*kickcool"
    elif rew_stage==100:    reward1_str = "1.0*std"
    cmds += ["--reward1_str="+reward1_str]

    cmds += ["--futron=1"]


    print(cmds)
    pp(cmds)

    print(" ".join(cmds) )


    return cmds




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


    def bootcamp_ffa(self, agent_label, mode, lr, steps_k, rand, min_perf, regime='c1', max_time_hrs=0.5, max_episode_len=800):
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

            if regime == 'evl':
                wts_autokick=[0.0,1.0]
                wts_wood=[1.0,0.0]
                wts_blaststrength=[0.0,1.0]
                envstage = 0
                wts_specials=[0.0, 1.0]
                #wts_opp= [1.0,0.0,0.0,0.0]
                wts_opp= [0.0,0.0,0.0,1.0,  0.0, 0.0, 0.0, 0.0, 0.0,0.0]
                rew_stage=100 # pure std

            if regime == 'std':
                wts_autokick=[0.0,1.0]
                wts_wood=[1.0,0.0]
                wts_blaststrength=[0.0,1.0]
                envstage = 0
                wts_specials=[0.0, 1.0]
                wts_opp= [1.0,0.0,0.0,0.0,  0.0, 0.0, 0.0, 0.0, 0.0,0.0]
                rew_stage=100 # pure std

            if regime == 'std-peace':
                wts_autokick=[0.0,1.0]
                wts_wood=[1.0,0.0]
                wts_blaststrength=[0.0,1.0]
                envstage = 0
                wts_specials=[0.0, 1.0]
                wts_opp= [0.0,1.0,0.0,0.0,  0.0, 0.0, 0.0, 0.0, 0.0,0.0] #pacifist
                rew_stage=100 # pure std

            if regime == 'std-team-exam':
                wts_autokick=[0.0,1.0]
                wts_wood=[1.0,0.0]
                wts_blaststrength=[0.0,1.0]
                envstage = 101
                wts_specials=[0.0, 1.0]
                wts_opp= [0.0,0.0,0.0,0.0,  1.0, 0.0, 0.0, 0.0, 0.0,0.0] #pacifist
                rew_stage=100 # pure std



            if regime == 'std-autokick':
                wts_autokick=[1.0,0.0]
                wts_wood=[1.0,0.0]
                wts_blaststrength=[0.0,1.0]
                envstage = 0
                wts_specials=[0.0, 1.0]
                wts_opp= [1.0,0.0,0.0,0.0,  0.0, 0.0, 0.0, 0.0, 0.0,0.0]
                rew_stage=100 # pure std

            if regime == 'near-std':
                wts_autokick=[0.0,1.0]
                wts_wood=[0.5,0.5]
                wts_blaststrength=[0.0,1.0]
                envstage = 0
                wts_specials=[0.0, 1.0]
                wts_opp= [1.0,0.0,0.0,0.0,  0.0, 0.0, 0.0,0.0,  0.0,0.0]
                rew_stage=97 # pure std


            if regime == 'burn':
                wts_autokick = [0.0, 1.0]
                wts_wood = [1.0, 0.0]
                wts_blaststrength = [0.2, 0.8]
                envstage = 0
                wts_specials = [0.0, 1.0]
                wts_opp = [0.0, 0.0, 0.0, 0.0,  1.0, 0.0, 0.0, 0.0, 0.0,0.0]
                rew_stage = -1 # woodburn

            if regime == 'burn2':
                wts_autokick = [0.0, 1.0]
                wts_wood = [1.0, 0.0]
                wts_blaststrength = [0.0, 1.0]
                envstage = 0
                wts_specials = [0.0, 1.0]
                wts_opp = [0.0, 0.0, 0.0, 0.0,  0.0, 0.0, 0.0, 0.0, 1.0,0.0]
                rew_stage = -11 # woodburn

            if regime == 'burn2-team':
                wts_autokick = [0.0, 1.0]
                wts_wood = [1.0, 0.0]
                wts_blaststrength = [0.0, 1.0]
                envstage = 101
                wts_specials = [0.0, 1.0]
                #wts_opp = [0.0, 0.0, 0.0, 0.0,  0.0, 0.0, 0.0, 1.0, 0.0,0.0]
                #wts_opp = [0.0, 1.0, 0.0, 0.0,  0.0, 0.0, 0.0, 0.0, 0.0,0.0]
                #wts_opp = [1.0, 0.0, 0.0, 0.0,  0.0, 0.0, 0.0, 0.0, 0.0,0.0]
                wts_opp = [0.2, 0.3, 0.0, 0.0,  0.0, 0.0, 0.0, 0.25, 0.25,0.0]
                rew_stage = -131

            if regime == 'burn2-team-kick':
                wts_autokick = [0.0, 1.0]
                wts_wood = [1.0, 0.0]
                wts_blaststrength = [0.0, 1.0]
                envstage = 101
                wts_specials = [0.0, 1.0]
                #wts_opp = [0.0, 0.0, 0.0, 0.0,  1.0, 0.0, 0.0, 0.0, 0.0,0.0]
                wts_opp = [1.0, 0.0, 0.0, 0.0,  0.0, 0.0, 0.0, 0.0, 0.0,0.0]
                rew_stage = -14 # team kick

            if regime == 'burn2-team-collapse':
                wts_autokick = [0.0, 1.0]
                wts_wood = [1.0, 0.0]
                wts_blaststrength = [0.0, 1.0]
                envstage = 277
                wts_specials = [0.0, 1.0]
                wts_opp = [1.0, 0.0, 0.0, 0.0,  0.0, 0.0, 0.0, 0.0, 0.0,0.0] # for speed
                #wts_opp = [1.0, 0.0, 0.0, 0.0,  0.0, 0.0, 0.0, 0.0, 0.0,0.0]
                rew_stage = -15 # collapse



            elif regime == 'c0':
                wts_autokick = [0.0, 1.0]
                wts_wood = [0.9, 0.1]
                wts_blaststrength = [0.0, 1.0]
                envstage = 0
                wts_specials = [0.0, 1.0]
                wts_opp = [1.0, 0.0, 0.0, 0.0,  0.0, 0.0, 0.0, 0.0, 0.0,0.0]
                rew_stage = 0 # mostly woodburn

            elif regime == 'c1':
                wts_autokick=[0.0,1.0]
                wts_wood=[0.5,0.5]
                wts_blaststrength=[0.2,0.8]
                envstage = 0
                wts_specials=[0.15, 0.85]
                wts_opp= [1.0,0.0,0.0,0.0,  0.0, 0.0, 0.0, 0.0, 0.0,0.0]
                rew_stage=3 # woodburn + std

            elif regime == 'bom':
                wts_autokick=[0.0,1.0]
                wts_wood=[0.5,0.5]
                wts_blaststrength=[0.2,0.8]
                envstage = 0
                wts_specials=[0.15, 0.85]
                wts_opp= [1.0,0.0,0.0,0.0,  0.0, 0.0, 0.0, 0.0, 0.0,0.0]
                rew_stage=-99 # woodburn + std

            elif regime == 'murd':
                wts_autokick=[0.0,1.0]
                wts_wood=[0.5,0.5]
                wts_blaststrength=[0.0,1.0]
                envstage = 0
                wts_specials=[0.15, 0.85]
                wts_opp= [0.6,0.4,0.0,0.0,  0.0, 0.0, 0.0, 0.0, 0.0,0.0]
                rew_stage=-88 # woodburn + murder

            elif regime == 'team':
                wts_autokick=[0.0,1.0]
                wts_wood=[0.5,0.5]
                wts_blaststrength=[0.0,1.0]
                envstage = 100  # full team
                wts_specials=[0.15, 0.85]
                wts_opp= [0.0,0.0,1.0,0.0,  0.0, 0.0, 0.0, 0.0, 0.0,0.0]
                rew_stage=-88

            elif regime == 'team-kick':
                wts_autokick=[1.0,0.0]
                wts_wood=[0.5,0.5]
                wts_blaststrength=[0.0,1.0]
                envstage = 100  # full team
                wts_specials=[0.1, 0.9]
                #wts_opp= [0.1,0.1,0.0,0.0,  0.0, 0.1, 0.7]
                wts_opp= [0.0,0.0,0.0,0.0,  0.0, 0.0, 1.0, 0.0, 0.0,0.0] # just for checking FPS
                rew_stage=94

            elif regime == 'team-nokick':
                wts_autokick=[0.0,1.0]
                wts_wood=[0.5,0.5]
                wts_blaststrength=[0.0,1.0]
                envstage = 0 #100  # full team
                wts_specials=[0.1, 0.9]
                #wts_opp= [0.1,0.1,0.0,0.0,  0.0, 0.1, 0.7]
                wts_opp= [0.0,1.0,0.0,0.0,  0.0, 0.0,0.0, 0.0, 0.0,0.0] # just for checking FPS
                rew_stage=-94


            elif regime == 'futron-generator':
                wts_autokick=[1.0,0.0]
                wts_wood=[1.0,0.0]
                wts_blaststrength=[1.0,0.0]
                envstage = 0 #100  # full team
                wts_specials=[0.8, 0.2]
                #wts_opp= [0.1,0.1,0.0,0.0,  0.0, 0.1, 0.7]
                wts_opp= [0.0,0.0,0.0,0.0,  1.0, 0.0,0.0, 0.0, 0.0,0.0] # just for checking FPS
                rew_stage=-94



            elif regime == 'team-kick-megakick':  # for training to avoid death by simpleagent
                wts_autokick=[1.0,0.0]
                wts_wood=[1.0,0.0]
                wts_blaststrength=[0.0,1.0]
                envstage = 0  # pure ffa
                wts_specials=[0.0, 1.0]
                #wts_opp= [0.1,0.1,0.0,0.0,  0.0, 0.1, 0.7]
                wts_opp= [1.0,0.0,0.0,0.0,  0.0, 0.0, 0.0, 0.0, 0.0,0.0] # just for checking FPS
                rew_stage=93


            elif regime == 'team-kick-immortron':  # for training to avoid death by simpleagent
                wts_autokick=[1.0,0.0]
                wts_wood=[1.0,0.0]
                wts_blaststrength=[0.0,1.0]
                envstage = 0  # pure ffa
                wts_specials=[0.0, 1.0]
                #wts_opp= [0.1,0.1,0.0,0.0,  0.0, 0.1, 0.7]
                wts_opp= [1.0,0.0,0.0,0.0,  0.0, 0.0, 0.0, 0.0, 0.0,0.0] # just for checking FPS
                rew_stage=94


            elif regime == 'team-kick-immortron-self':  # for training to avoid death by simpleagent
                wts_autokick=[1.0,0.0]
                wts_wood=[1.0,0.0]
                wts_blaststrength=[0.0,1.0]
                envstage = 0  # pure ffa
                wts_specials=[0.0, 1.0]
                #wts_opp= [0.1,0.1,0.0,0.0,  0.0, 0.1, 0.7]
                wts_opp= [0.0,0.0,0.0,0.0,  0.0, 0.0, 1.0, 0.0, 0.0,0.0] # just for checking FPS
                rew_stage=94




            elif regime == 'solo-kick':
                wts_autokick=[1.0,0.0]
                wts_wood=[0.5,0.5]
                wts_blaststrength=[0.0,1.0]
                envstage = 0  # solo
                wts_specials=[0.1, 0.9]
                #wts_opp= [0.2,0.2,0.0,0.0,  0.2, 0.2, 0.2]
                wts_opp= [0.0,0.0,0.0,0.0,  0.0, 0.0, 1.0, 0.0, 0.0,0.0]
                rew_stage=96

            elif regime == 'solo-kick2':
                wts_autokick=[1.0,0.0]
                wts_wood=[0.5,0.5]
                wts_blaststrength=[0.5,0.5]
                envstage = 0  # solo
                wts_specials=[0.15, 0.85]
                wts_opp= [0.6,0.4,0.0,0.0,  0.0, 0.0, 0.0, 0.0, 0.0,0.0]
                rew_stage=96



            print('Regime: ',regime)

            start_time = 0
            compute_time_ratio = 0.2

            # sometimes use collapsing walls
            # note that in team env, std rewards are team rewards
            boolrand_autokick=stats_help.weighted_choice([True, False],wts_autokick, rand)
            boolrand_wood=stats_help.weighted_choice([True, False], wts_wood, rand)
            boolrand_blaststrength=stats_help.weighted_choice([True, False], wts_blaststrength, rand)

            # needs progression
            selfish_ratio = 0.1

            choices = ['PommeFFACompetitionFastPO-v0',  # regular ffa
                       'PommeFFAPO-v1',                 # ffa collapse
                       'PommeTeamCompetitionFast-v0',   # regular team
                       'PommeTeamCompetition-v1',       # team collapse
                       ]

            if envstage==0:
                weights = [1.0, 0.0, 0.0, 0.0]
            if envstage==1:
                weights = [0.9, 0.0, 0.1, 0.0]
            elif envstage==5:
                weights = [0.5, 0.0, 0.5, 0.0]
            elif envstage == 6:
                weights = [0.2, 0.0, 0.8, 0.0]
            elif envstage==7:
                weights = [0.1, 0.1, 0.7, 0.1]
            elif envstage==8:
                weights = [0.0, 0.0, 0.8, 0.2]
            elif envstage == 10:
                weights = [0.0, 0.0, 0.95, 0.05]
            elif envstage==100:
                weights = [0.7, 0.0, 0.3, 0.0]
            elif envstage==101:
                weights = [0.0, 0.0, 1.0, 0.0]
            elif envstage==277:
                weights = [0.0, 0.0, 0.0, 1.0]
            env_label = stats_help.weighted_choice(choices,weights)
            if True:
                print('ENV:',env_label)
                print('weights:',weights)

            choices = [ ['bombdodger',], [] ]
            specials = stats_help.weighted_choice(choices,wts_specials)

            opp_set=stats_help.weighted_choice( ['basic','pacifist','wrap1','wrap2','rem1','rem2','rem3','rem4',  'rem5','rem6'],weights=wts_opp)
            if opp_set.startswith('wrap'):
                lr=0.01
                if mode.startswith('TRAIN_REM'): mode='TRAIN_LOC'
                steps_k=5

            #env_label = 'PommeTeamCompetition-v0'   #
            #env_label = 'PommeFFACompetitionFastPO-v0'   #weighted_choice(choices,weights)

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
                rew_stage=rew_stage,
                opp_set=opp_set,
                specials=specials,
                opt_wood=boolrand_wood,
                autokick=boolrand_autokick,
                randblaststrength=boolrand_blaststrength)
            call(cmds)

            perf_results = None
            try:
                fn = agent_label+'/perf_last.json'
                with open(fn) as data_file:
                    perf_results = json.load(data_file)
                    print('READ: data_loaded')
            except Exception as e:
                print(str(e))
                print('Failed loading perf file')


            return perf_results

            # get results...
            # call eval...
            # read csv file...

    def __init__(self) -> None:
        super().__init__()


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
regime=sys.argv[6]

print("lr",lr)
agent_label='agent-'+agent_sublabel

if agent_sublabel.startswith('pommeteam'):
    reg = murder_regime()
    reg.agent_method='ppo5'

elif agent_sublabel.startswith('ppo05'):
    reg = murder_regime()
    reg.agent_method='ppo5'

elif agent_sublabel.startswith('ppo10'):
    reg = murder_regime()
    reg.agent_method='ppo10'

elif agent_sublabel.startswith('ppo20'):
    reg = murder_regime()
    reg.agent_method='ppo20'

elif agent_sublabel.startswith('ppo30'):
    reg = murder_regime()
    reg.agent_method='ppo30'

elif agent_sublabel.startswith('ppo40'):
    reg = murder_regime()
    reg.agent_method='ppo40'

elif agent_sublabel.startswith('recurly'):
    reg = murder_regime()
    reg.agent_method='lstm1'

elif agent_sublabel.startswith('lstm10'):
    reg = murder_regime()
    reg.agent_method='lstm10'

elif agent_sublabel.startswith('lstm30'):
    reg = murder_regime()
    reg.agent_method='lstm30'


else:
    print('agent_sublabel invalid: pommeteam, recurly, ...')

reg.agent_label=agent_label

# try various proc counts to determine which gives best fps
if mode=='FPS':
    procs_perf_map={}
    #proc_list=[10,20,35,50,60,70,80,90,100,110,120,130,140,150,160,170,180,190,200,250]
    proc_list=[20,25,30,35,40,45,50,60,70]
    #proc_list=[35,50,60,70,80,90,100,110,120,130,140,150,160,170,180,190,200,250]
    #proc_list=[10,35,80,150]
    for procs in proc_list:
        steps_k=int(procs/3.0)  # more steps for more procs
        mode='TRAIN_REM:'+str(procs)
        perf_results = reg.bootcamp_ffa(agent_label, mode, lr, steps_k, rand, regime=regime, min_perf=0.2, max_time_hrs=1.0, max_episode_len=200)
        procs_perf_map[procs]=perf_results['fps']
        print('~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~')
        print(' fps summary: ')
        print(procs_perf_map)
        print('~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~')

    max_index = max(procs_perf_map, key=procs_perf_map.get)
    print( 'procs_max_fps', max_index, procs_perf_map[max_index] )
    procs = max_index

# We found the best.  Now train with this
#if mode == 'FPS':
#    procs = max_index
#    mode = "TRAIN_REM:"+str(procs)
#    print('-----------------------')
else:
    perf_results = reg.bootcamp_ffa(agent_label, mode, lr, steps_k, rand, regime=regime, min_perf=0.2, max_time_hrs=1.0,
                                max_episode_len=200)
    print(perf_results)

    #reg.train(agent_label,mode,rand,lr,steps_k)

'''
#create_docker()
#test_docker()

'''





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

'''

def train(self,agent_label,mode,rand,lr,steps_k):
    self.agent_label=agent_label

    # aggression
    self.bootcamp_ffa(agent_label, mode, lr, steps_k, rand,  min_perf=0.2, max_time_hrs=1.0, max_episode_len=200)

    # full-length
    #self.bootcamp_ffa(agent_label,mode, rand, min_perf=0.6,max_time_hrs=1.0, max_episode_len=800)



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


