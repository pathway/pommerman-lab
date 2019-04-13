import sys
import multiport
import multipom
from pommerman import scoreboard

#shellcmd=sys.argv[1]

from multiprocessing.connection import Client
mpq_address = ('localhost', 9999)

def mpq_open():
    mpq_conn = Client(mpq_address, )
    return mpq_conn

def mpq_send_close(res):
    mpq_conn=mpq_open()
    mpq_conn.send(res)
    mpq_conn.send('close')
    mpq_conn.close()

def mpq_send_recv(res):
    mpq_conn=mpq_open()
    mpq_conn.send(res)
    msg = mpq_conn.recv()
    mpq_conn.close()
    return msg


import glob
import os
import subprocess
from pprint import pprint as pp

search_dir = ""
files =  glob.glob(search_dir+'agent-ppo20-*')
files.sort(key=os.path.getmtime)
files = [ f for f in files if '.csv' not in f]
#files = \
files.reverse()

import pandas as pd

rdf = pd.DataFrame(
    columns=['agent', 'games', 'simple_score','peace_score'])
csv_fn='SCOREBOARD/scores.csv'
rdf.to_csv(csv_fn, index=False)

for f in files:
    print(f)
    fa=f.replace('agent-','')


    # reset scoreboard
    mpq_send_close('reset')
    if 1:
        cmd='python multi_run.py "./trainer_exam.sh EVAL '+fa+' " '
        print(cmd)
        subprocess.call(cmd, shell=True)
    rec=mpq_send_recv('fetch')
    pp(rec)
    scoreboard.scoreboard.print(rec)
    import json
    with open('SCOREBOARD/'+f+'.simple.json', 'w') as fp:
        json.dump(rec, fp)
    simple_ratios, simple_games= scoreboard.scoreboard.metrics(rec)


    # reset scoreboard
    mpq_send_close('reset')
    # multiproc:
    if 1:
        cmd='python multi_run.py "./trainer_exam_team.sh EVAL '+fa+' " '
        print(cmd)
        subprocess.call(cmd, shell=True)
    rec=mpq_send_recv('fetch')
    pp(rec)
    scoreboard.scoreboard.print(rec)
    import json
    with open('SCOREBOARD/'+f+'.peace.json', 'w') as fp:
        json.dump(rec, fp)
    peace_ratios, peace_games= scoreboard.scoreboard.metrics(rec)


    dictt = {
        'agent': f,
        'simple_games': simple_games,
        'peace_games':  peace_games,
        'simple_score': simple_ratios[0],
        'peace_score':  peace_ratios[0],
    }

    #rdf = pd.read_csv(train_hist_csv_fn, index_col=False)
    rdf = rdf.append(dictt, ignore_index=True)
    rdf.to_csv(csv_fn, index=False)
    print(rdf)


    # write json to SCOREBOARD/

sys.exit(1)

print('[agent_serve_multi] shellcmd {} multipom.PROCS_EVAL {}'.format(shellcmd,multipom.PROCS_EVAL))

server_cmd_format_str = '/bin/bash ./{} EVAL'.format(shellcmd)

final_cmd_strings = []
for i in range(0,multipom.PROCS_EVAL):
    final_cmd_strings.append(server_cmd_format_str)

print(final_cmd_strings)

#import os
#os.exit()

# this breaks very cleanly :)
multiport.blocking_multiproc_launch(final_cmd_strings)
