
import time
import threading
import zmq
import zmq_lib
import sys
import os

import pommerman.agents.stable_baselines_agent
from pommerman.scoreboard import scoreboard

def eval_worker_routine(worker_url, context=None):

    """Worker routine"""
    context = context or zmq.Context.instance()
    socket = context.socket(zmq.REP)
    socket.connect(worker_url)

    total_res = scoreboard.init()

    pid = os.getpid()
    c=0
    while True:
        score = zmq_lib.zmq_recv_json(socket, )
        if 'cmd' in score:
            print(score['cmd'])
        print(score)

        total_res = scoreboard.add(total_res, score)
        print(total_res)

        c+=1
        if c%100==0:
            print('.', end='')
        if c%1000==0:
            sys.stdout.flush()

        #print('SENT server pid',pid)


def eval_server( port=9999):
    """Server routine"""

    url_worker = "inproc://eval_workers"
    url_client = "tcp://*:"+str(port)

    print(url_client)

    # Prepare our context and sockets
    context = zmq.Context.instance()

    # Socket to talk to clients
    clients = context.socket(zmq.ROUTER)
    clients.bind(url_client)

    # Socket to talk to workers
    workers = context.socket(zmq.DEALER)
    workers.bind(url_worker)

    threadcount=1
    print(str(threadcount)+' threads')
    for i in range(threadcount):
        thread = threading.Thread(target=eval_worker_routine,  args=(url_worker,))
        thread.start()
    #time.sleep(4)

    try:
        zmq.proxy(clients, workers)
    except:
        # We never get here but clean up anyhow
        clients.close()
        workers.close()
        context.term()


# simpler than zmq

from multiprocessing.connection import Listener

total_res = scoreboard.init()


address = ('localhost', 9999)     # family is deduced to be 'AF_INET'
print("Waiting on 9999")
listener = Listener(address,)

while True:
    conn = listener.accept()
    print('connection accepted from', listener.last_accepted)
    while True:
        msg = conn.recv()
        print(msg)
        if msg == 'close':
            conn.close()
            break
        elif msg=='reset':
            total_res = scoreboard.init()
        elif msg == 'fetch':
            conn.send( total_res )
            conn.close()
            break
        else:
            total_res = scoreboard.add(total_res, msg)
        scoreboard.print(total_res)

        # do something with msg
listener.close()
