import threading
import os
import sys
import stats_help
import numpy as np
import zmq

zmq_start_port=5550
zmq_port_count=5
zmq_server_ports = range(zmq_start_port,zmq_start_port+zmq_port_count)




def tprint(msg):
    """like print, but won't get newlines confused with multiple threads"""
    sys.stdout.write(msg + '\n')
    sys.stdout.flush()




# --- zmq ---

# see https://pyzmq.readthedocs.io/en/latest/serialization.html


def zmq_recv(socket, flags=0, copy=True, track=False):
    msg = socket.recv(flags=flags, copy=copy, track=track)
    return msg

def zmq_send(socket, A, flags=0, copy=True, track=False):
    return socket.send(A, flags, copy=copy, track=track)


def zmq_recv_json(socket, flags=0, copy=True, track=False):
    md = socket.recv_json(flags=flags)
    return md

def zmq_send_json(socket, jsonable, flags=0):
    return socket.send_json(jsonable, flags)



def zmq_send_array(socket, A, flags=0, copy=True, track=False):
    """send a numpy array with metadata"""
    md = dict(
        dtype = str(A.dtype),
        shape = A.shape,
    )
    socket.send_json(md, flags|zmq.SNDMORE)
    A = A.copy(order='C')
    return socket.send(A, flags, copy=copy, track=track)


def zmq_recv_array(socket, flags=0, copy=True, track=False):
    """recv a numpy array"""

    md = socket.recv_json(flags=flags)
    msg = socket.recv(flags=flags, copy=copy, track=track)
    buf = memoryview(msg)
    A = np.frombuffer(buf, dtype=md['dtype'])
    return A.reshape(md['shape'])



import multipom
import random

# based on:
#  http://zguide.zeromq.org/py:mtserver
#  http://zguide.zeromq.org/py:hwclient
class FutronRemote():
    def __init__(self):
        self.context = zmq.Context()
        pass

    def predict(self, futron_stacked_obs):
        #  Socket to talk to server
        #print("Connecting to futron server…")
        socket = self.context.socket(zmq.REQ)

        baseport=multipom.PORT_FUTRON
        portcount=multipom.PROCS_FUTRON
        ports=[baseport + i for i in range(0,portcount)]
        port=random.choice(ports)
        socket.connect("tcp://localhost:"+str(port))
        zmq_send_array(socket, futron_stacked_obs)
        #  Get the reply.
        prediction = zmq_recv_array(socket)
        #print("Received reply ") #%s [ %s ]" % (request, message))
        return prediction




class old___FutronRemote():
    def __init__(self):
        self.context = zmq.Context()
        pass

    def predict(self, futron_stacked_obs):
        self.futron_socket = self.context.socket(zmq.DEALER)
        identity = u'client-%d' % os.getpid()
        self.futron_socket.identity = identity.encode('ascii')
        self.futron_socket.connect('tcp://localhost:5570')
        print('Client started: %s ' % (identity))

        poll = zmq.Poller()
        poll.register(self.futron_socket , zmq.POLLIN)
        reqs = 0

        #self.futron_socket.send_string(u'request #%d' % (reqs))
        zmq_send_array(self.futron_socket, futron_stacked_obs,copy=False)

        print('polling...')
        sockets = dict(poll.poll())
        print('sockets:',sockets)
        if socket in sockets:
            print('CLIENT got socket',socket)
            prediction = zmq_recv_array(socket,copy=False)
            tprint('Client %s received: %s' % (prediction))
            return prediction
        #else:
        #    print('CLIENT failed :(')

        self.futron_socket.close()
        #self.context.term()







# see http://zguide.zeromq.org/py:asyncsrv

class PredictionServerTask(threading.Thread):
    """ServerTask"""
    def __init__(self):
        threading.Thread.__init__ (self)

    def get_worker(self,context):
        return self.PredictionServerWorker(context)


    def run(self):
        context = zmq.Context()
        frontend = context.socket(zmq.ROUTER)
        frontend.bind('tcp://*:5570')

        backend = context.socket(zmq.DEALER)
        backend.bind('inproc://backend')

        workers = []
        for i in range(5):
            worker = self.get_worker(context)
            worker.start()
            workers.append(worker)

        zmq.proxy(frontend, backend)

        frontend.close()
        backend.close()
        context.term()



class PredictionServerWorker(threading.Thread):
    def __init__(self, context):
        threading.Thread.__init__ (self)
        self.context = context
        self.init()

    def init(self):
        pass

    def run(self):
        self.worker_socket = self.context.socket(zmq.DEALER)
        self.worker_socket.identity= (u'futron-server-%d' % os.getpid() ).encode('ascii')
        self.worker_socket.connect('inproc://backend')
        tprint('Worker started')
        #K.clear_session()
        count=0
        while True:
            self.work()
            count+=1

    def work(self):
        pass

'''





def futron_remote_predict_zqm_client(self, futron_stacked_obs):
    self.futron_socket = self.context.socket(zmq.DEALER)
    identity = u'client-%d' % os.getpid()
    self.futron_socket.identity = identity.encode('ascii')
    self.futron_socket.connect('tcp://localhost:5570')
    print('Client started: %s ' % (identity))

    poll = zmq.Poller()
    poll.register(self.futron_socket, zmq.POLLIN)
    reqs = 0

    # self.futron_socket.send_string(u'request #%d' % (reqs))
    zmq_send_array(self.futron_socket, futron_stacked_obs, copy=False)

    print('polling...')
    sockets = dict(poll.poll())
    print('sockets:', sockets)
    if socket in sockets:
        print('CLIENT got socket', socket)
        prediction = zmq_recv_array(socket, copy=False)
        tprint('Client %s received: %s' % (prediction))
    # else:
    #    print('CLIENT failed :(')

    self.futron_socket.close()
    self.context.term()

def zmq_send_array2(socket, A, flags=0, copy=True, track=False):
    """send a numpy array with metadata"""
    #A = A.copy(order='C')

    md = dict(
        dtype = str(A.dtype),
        shape = A.shape,
    )
    print('SEND zmq_send_array json intro:',md)
    socket.send_json(md, flags|zmq.SNDMORE)
    stats_help._print_object_info('SEND zmq_send_array send A', A)
    return socket.send(A, flags, copy=copy, track=track)


def zmq_recv_array2(socket, flags=0, copy=True, track=False):
    """recv a numpy array"""

    ident = socket.recv(flags=flags)
    print("RCVD ident",ident)
    md = socket.recv_json(flags=flags)
    print("RCVD md",md)

    #ident = socket.recv(flags=flags)
    msg = socket.recv(flags=flags, copy=copy, track=track)
    buf = memoryview(msg)
    A = np.frombuffer(buf, dtype=md['dtype'])
    A = A.copy(order='C')
    return A.reshape(md['shape'])




def orig_zmq_send_array(socket, A, flags=0, copy=True, track=False):
    """send a numpy array with metadata"""
    #A = A.copy(order='C')

    md = dict(
        dtype = str(A.dtype),
        shape = A.shape,
    )
    print('SEND json intro:',md)
    socket.send_json(md, flags|zmq.SNDMORE)
    print('SEND rest of A:',A)
    return socket.send(A, flags, copy=copy, track=track)

def orig_zmq_recv_array(socket, flags=0, copy=True, track=False):
    """recv a numpy array"""
    md = socket.recv_json(flags=flags)
    msg = socket.recv(flags=flags, copy=copy, track=track)
    buf = memoryview(msg)
    A = np.frombuffer(buf, dtype=md['dtype'])
    A = A.copy(order='C')
    return A.reshape(md['shape'])

'''





'''

# works for single env only
class MemtronServerZmq():
    def __init__(self):
        example_obs = obs_transformer.ObsTransformer.load_obs()
        example_obs = obs_transformer.ObsTransformer.obs_preproc_strategy(example_obs, strat='board_3d')
        obs_shape = example_obs.shape
        print(obs_shape)
        self.futron = Futron(obs_shape)

        self.context = zmq.Context()
        self.socket = self.context.socket(zmq.REP)
        self.socket.bind("tcp://*:5555")
        self.count = 0

    def run(self):
        while True:
            self.count += 1

            #global keras_graph
            #with keras_graph.as_default():

            try:
                #  Wait for next request from client
                #data = self.socket.recv_string()
                #print("Received: ", data)
                observation=zmq_recv_array(self.socket)
                #print('got:',type(observation))
                #observation = json.loads(data)

                prediction = self.futron.predict(observation)
                if self.count%100==0: print('.')
                #print('predicted:',prediction)
                #print(prediction)
                #res = jsonify({"prediction": prediction.tolist()})

                #  Send reply back to client
                #self.socket.send_string(res)
                zmq_send_array ( self.socket, prediction )
            except Exception as e:
                print(e)


# --- flask ---

class MemtronServerFlask(metaclass=abc.ABCMeta):
    def __init__(self):
        example_obs = obs_transformer.ObsTransformer.load_obs()
        example_obs = obs_transformer.ObsTransformer.obs_preproc_strategy(example_obs, strat='board_3d')
        obs_shape = example_obs.shape
        print(obs_shape)
        self.futron = Futron(obs_shape)

    def run(self, host="0.0.0.0", port=7878):
        app = Flask(self.__class__.__name__)

        @app.route("/futron", methods=["POST"])
        def action(): #pylint: disable=W0612
            #handles an action over http
            data = request.get_json()
            observation = data.get("obs")
            observation = json.loads(observation)

            prediction = self.futron.predict(observation)
            #print(prediction)
            return jsonify({"prediction": prediction.tolist()})

        @app.route("/ping", methods=["GET"])
        def ping(): #pylint: disable=W0612
            #Basic agent health check
            return jsonify(success=True)

        LOGGER.info("Starting agent server on port %d", port)
        print(host,port)
        app.run(host=host, port=port)

'' '


# works for single env only
def futron_remote_predict_zqm(self, futron_stacked_obs):
    try:
        self.futron_socket = self.context.socket(zmq.REQ)
        self.futron_socket.connect("tcp://localhost:5555")

        zmq_send_array(self.futron_socket, futron_stacked_obs)
        prediction = zmq_recv_array(self.futron_socket)

    except requests.exceptions.Timeout as e:
        print('Timeout!')
        # TODO: Fix this. It's ugly.
    except Exception as ex:
        print(ex)
        print('remote predict failed!')

    self.futron_socket.close()
    # self.context.term()

    return prediction


def futron_remote_predict_flask(self, futron_stacked_obs):
    # build request
    # send to server
    # decode results
    #

    obs_serialized = json.dumps(futron_stacked_obs.tolist())  # , cls=utility.PommermanJSONEncoder)
    request_url = "http://{}:{}/futron".format(_futron_host, _futron_port)
    try:
        req = requests.post(
            request_url,
            timeout=0.15,
            json={
                "obs":
                    obs_serialized,
            })
        # print('REQ',req)
        res = req.json()
        # print('RES',res)
        prediction = np.array(res['prediction'])
        # print(prediction.shape)
    except requests.exceptions.Timeout as e:
        print('Timeout!')
        # TODO: Fix this. It's ugly.

    return prediction

'''