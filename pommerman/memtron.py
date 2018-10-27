import numpy as np
from pprint import pprint as pp

REDIS = False

try:
    from . import redislib
except: pass

try:
    import redislib
except: pass


import copy

# if using vecenvs for parts of the stack, some parts can be 3D and some 4D
def obs_arraystack_fuse(stack):
    #return np.concatenate(stack, axis=1)
    dim=3
    if dim==4:
        dim4_stack=[ layer if len(layer.shape)==4 else np.expand_dims(layer,axis=0) for layer in stack ]
        return np.concatenate(dim4_stack, axis=3)
    else:
        dim3_stack=[ layer if len(layer.shape)==3 else np.squeeze(layer,axis=0) for layer in stack ]
        return np.concatenate(dim3_stack, axis=2)

    '''
    if len(stack[0].shape)==4:
        return np.concatenate(stack, axis=3)
    if len(stack[0].shape)==3:
        return np.concatenate(stack, axis=2)
    '''

def obs_npstack_fuse(stack):
    #return np.concatenate(stack, axis=1)
    if len(stack.shape)==4:
        return np.concatenate(stack, axis=3)
    elif len(stack.shape)==3:
        return np.concatenate(stack, axis=2)
    return None

def futron_input_layers(obs):
    #obs = np.transpose(obs,axes=(0,3,1,2))
    return obs[:,:,:].astype(float)

def futron_label_layers(obs):
    #obs = np.transpose(obs,axes=(0,3,1,2))
    return obs[:,:,:].astype(float)




import keras
from keras.datasets import mnist
from keras.models import Sequential
from keras.layers import Dense, Dropout, Flatten
from keras.layers import Conv2D, MaxPooling2D
from keras import backend as K
import tensorflow as tf


#k=K.tensorflow_backend._get_available_gpus()
#print(k)


FUTRON_LAYERS_OUT=4
POMPREDICTOR_LAYERS_OUT=13


def base_cnn_layer( inp ):
    x=Conv2D(32, kernel_size=(5, 5),activation='relu',padding='same',)(inp)
    x=keras.layers.BatchNormalization()(x)
    return x



class deep_net_keras:

    filepath='model_saved.save'
    batch_size=32

    def __init__(self,filepath):
        self.setpath(filepath)

    def setpath(self,filepath):
        self.filepath = filepath

    def load(self):
        try:
            self.model = keras.models.load_model(self.filepath)
            print('Load keras model: OK')
            return self.model
        except:
            print('Load keras model: FAIL')
            return None

    def save(self):
        self.model.save(self.filepath)

    def load_or_init(self):
        if not self.load():
            self.create_model()
            self.compile()

    def create_model(self):
        self._create_model( self.input_shapes)

    def _create_model(self, input_shapes):
        inputs = keras.Input(shape=input_shapes[0])
        x=Conv2D(FUTRON_LAYERS_OUT, kernel_size=(5, 5), activation='linear', padding='same', )(x)
        predictions=x
        #predictions=keras.layers.add( [x,inputs])
        self.model = keras.Model( inputs=inputs, outputs=predictions)
        return self.model


    def compile(self):
        loss=keras.losses.mean_squared_error
            #categorical_crossentropy
        self.model.compile(loss=loss,
                  optimizer=keras.optimizers.Adam(), #keras.optimizers.Adadelta(),
                  metrics=['accuracy'])

    def fit(self,x_train, y_train,x_test, y_test):
        batch_size = self.batch_size
        epochs=5
        self.model.fit(x_train, y_train,
                  batch_size=batch_size,
                  epochs=epochs,
                  verbose=1,
                  validation_data=(x_test, y_test))

    def eval(self, x_test, y_test):
        score = self.model.evaluate(x_test, y_test, verbose=0)
        print('Test loss:', score[0])
        print('Test accuracy:', score[1])
        return score[1]






class futron_deep_net_keras_1(deep_net_keras):

    def _create_model(self, input_shapes):
        inputs = keras.Input(shape=input_shapes[0])

        x=base_cnn_layer(inputs)
        x=base_cnn_layer(x)
        x=base_cnn_layer(x)
        x=base_cnn_layer(x)
        x=base_cnn_layer(x)

        # can use sigmoid if all outputs are between 0 and 1...?
        x=Conv2D(FUTRON_LAYERS_OUT, kernel_size=(5, 5), activation='sigmoid', padding='same', )(x)
        predictions=x

        #predictions=keras.layers.add( [x,inputs])

        self.model = keras.Model( inputs=inputs, outputs=predictions)
        return self.model




class contextfree_pompredictor_deep_net_keras_1(deep_net_keras):

    def _create_model(self, input_shapes):
        inputs = keras.Input(shape=input_shapes[0])
        x=base_cnn_layer(inp)
        x=base_cnn_layer(x)
        x=base_cnn_layer(x)
        x=Conv2D(POMPREDICTOR_LAYERS_OUT, kernel_size=(5, 5), activation='linear', padding='same', )(x)
        predictions=x
        #predictions=keras.layers.add( [x,inputs])
        self.model = keras.Model( inputs=inputs, outputs=predictions)
        return self.model



class contextual_pompredictor_deep_net_keras_1(deep_net_keras):

    def _create_model(self, input_shapes):
        obs_inputs = keras.Input(shape=input_shapes[0]) #_obs)
        blf_inputs = keras.Input(shape=input_shapes[1]) #_prev_belief)

        x=base_cnn_layer(obs_inputs)
        x=base_cnn_layer(x)
        x=base_cnn_layer(x)
        obs_hip=x

        x=base_cnn_layer(blf_inputs)
        x=base_cnn_layer(x)
        x=base_cnn_layer(x)
        blf_hip=x

        spine = keras.layers.Concatenate( [obs_hip,blf_hip ])

        x=base_cnn_layer(spine)
        x=base_cnn_layer(x)
        x=base_cnn_layer(x)

        x=Conv2D(POMPREDICTOR_LAYERS_OUT, kernel_size=(5, 5), activation='linear', padding='same', )(x)
        predictions=x
        #predictions=keras.layers.add( [x,inputs])
        self.model = keras.Model( inputs=[obs_inputs,blf_inputs], outputs=predictions)
        return self.model






import sklearn
import sklearn.model_selection



# Another idea is to store the entire game in 1 object.
# That could be file or in redis.
# Then we pick random games and play the whole game.



class EnvMem:
    count=0

    def __init__(self):
        if REDIS:
            self.storage_set = redislib.redset('futron_storage')
        #self.storage_list = redislib.redlist('futron_storage')

    def store(self, past_obs, action, obs, reward, done, glob_obs ):
        self.example_obs=obs    # isnt right
        tupl = (past_obs, action, obs, reward, done, glob_obs)

        # added to set
        if REDIS:
            self.storage_set.sadd( tupl )

        # should we ALSO add it to a list.  That way we can replay whole sequences.
        # will this be a massive list?
        #self.storage_list.sadd( tupl )

        self.count += 1
        SAVE_FREQ = 1000
        pass

    # get random mems
    def sample(self, batch_size):
        if REDIS:
            res= self.storage_set.srandbatch(batch_size)
            return res

    # get random sequences
    '''
    def sample_seqs(self, batch_size):
        res= self.storage_set.srandbatch(batch_size)
        return res
    '''




class Futron:
    example_obs = None

    def __init__(self,input_shape):
        self.count = 0
        self.env_mem = EnvMem()

        #x_all, y_all = self.fetch_batch()
        self.model = futron_deep_net_keras_1('model_saved1.keras')
        self.model.input_shapes = [(input_shape[0], input_shape[1], input_shape[2],), ]
        self.model.load_or_init()
        print(self.model.model.summary())

    def predict(self, obs):
        obs=np.expand_dims(obs, axis=0)
        return self.model.model.predict([obs,])

    # -- before this point: using memtron

    # -- after this point: training memtron



    # convert from (regular python) arrays, to numpy arrays
    def mems_to_stack(self,mems):
        x = []
        y = []
        for m in mems:

            #print(m[0][0].shape)
            if len(m[0][0].shape)==3:
                pass
            # input vector
            x.append(np.concatenate(m[0], axis=3))

            # output vector
            outs=[]
            for out in m[1]:
                outs.append( out[:,:,8:12] ) # flames, bombs, bomb_blast_strength, bomb_life
            y_fused = np.concatenate(outs, axis=1)
            #y_fused = np.expand_dims(y_fused, axis=2)
            y.append(np.expand_dims(y_fused, 0))

        x_stack = np.concatenate(x, axis=0)
        y_stack = np.concatenate(y, axis=0)
        return x_stack, y_stack



    def fetch_batch(self):
        # fetch samples
        batch_size=32
        mems_raw = self.env_mem.sample(batch_size)
        if not mems_raw: return None, None

        mems = [(rec[0],rec[2]) for rec in mems_raw]
        if mems==[]:
            print("no memories");
            return None, None

        mems_stack_in, mems_stack_out  = self.mems_to_stack(mems)
        #print( mems_stack_in.shape, mems_stack_out.shape)
        return mems_stack_in, mems_stack_out


    def train_step(self):
        import numpy
        import random

        print(self.model.model.summary())

        print("TRAINUP")
        for iter in range(0,20):
            print ('*** Itern ',iter)
            x_all, y_all = self.fetch_batch()

            # notice we are not keeping ANY samples out of training.
            # so we dont have proper validation, no protection from overfitting.
            x_train, x_test, y_train, y_test = sklearn.model_selection.train_test_split(x_all, y_all)
            # kn.create_model()
            # kn.compile()
            self.model.fit(x_train, y_train, x_test, y_test)
            self.model.eval(x_test, y_test)

        print("SAVING")
        self.model.save()

        z=None
        tries=0
        while z is None:
            ind = random.randint(0, len(x_test)-1)
            if np.sum( y_test[ind] ) or tries>10:
                z = numpy.expand_dims(x_test[ind], 0)
                zy = numpy.expand_dims(y_test[ind], 0)
            tries+=1

        layer = 0
        row = 9
        # print("z")
        # z[layer][row][3]=0.654321
        # print(z[layer][row])

        # output probs
        print("predict")
        ypred = self.model.model.predict([z])
        print("ypred")
        print(ypred)  # [layer][row])

        row_labels = ['Fog', 'SELF', 'ENEMY', 'ALLY',
                      'Wood', 'Rigid', 'Kick', 'ExtraBomb',
                      'Flames', 'Bomb',
                      'bomb_blast_strength', 'bomb_life', 'AUX']

        for row in range(0,FUTRON_LAYERS_OUT): #range(0, 13):
            print('----------------------------')
            np.set_printoptions(precision=2)

            print(" ROW :", row_labels[row+8])
            print("Raw predicted")
            with np.printoptions(precision=2, suppress=True):
                print(ypred[ 0, :, :, row])
                print("Round predicted")
                print(np.round(ypred[ 0, :, :, row]))
                print("Actual")
                print(zy[ 0, :, :, row])  # [layer][row])






class ContextFreePompredictor:
    example_obs = None

    def __init__(self):
        self.count = 0
        self.env_mem = EnvMem()

        x_all, y_all = self.fetch_batch()
        self.model = contextfree_pompredictor_deep_net_keras_1('contextfree_pompredictor.keras')
        self.model.input_shapes = [ (x_all.shape[1], x_all.shape[2], x_all.shape[3],), ]
        self.model.load_or_init()
        print(self.model.model.summary())

    def predict(self, obs):
        obs=np.expand_dims(obs, axis=0)
        return self.model.model.predict([obs,])

    # -- before this point: using

    # -- after this point: training

    # convert from (regular python) arrays, to numpy arrays
    def mems_to_stack(self,mems):
        x = []
        y = []
        for m in mems:

            # input vector
            x.append(np.concatenate(m[0], axis=3))

            # output vector
            outs=[]
            for out in m[1]:
                outs.append( out[:,:,8:12] ) # flames, bombs, bomb_blast_strength, bomb_life
            y_fused = np.concatenate(outs, axis=1)
            #y_fused = np.expand_dims(y_fused, axis=2)
            y.append(np.expand_dims(y_fused, 0))

        x_stack = np.concatenate(x, axis=0)
        y_stack = np.concatenate(y, axis=0)
        return x_stack, y_stack



    def fetch_batch(self):
        # fetch samples
        batch_size=32
        mems_raw = self.env_mem.sample(batch_size)
        mems = [(rec[0],rec[2]) for rec in mems_raw]
        if mems==[]: print("no memories"); return

        mems_stack_in, mems_stack_out  = self.mems_to_stack(mems)
        #print( mems_stack_in.shape, mems_stack_out.shape)
        return mems_stack_in, mems_stack_out


    def train_step(self):
        import numpy
        import random

        print(self.model.model.summary())

        print("TRAINUP")
        for iter in range(0,20):
            print ('*** Itern ',iter)
            x_all, y_all = self.fetch_batch()

            # notice we are not keeping ANY samples out of training.
            # so we dont have proper validation, no protection from overfitting.
            x_train, x_test, y_train, y_test = sklearn.model_selection.train_test_split(x_all, y_all)
            # kn.create_model()
            # kn.compile()
            self.model.fit(x_train, y_train, x_test, y_test)
            self.model.eval(x_test, y_test)

        print("SAVING")
        self.model.save()

        z=None
        tries=0
        while z is None:
            ind = random.randint(0, len(x_test)-1)
            if np.sum( y_test[ind] ) or tries>10:
                z = numpy.expand_dims(x_test[ind], 0)
                zy = numpy.expand_dims(y_test[ind], 0)
            tries+=1

        layer = 0
        row = 9
        # print("z")
        # z[layer][row][3]=0.654321
        # print(z[layer][row])

        # output probs
        print("predict")
        ypred = self.model.model.predict([z,],)
        print("ypred")
        print(ypred)  # [layer][row])

        row_labels = ['Fog', 'SELF', 'ENEMY', 'ALLY',
                      'Wood', 'Rigid', 'Kick', 'ExtraBomb',
                      'Flames', 'Bomb',
                      'bomb_blast_strength', 'bomb_life', 'AUX']

        for row in range(0,FUTRON_LAYERS_OUT): #range(0, 13):
            print('----------------------------')
            np.set_printoptions(precision=2)

            print(" ROW :", row_labels[row+8])
            print("Raw predicted")
            with np.printoptions(precision=2, suppress=True):
                print(ypred[ 0, :, :, row])
                print("Round predicted")
                print(np.round(ypred[ 0, :, :, row]))
                print("Actual")
                print(zy[ 0, :, :, row])  # [layer][row])





class ContextualPompredictor:
    example_obs = None

    def __init__(self):
        self.count = 0
        self.env_mem = EnvMem()
        x_all, y_all = self.fetch_batch()
        self.model = futron_deep_net_keras_1('contextual_pompredictor.keras')
        self.model.input_shapes = [ (x_all.shape[1], x_all.shape[2], x_all.shape[3],),]
        self.model.load_or_init()
        print(self.model.model.summary())

    def predict(self, obs):
        obs=np.expand_dims(obs, axis=0)
        return self.model.model.predict([obs,],)

    # -- before this point: using memtron

    # -- after this point: training memtron



    # convert from (regular python) arrays, to numpy arrays
    def mems_to_stack(self,mems):
        x = []
        y = []
        for m in mems:

            # input vector
            x.append(np.concatenate(m[0], axis=3))

            # output vector
            outs=[]
            for out in m[1]:
                outs.append( out[:,:,8:12] ) # flames, bombs, bomb_blast_strength, bomb_life
            y_fused = np.concatenate(outs, axis=1)
            #y_fused = np.expand_dims(y_fused, axis=2)
            y.append(np.expand_dims(y_fused, 0))

        x_stack = np.concatenate(x, axis=0)
        y_stack = np.concatenate(y, axis=0)
        return x_stack, y_stack



    def fetch_batch(self):
        # fetch samples
        batch_size=32
        mems_raw = self.env_mem.sample(batch_size)
        mems = [(rec[0],rec[2]) for rec in mems_raw]
        if mems==[]: print("no memories"); return

        mems_stack_in, mems_stack_out  = self.mems_to_stack(mems)
        #print( mems_stack_in.shape, mems_stack_out.shape)
        return mems_stack_in, mems_stack_out


    def train_step(self):
        import numpy
        import random

        print(self.model.model.summary())

        print("TRAINUP")
        for iter in range(0,20):
            print ('*** Itern ',iter)
            x_all, y_all = self.fetch_batch()

            # notice we are not keeping ANY samples out of training.
            # so we dont have proper validation, no protection from overfitting.
            x_train, x_test, y_train, y_test = sklearn.model_selection.train_test_split(x_all, y_all)
            # kn.create_model()
            # kn.compile()
            self.model.fit(x_train, y_train, x_test, y_test)
            self.model.eval(x_test, y_test)

        print("SAVING")
        self.model.save()

        z=None
        tries=0
        while z is None:
            ind = random.randint(0, len(x_test)-1)
            if np.sum( y_test[ind] ) or tries>10:
                z = numpy.expand_dims(x_test[ind], 0)
                zy = numpy.expand_dims(y_test[ind], 0)
            tries+=1

        layer = 0
        row = 9
        # print("z")
        # z[layer][row][3]=0.654321
        # print(z[layer][row])

        # output probs
        print("predict")
        ypred = self.model.model.predict([z],)
        print("ypred")
        print(ypred)  # [layer][row])

        row_labels = ['Fog', 'SELF', 'ENEMY', 'ALLY',
                      'Wood', 'Rigid', 'Kick', 'ExtraBomb',
                      'Flames', 'Bomb',
                      'bomb_blast_strength', 'bomb_life', 'AUX']

        for row in range(0,FUTRON_LAYERS_OUT): #range(0, 13):
            print('----------------------------')
            np.set_printoptions(precision=2)

            print(" ROW :", row_labels[row+8])
            print("Raw predicted")
            with np.printoptions(precision=2, suppress=True):
                print(ypred[ 0, :, :, row])
                print("Round predicted")
                print(np.round(ypred[ 0, :, :, row]))
                print("Actual")
                print(zy[ 0, :, :, row])  # [layer][row])












class Rememberator():
    _permamem = None

    def __init__(self, obs_shape):
        self.reset(obs_shape)

    def reset(self,obs_shape):
        self._permamem = np.zeros(obs_shape)

    def get(self):
        return self._permamem

    def store(self, obs):
        self._permamem = obs # NOT RIGHT
        pass

    def tick(self):
        #move state fwd 1 step so memories can age
        pass




HISTRON = True
HIST_LEN = 2
REMEMBERATOR = False
FUTRON = True
FUTRON_PREDICT = False

from gym import spaces


# make an env
class Memtron():
    example_obs = None
    pastron_stack = None   # Pastron stack
    prev_obs=None

    def __init__(self, obs_in_shape):
        '''
        self.action_space = self.inner_env.action_space
        #self.observation_space = self.inner_env.observation_space
        self.observation_space = spaces.Box(0,1,[11,11,26] ) # hack
        self.reward_range = self.inner_env.reward_range
        self.metadata = self.inner_env.metadata
        '''
        self.obs_in_shape = obs_in_shape

        if HISTRON:
            self.pastron_stack = []
            for i in range(0, HIST_LEN):
                #print(self.obs_in_shape)
                #pp(self.obs_in_shape)
                it = np.zeros(self.obs_in_shape)
                self.pastron_stack.append(it)

        if REMEMBERATOR:
            self.rememberator = Rememberator(self.obs_in_shape)
        if FUTRON:
            self.futron = Futron(self.obs_in_shape)


    def _memerate(self, obs):
        if REMEMBERATOR:
            # self._fullboard_permamem.remember(obs)  #
            # at first: just add the rigids.
            self.rememberator.store(obs)

        stack = []

        # add to recent memory stack
        if HISTRON:
            _prev_last_obs = copy.deepcopy(self.pastron_stack)
            self.pastron_stack.append(obs)
            self.pastron_stack.pop(0)

            stack.append( obs_arraystack_fuse(self.pastron_stack))
        else:
            stack.append(self.obs)


        if REMEMBERATOR:
            stack.append(self.rememberator.get())


        if FUTRON and FUTRON_PREDICT:
            # futron inputs: rememberator
            futron_stacked_obs = obs_arraystack_fuse(stack)
            future = self.futron.predict(futron_stacked_obs)
            stack.append(future)


        stacked_obs = obs_arraystack_fuse(stack)
        return stacked_obs #, _prev_last_obs



    def _episode_reset(self):
        if HISTRON:
            self._last_obs = [np.zeros(self.obs_in_shape) for i in range(0, HIST_LEN)]

        if REMEMBERATOR:
            self.rememberator.reset(self.obs_in_shape)

        if FUTRON:
            sample = self.futron.fetch_batch()[0]


    def _remember_transition(self,prev_obs,action,obs,r,done,glob_obs):
        if FUTRON:
            self.futron.env_mem.store(prev_obs, action, obs, r, done, glob_obs)

        #   could do multistep prediction
        # action reward_time_machine = train_predictor(action, self._prev_last_obs -> obs, reward)

from stable_baselines.common.vec_env.base_vec_env import VecEnv, VecEnvWrapper
from stable_baselines.common.vec_env.subproc_vec_env import SubprocVecEnv


class MemtronEnv(Memtron):
    action_space=None
    inner_env=None
    observation_space=None
    reward_range=None
    metadata=None

    def __init__(self, inner_env, obs_out_shape=None):
        super().__init__( obs_out_shape )
        self.inner_env = inner_env

        if hasattr(self.inner_env,'num_envs'):
            self.num_envs = self.inner_env.num_envs
        else:
            self.num_envs = 1

        env_ref = self.inner_env_ref()
        self.action_space = env_ref.action_space

        #self.observation_space = self.inner_env.observation_space
        shape_tuple = env_ref.observation_space.shape
        self.observation_space = spaces.Box(0,1,[shape_tuple[0],shape_tuple[1],self.output_layers() ] ) # hack

        if hasattr(env_ref,'reward_range'): self.reward_range = env_ref.reward_range
        else: self.reward_range = None

        if hasattr(env_ref,'metadata'): self.metadata = env_ref.metadata
        else: self.metadata = None


    def inner_env_ref(self):
        # abstract away vecenv vs non-vec
        if isinstance(self.inner_env, SubprocVecEnv):
            env_ref = self.inner_env
        elif isinstance(self.inner_env, VecEnv):
            env_ref = self.inner_env.envs[0]
        else:
            env_ref = self.inner_env
        return env_ref

    def output_layers(self):
        env_ref = self.inner_env_ref()
        input_shape_tuple = env_ref.observation_space.shape

        output_layers=0

        pastron_layers = input_shape_tuple[2] * HIST_LEN
        output_layers += pastron_layers

        if FUTRON_PREDICT:
            output_layers += 0.12345 # TODO: FIXME
            pass

        return output_layers


    def reset(self):
        self._episode_reset()
        obs = self.inner_env.reset()
        return self._memerate(obs)


    def step(self, action):
        agent_obs, terminal, agent_reward, info = self.inner_env.step(action)
        # agent_obs is not featurized..

        glob_obs=None # TODO:
        self._remember_transition( self.prev_obs, action, agent_obs, agent_reward, terminal, glob_obs )
        mem_obs =  self._memerate(agent_obs)
        # does it get reset if terminal=True?
        if terminal: self._episode_reset()

        return mem_obs, terminal, agent_reward, info

import sys

if __name__ == "__main__":
    print("MAIN")
    futron = Futron()
    futron.train_step()
