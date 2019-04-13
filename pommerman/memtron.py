import numpy as np
from pprint import pprint as pp

import keras.backend as K

#import tensorflow as tf
#tf.Session(config=tf.ConfigProto(log_device_placement=True))

'''

config = K.tf.ConfigProto()
config.gpu_options.allow_growth = True
session = K.tf.Session(config=config)
'''

REDIS = False
REDIS_READ = False and REDIS
REDIS_WRITE = False and REDIS


import os
import zmq
import sys
import threading
import time
from random import randint, random





tf_device='/cpu:0'

try:
    from . import redislib
except:
    print('failed: from . import redislib')
    pass

    try:
        import redislib
    except:
        print('failed: import redislib')
        pass


import copy
from stats_help import *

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



import rcutil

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
            self.compile()

            global futron_graph
            futron_graph = tf.get_default_graph()

            print('Load keras model: OK '+self.filepath)

            return self.model
        except Exception as e:
            print('Load keras model: FAIL '+self.filepath)
            print( e, str(e) )
            return None

    def save(self):
        # turn off ctrl-C
        rcutil.signal_install__int_null()

        self.compile()
        self.model.save(self.filepath, overwrite=True, include_optimizer=True)

        # restore ctrl-C
        rcutil.signal_install__int_default()

    def load_or_init(self):
        # turn off ctrl-C
        #rcutil.signal_install__int_null()

        if not self.load():
            #with tf.device(tf_device):
            self.create_model()
            self.compile()

            #global keras_graph
            #keras_graph = tf.get_default_graph()

        # restore ctrl-C
        #rcutil.signal_install__int_default()

    def create_model(self):
        self._create_model( self.input_shapes)

    def _create_model(self, input_shapes):
        inputs = keras.Input(shape=input_shapes[0])
        x=Conv2D(16, kernel_size=(5, 5), activation='linear', padding='same', )(x)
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
        epochs=10
        tb=keras.callbacks.TensorBoard(log_dir='./tb_logs', histogram_freq=0, batch_size=self.batch_size,
                                     write_graph=True,
                                     write_grads=False, write_images=True, embeddings_freq=0)
        self.model.fit(x_train, y_train,
                  batch_size=batch_size,
                  epochs=epochs,
                  verbose=1,
                  validation_data=(x_test, y_test),
                       callbacks=[tb,]

                       )

    def eval(self, x_test, y_test):
        score = self.model.evaluate(x_test, y_test, verbose=0)
        print('Test loss:', score[0])
        print('Test accuracy:', score[1])
        return score[1]





def base_cnn_layer( inp, layers=32 ):
    x=Conv2D(layers, kernel_size=(5, 5),activation='relu',padding='same',)(inp)
    x=keras.layers.BatchNormalization()(x)
    return x




class futron_deep_net_keras_1(deep_net_keras):

    def _create_model(self, input_shapes):
        inputs = keras.Input(shape=input_shapes[0])

        x=base_cnn_layer(inputs,layers=24)
        x=base_cnn_layer(x,layers=10)

        # keras.layers.BatchNormalization()
        repeat_layer= Conv2D(10, kernel_size=(5, 5),activation='relu',padding='same',)
        x=repeat_layer(x)
        x=repeat_layer(x)
        x=repeat_layer(x)
        x=repeat_layer(x)

        # can use sigmoid if all outputs are between 0 and 1...?
        x=Conv2D(FUTRON_LAYERS_OUT, kernel_size=(5, 5), activation='sigmoid', padding='same', )(x)
        predictions=x

        #predictions=keras.layers.add( [x,inputs])

        self.model = keras.Model( inputs=inputs, outputs=predictions)
        return self.model






class futron_deep_net_keras_2(deep_net_keras):

    def _create_model(self, input_shapes):
        inputs = keras.Input(shape=input_shapes[0])

        x=base_cnn_layer(inputs,layers=12)
        x=base_cnn_layer(x,layers=7)

        # keras.layers.BatchNormalization()
        repeat_layer= Conv2D(7, kernel_size=(5, 5),activation='relu',padding='same',)
        x=repeat_layer(x)
        x=repeat_layer(x)
        x=repeat_layer(x)
        x=repeat_layer(x)

        # can use sigmoid if all outputs are between 0 and 1...?
        x=Conv2D(FUTRON_LAYERS_OUT, kernel_size=(5, 5), activation='sigmoid', padding='same', )(x)
        predictions=x

        #predictions=keras.layers.add( [x,inputs])

        self.model = keras.Model( inputs=inputs, outputs=predictions)
        return self.model



'''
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

'''




import sklearn
import sklearn.model_selection



# Another idea is to store the entire game in 1 object.
# That could be file or in redis.
# Then we pick random games and play the whole game.

MEMTRON_FILESYSTEM_WRITE=False
MEMTRON_FILESYSTEM_READ=True
import rcutil
import _pickle as cPickle
import gzip

class EnvMem:
    count=0

    memfile_paths=[]
    memfile_folder_list='memtron/memlist.pkl'
    memfile_folder='memtron/mem/'

    def __init__(self,storage_key='futron_storage'):
        if REDIS_READ:
            self.storage_set = redislib.redset(storage_key+'_set')
            self.storage_list = redislib.redlist(storage_key+'_list')

    def store(self, past_obs, action, obs, reward, done, glob_obs, pastron_stack_store, step_count ):
        self.example_obs=obs    # isnt right
        tupl = (past_obs, action, obs, reward, done, glob_obs, pastron_stack_store, step_count)

        # added to set
        if REDIS_WRITE:
            self.storage_set.sadd( tupl )
            self.storage_list.lpush( tupl )

        if MEMTRON_FILESYSTEM_WRITE:
            # random name
            memfile_path = self.memfile_folder + rcutil.get_rand_string(32)+'.pkl'

            #write memory to file
            cPickle.dump(tupl, gzip.open(memfile_path, 'wb'))

            self.memfile_paths.append( memfile_path )
            if len(self.memfile_paths)%10000==0:
                cPickle.dump(self.memfile_paths, gzip.open(self.memfile_folder_list, 'wb'))

        self.count += 1
        SAVE_FREQ = 1000
        pass

    # get random mems
    def sample(self, batch_size,set='TRAIN'):
        if REDIS_READ:
            res= self.storage_set.srandbatch(batch_size)
            return res
        if MEMTRON_FILESYSTEM_READ:
            if not len(self.memfile_paths):
                # get file list
                self.memfile_paths = os.listdir(self.memfile_folder)

            # random selection
            files = random.sample(self.memfile_paths, batch_size)
            smpl=[]
            for f in files:
                fp = gzip.open(self.memfile_folder+f, 'rb')  # This assumes that primes.data is already packed with gzip
                smpl.append( cPickle.load(fp) )
                fp.close()

            return smpl

        print('EnvMem.Sample with no Storage Reader')
        return None

    # get random sequences
    '''
    def sample_seqs(self, batch_size):
        res= self.storage_set.srandbatch(batch_size)
        return res
    '''

import stats_help


class Futron:
    example_obs = None
    layer_count = FUTRON_LAYERS_OUT # static is not good. use method

    def __init__(self,input_shape,futron_storage_key='futron_storage',model_path='futron_model_01.keras'): #futron_model_2p2f.keras'):
        """
        futron_model_01.keras : futron_deep_net_keras_1
        futron_model_2p2f.keras : futron_deep_net_keras_2
        """

        self.model_path = model_path
        self.count = 0
        self.env_mem = EnvMem(futron_storage_key)

        #x_all, y_all = self.fetch_batch()
        #with tf.device(tf_device):
        self.model = futron_deep_net_keras_2(self.model_path)

        # Sometimes input_shape is 3-tuple.  sometimes wrapped.
        #input_shape=input_shape[0]
        if type(input_shape)==list:
            input_shape=input_shape[0]

        # TODO: name this input shape, make sure it changes along with pastron
        self.model.input_shapes = [(input_shape[0], input_shape[1], input_shape[2]*2,), ]
        self.model.load_or_init()
        print(self.model.model.summary())

    def predict(self, obs):
        obs=np.expand_dims(obs, axis=0)

        predict_debug=False
        if predict_debug:
            stats_help._print_object_info('futron predict input 1',obs)
            obs_transformer._inspect_layered_obs( obs, dim=4,layer=[8,9,10,11],small=False )
            stats_help._print_object_info('futron predict input 2',obs)
            obs_transformer._inspect_layered_obs( obs, dim=4,offset=20, layer=[8,9,10,11],small=False )

        #with tf.device(tf_device):

        with futron_graph.as_default():
            out = self.model.model.predict([obs,])

        if predict_debug:
            stats_help._print_object_info('futron predict out',out)
            obs_transformer._inspect_layered_obs( out, dim=4, layer_kind='futron',small=False )

        return out

    # -- before this point: using memtron

    # -- after this point: training memtron


    def _view_mems(self,mems):
        for idx,m in enumerate(mems):
            stats_help._print_object_info("mem"+str(idx),m)
    #
    # mem structure:
    # each mem is meant to be x, y that goes directly into Futron predictor.

    # so mems_stack_in is input memories for prediction.
    # mems_stack_out is output prediction.

    # there should be batch_size of both

    # convert from (regular python) arrays, to numpy arrays
    def mems_to_np_pair(self,mems):
        x = []
        y = []
        #m: object
        for m in mems:

            #print(m[0][0].shape)
            in_mem = m[0]
            if len(in_mem.shape) == 3:
                pass
                #in_mem = np.expand_dims(in_mem, axis=0)
            else:
                print("in_mem must be dim=3 ")
                sys.exit(1)
            # input vector
            #print(m[0].shape)

            # add batch dim
            x.append(np.expand_dims(in_mem, 0)) #np.concatenate(m[0], axis=2))



            out_mem=m[1]
            if len(out_mem.shape) == 3:
                pass
                #in_mem = np.expand_dims(in_mem, axis=0)
            else:
                print("in_mem must be dim=3 ")
                sys.exit(1)

            # output vector
            out_mems=[]

            # decide what is being predicted here
            out_mems.append(out_mem[:,:,8:12] ) # flames, bombs, bomb_blast_strength, bomb_life - 4 layers

            y_fused = np.concatenate(out_mems, axis=2)

            # add batch dim
            y.append(np.expand_dims(y_fused, 0))

        # axis0 is batch
        x_stack = np.concatenate(x, axis=0)
        y_stack = np.concatenate(y, axis=0)
        return x_stack, y_stack


    def get_futron_layers_3d(self,npa):
        return npa[:, :, 8 ]


    def fetch_batch__2p4f(self,batch_size=32):
        # fetch samples 2 from past and 4 from future
        mems_raw = self.env_mem.sample(batch_size)
        if not mems_raw: #print("no memories");
            return None, None

        x_fused=[]
        y_fused=[]

        # which parts of the memories are we fetching?
        for rec in mems_raw:
            #stats_help._print_object_info('mem rec',rec)
            pastron_stack=rec[6]
            # 4 obs in array

            # oldest is 0
            p0=pastron_stack[0]
            p0=obs_transformer.ObsTransformer.clear_futron_layers(p0)

            p1=pastron_stack[1]
            p1=obs_transformer.ObsTransformer.clear_futron_layers(p1)

            #print('fetch_batch__2p4f')
            #obs_transformer._inspect_layered_obs(p1,layer=-1,layer_kind='agent')

            # ignore this memory if the past has blanks?
            # decided not to.
            #if np.count_nonzero( p1 )>0.0:

            x_fuse = np.concatenate([p0,p1], axis=2)
            x_fused.append(x_fuse)

            # newest is 3
            future_stack_offset=2
            ffs=[]
            for i_stack in range(0,12):
                lyy=self.get_futron_layers_3d( pastron_stack[future_stack_offset+i_stack] )
                ffs.append( np.expand_dims( lyy, axis=2) )

            # fs[0:2]
            fs=[]
            fs.append( ffs[0] )
            fs.append( ffs[0] )


            lay=ffs[2:5]
            summm=np.concatenate( lay, axis=2)
            mx = np.expand_dims( summm.max(axis=2), axis=2)
            if False:
                stats_help._print_object_info("futron 2-5 lay",lay)
                stats_help._print_object_info("futron 2-5 summ",summm)
                stats_help._print_object_info("futron 2-5 mx",mx)

            fs.append( mx)

            lay=ffs[5:15]
            summm=np.concatenate( lay, axis=2)
            mx = np.expand_dims( summm.max(axis=2), axis=2)
            if False:
                stats_help._print_object_info("futron 5-15 lay",lay)
                stats_help._print_object_info("futron 5-15 summ",summm)
                stats_help._print_object_info("futron 5-15 mx",mx)

            fs.append( mx)

            y_fuse = np.concatenate( fs, axis=2)

            if False:
                stats_help._print_object_info("fs",fs)
                obs_transformer._inspect_layered_obs(x_fuse,layer=[9],dim=3,small=False,layer_kind='agent' )
                obs_transformer._inspect_layered_obs(x_fuse,layer=[9],offset=20,dim=3,small=False,layer_kind='agent' )
                obs_transformer._inspect_layered_obs(x_fuse,layer=[8],dim=3,small=False,layer_kind='agent' )
                obs_transformer._inspect_layered_obs(x_fuse,layer=[8],offset=20,dim=3,small=False,layer_kind='agent' )
                obs_transformer._inspect_layered_obs(y_fuse,dim=3,small=False,layer_kind='futron24' )

            y_fused.append(y_fuse)

        return x_fused, y_fused



    def fetch_batch__2p2f(self,batch_size=32):
        # fetch samples 2 from past and 2 from future
        mems_raw = self.env_mem.sample(batch_size)
        if not mems_raw: #print("no memories");
            return None, None

        x_fused=[]
        y_fused=[]

        # which parts of the memories are we fetching?
        for rec in mems_raw:
            pastron_stack=rec[6]
            # 4 obs in array

            # oldest is 0
            p0=pastron_stack[0]
            p1=pastron_stack[1]

            # ignore this memory if the past has blanks?
            # decided not to.
            #if np.count_nonzero( p1 )>0.0:

            x_fuse = np.concatenate([p0,p1], axis=2)
            x_fused.append(x_fuse)

            # newest is 3
            f0=self.get_futron_layers_3d( pastron_stack[2] )
            f1=self.get_futron_layers_3d( pastron_stack[3] )
            y_fuse = np.concatenate([f0,f1], axis=2)
            y_fused.append(y_fuse)

        return x_fused, y_fused



    def fetch_batch__2step(self,batch_size=32):
        # fetch samples
        mems_raw = self.env_mem.sample(batch_size)
        if not mems_raw: #print("no memories");
            return None, None

        # which parts of the memories are we fetching?
        mems = [(rec[0],rec[2]) for rec in mems_raw]
        if mems==[]:
            #print("no memories");
            return None, None

        if False:
            self._view_mems(mems)

        mems_stack_in, mems_stack_out  = self.mems_to_np_pair(mems)
        #print( mems_stack_in.shape, mems_stack_out.shape)
        return mems_stack_in, mems_stack_out


    def train_step(self,eval_only=False):
        import numpy
        import random

        #print(self.model.model.summary())

        if eval_only:
            x_all, y_all = self.fetch_batch__2p4f(batch_size=1024)
            x_train, x_test, y_train, y_test = sklearn.model_selection.train_test_split(x_all, y_all, )
        else:
            print("TRAINUP")
            for iter in range(0,50):



                print ('*** Fetching Itern ',iter)
                x_all, y_all = self.fetch_batch__2p4f(batch_size=20*256)
                print('fetched recs:',len(x_all))



                stats_help._print_object_info('x_all',x_all)
                stats_help._print_object_info('y_all',x_all)

                x_all = np_tumbler_all_tensor2tensor(x_all,axes=(1,2,), concat_axis=0, flip_axis=2)
                y_all = np_tumbler_all_tensor2tensor(y_all,axes=(1,2,), concat_axis=0, flip_axis=2)

                print('tumbled recs:',len(x_all))
                # notice we are not keeping ANY samples out of training.
                # so we dont have proper validation, no protection from overfitting.
                x_train, x_test, y_train, y_test = sklearn.model_selection.train_test_split(x_all, y_all,)
                # kn.create_model()
                # kn.compile()

                print(' ----- EVAL ------ ')
                for i in range(0,40):
                    self.sample_predict(x_test,y_test)


                print(' ----- FIT ------ ')
                self.model.fit(x_train, y_train, x_test, y_test, )
                self.model.eval(x_test, y_test)

                if iter%10==0:
                    print("SAVING")
                    self.model.save()

            print("SAVING")
            self.model.save()


    def sample_predict(self,x_test,y_test):
        # randomly look to try to find one record, that has some bombs/flames
        z=None
        tries=0
        while z is None:
            ind = random.randint(0, len(x_test)-1)
            if np.sum( y_test[ind] ) or tries>10:
                z = np.expand_dims(x_test[ind], 0)
                zy = np.expand_dims(y_test[ind], 0)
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


        print('Before0')
        obs_transformer._inspect_layered_obs(z,[8,9],small=False,dim=4)             # flame+bomb past 0
        print('Before1')
        obs_transformer._inspect_layered_obs(z,[8,9],offset=20,small=False,dim=4)   # flame+bomb past 1

        print('After0 - True')
        obs_transformer._inspect_layered_obs(zy,[0,1,2,3],small=False,dim=4,layer_kind='futron24') # flame,bomb,tick,power for futron22

        print('After -Futron predicted')
        obs_transformer._inspect_layered_obs(ypred,[0,1,2,3],small=False,dim=4,layer_kind='futron24')

        '''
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
        '''


'''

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
            x.append(m[0]) #np.concatenate(m[0], axis=3))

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

'''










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


# Pastron: simple enough, implemented directly in memtron
# Futron: more complexity, made an class for it
# Remeberator: tbd


PASTRON = True
PAST_STORE_LEN = 15  # how long an obs history to store in memory store? can be longer
PAST_OUT_LEN = 2    # how long an obs history to output from memtron (input to other models)? can be shorter.
REMEMBERATOR = False
FUTRON = True
FUTRON_PREDICT = True

from gym import spaces


# Pastron 
import requests
from pommerman import pomsettings

_futron_host = '0.0.0.0'
_futron_port = 7878

from zmq_lib import *

# make an env
class Memtron():
    example_obs = None

    pastron_stack_store = None    # Pastron stack as arrays.  Stores up to PAST_STORE_LEN items.
    pastron_np_out = None       # numpy version of currentpastron stack

    pastron_prev_stack_store=None # last iteration's pastron stack
    pastron_prev_np_out=None    # last iteration's pastron stack as single np array

    enable_futron=True

    def __init__(self, obs_in_shape, enable_futron=True, futron_is_remote=True, futron_storage_key='futron_storage',futron_model_path='futron_model_01.keras'):
        '''
        self.action_space = self.inner_env.action_space
        #self.observation_space = self.inner_env.observation_space
        self.observation_space = spaces.Box(0,1,[11,11,26] ) # hack
        self.reward_range = self.inner_env.reward_range
        self.metadata = self.inner_env.metadata
        '''
        self.obs_in_shape = obs_in_shape
        self.enable_futron = enable_futron

        print( '     --------------------------------------------------')
        print('')
        print( '     (-(-_(-_-)_-)-)      memtron     (-(-_(-_-)_-)-)  ')
        print('')
        print( '        f u t r o n ',self.enable_futron )
        print( '     --------------------------------------------------')

        if PASTRON:
            self._reset_pastron()

        if REMEMBERATOR:
            self.rememberator = Rememberator(self.obs_in_shape)
        if FUTRON and self.enable_futron:
            input_shapes = [(obs_in_shape[0], obs_in_shape[1], obs_in_shape[2]*PAST_OUT_LEN,), ]
            # we dont ALWAYS need to build it in, we use remote call instead
            self.futron_is_remote=futron_is_remote
            if futron_is_remote:
                self.futron_remote = FutronRemote()
            else:
                self.futron = Futron(input_shapes,futron_storage_key,model_path=futron_model_path)


    def _memerate(self, obs):
        if REMEMBERATOR:
            # self._fullboard_permamem.remember(obs)  #
            # at first: just add the rigids.
            self.rememberator.store(obs)

        stack = []

        # add to recent memory stack
        if PASTRON:
            self.pastron_prev_stack_store = copy.deepcopy(self.pastron_stack_store)
            self.pastron_prev_np_out = copy.deepcopy(self.pastron_np_out)

            DBG_MEM=False
            if DBG_MEM:
                print(' self.pastron_stack_store BEFORE')
                for idx,s in enumerate(self.pastron_stack_store):
                    print(idx)
                    obs_transformer._inspect_layered_obs(s,[19])

            self.pastron_stack_store.append(obs)

            if DBG_MEM:
                print(' self.pastron_stack_store MODDLE')
                for idx,s in enumerate(self.pastron_stack_store):
                    print(idx)
                    obs_transformer._inspect_layered_obs(s,[19])


            if len(self.pastron_stack_store)>PAST_STORE_LEN:
                self.pastron_stack_store.pop(0)

            if DBG_MEM:
                print(' self.pastron_stack_store AFTER')
                for idx,s in enumerate(self.pastron_stack_store):
                    print(idx)
                    obs_transformer._inspect_layered_obs(s,[19])

            # limit np output to PAST_OUT_LEN
            self.pastron_np_out = obs_arraystack_fuse(self.pastron_stack_store[-1*PAST_OUT_LEN:])
            stack.append( self.pastron_np_out )

        else:
            stack.append(self.obs)


        if REMEMBERATOR:
            stack.append(self.rememberator.get())


        if FUTRON and FUTRON_PREDICT:
            if self.enable_futron:
                # futron inputs: rememberator
                futron_stacked_obs = obs_arraystack_fuse(stack)
                if self.futron_is_remote:
                    future = self.futron_remote.predict(futron_stacked_obs)
                else:
                    future = self.futron.predict(futron_stacked_obs)

                DEBUG_FUTRON_PREDICT = False
                if DEBUG_FUTRON_PREDICT:
                    stats_help._print_object_info('futron',future)
                    obs_transformer._inspect_layered_obs(future,dim=4,layer_kind='futron22',small=False)
            else:
                future = np.zeros( (11,11,4) ) # self.futron_remote.predict(futron_stacked_obs) # random matrix between 0-1

            stack.append(future)


        stacked_obs = obs_arraystack_fuse(stack)
        return stacked_obs



    def _reset_pastron(self):
        if PASTRON:
            #print("RESET PASTRON")
            #import traceback
            #traceback.print_stack()

            self.pastron_stack_store = [np.zeros(self.obs_in_shape) for i in range(0, PAST_STORE_LEN)]
            self.pastron_np_out = obs_arraystack_fuse(self.pastron_stack_store[0:PAST_OUT_LEN])

            self.pastron_prev_stack_store = copy.deepcopy(self.pastron_stack_store)
            self.pastron_prev_np_out = copy.deepcopy(self.pastron_np_out)


    def _episode_reset(self):
        self._reset_pastron()

        if REMEMBERATOR:
            self.rememberator.reset(self.obs_in_shape)

        #if FUTRON:
        #    sample = self.futron.fetch_batch()[0]


    def _remember_transition(self,action,obs,r,done):
        import multiprocessing
        import os

        nm = multiprocessing.current_process().name
        pid = os.getpid()
        #print('Remember from process:',nm,'PID:',pid,'memtron:',self)
        if FUTRON:
            global_obs=None
            agent_obs_raw=None
            if 'global_obs_raw' in pomsettings.dirty_stash:
                global_obs=pomsettings.dirty_stash['global_obs_raw']
            if 'agent_obs_raw' in pomsettings.dirty_stash:
                agent_obs_raw=pomsettings.dirty_stash['agent_obs_raw']

            for k in ['position','blast_strength','can_kick','teammate','ammo','enemies','step_count']:
                global_obs[k]=agent_obs_raw[k]

            ot = obs_transformer.ObsTransformer()
            global_obs_layered = ot.featurize_partial(global_obs)

            #TODO: Fix this...
            if not self.futron_is_remote:
                self.futron.env_mem.store( self.pastron_prev_np_out,  #0
             action, #1
             obs,    #2
             r,      #3
             done,   #4
             global_obs_layered['allboards'], #5
             self.pastron_prev_stack_store,   #6
             agent_obs_raw['step_count'])     #7
            #
            # what do we really want to store from past?


from stable_baselines.common.vec_env.base_vec_env import VecEnv, VecEnvWrapper
from stable_baselines.common.vec_env.subproc_vec_env import SubprocVecEnv



class MemtronEnv(Memtron):
    action_space=None
    inner_env=None
    observation_space=None
    reward_range=None
    metadata=None

    def __init__(self, inner_env, obs_in_shape=None, enable_futron=True,futron_model_path='futron_model_01.keras'):
        super().__init__( obs_in_shape, enable_futron=enable_futron,futron_model_path=futron_model_path )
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

        pastron_layers = input_shape_tuple[2] * PAST_OUT_LEN
        output_layers += pastron_layers

        if FUTRON_PREDICT:
            output_layers += 4 #self.futron.layer_count

        return output_layers


    def reset(self):
        self._episode_reset()
        obs = self.inner_env.reset()
        return self._memerate(obs)


    def step(self, action):
        agent_obs,  agent_reward, terminal, info = self.inner_env.step(action)

        if False:
            stats_help._print_object_info('agent_obs',agent_obs)
            stats_help._print_object_info('agent_reward',agent_reward)
            stats_help._print_object_info('terminal',terminal)
            stats_help._print_object_info('info',info)

        # agent_obs is not featurized..

        # also store this transition
        self._remember_transition( action, agent_obs, agent_reward, terminal )

        # agent_obs is not layerized yet. it must be.
        # agent_obs should come in layerized?
        # the layerization strategy is a separate decision.

        mem_obs =  self._memerate(agent_obs)

        if terminal: self._episode_reset()

        return mem_obs, agent_reward, terminal, info





'''
Transform board tensor to a centerized tensor
'''

class Centron():
    def __init__(self):
        print( '     = = = = = = = = = = = = = = = = = = = = = = = = = = = ')
        print( '        C  E  N  T  R  O  N   ')
        print( '     = = = = = = = = = = = = = = = = = = = = = = = = = = = ')



    def center_layer(self, layer, x, y,padval=-0.05):
        board_size, viewsize = 11, 5
        #padval = 1  # padval 1 = rigid
        #  this doesnt work?: int(constants.Item.Rigid)  # Rigid

        # padding stuck to top and bottom
        short_rowpad = np.full((viewsize, board_size), padval)

        # padding stuck to sides
        long_colpad = np.full((board_size + viewsize * 2, viewsize), padval)

        row_padded = np.concatenate((short_rowpad, layer, short_rowpad), axis=0)
        all_padded = np.concatenate((long_colpad, row_padded, long_colpad), axis=1)

        xstart = viewsize + x - viewsize
        xend = viewsize + x + viewsize + 1
        ystart = viewsize + y - viewsize
        yend = viewsize + y + viewsize + 1

        # print(xstart,xend,ystart,yend)
        part_board = all_padded[xstart:xend, ystart:yend]
        return part_board


    def find_center(self,obs): #,fullboard, board_size, viewsize, x, y,padval=1):
        #stats_help._print_object_info('obs',obs)
        last_block_start = 20 * (( obs.shape[2] // 20)-1)

        self_layer = obs[:,:,1+last_block_start] # present moment is 20 up
        #print(self_layer)
        indexes = np.where(self_layer == 1.0)
        x=indexes[0][0]
        y=indexes[1][0]
        #print(x,y)
        #obs_transformer._inspect_layered_obs(obs)
        return x,y

    def center(self, obs):
        x,y=self.find_center(obs)
        shp=obs.shape

        cent_layers_ar = []
        for lay in range(0,shp[2]):
            layer = obs[:,:,lay]
            cent_layer = self.center_layer(layer,x,y)
            cent_layer = np.expand_dims(cent_layer, axis=2)
            cent_layers_ar.append(cent_layer)

        cent_all= np.concatenate(cent_layers_ar,axis=2)

        #past
        #obs_transformer._inspect_layered_obs(cent_all,layer=1,offset=0,dim=3,small=False,layer_kind='agent')

        # present
        #obs_transformer._inspect_layered_obs(cent_all,layer=1,offset=20,dim=3,small=False,layer_kind='agent')

        #future
        #obs_transformer._inspect_layered_obs(cent_all,layer=[0,1,2,3],offset=40,dim=3,small=False,layer_kind='futron22')

        BLOCKING_DEBUG=False # horrible in train mode.  use in eval_rand
        if BLOCKING_DEBUG:
            input('Enter your input:')

        # add coordconv layer
        xx,yy = stats_help.coordconv(obs[:,:,0],)
        last_block_start = 20 * (( obs.shape[2] // 20)-1)

        cent_all[:,:,15+last_block_start] = xx
        cent_all[:,:,16+last_block_start] = yy

        return cent_all









class CentronEnv(Centron):
    action_space=None
    inner_env=None
    observation_space=None
    reward_range=None
    metadata=None

    def __init__(self, inner_env, ):
        super().__init__()
        self.inner_env = inner_env

        if hasattr(self.inner_env,'num_envs'):
            self.num_envs = self.inner_env.num_envs
        else:
            self.num_envs = 1

        env_ref = self.inner_env_ref()
        self.action_space = env_ref.action_space

        #self.observation_space = self.inner_env.observation_space
        shape_tuple = env_ref.observation_space.shape
        self.observation_space = spaces.Box(0,1,[shape_tuple[0],shape_tuple[1],shape_tuple[2]]  ) # hack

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


    def center_layer(self, layer, x, y,padval=-0.05):
        board_size, viewsize = 11, 5
        #padval = 1  # padval 1 = rigid
        #  this doesnt work?: int(constants.Item.Rigid)  # Rigid

        # padding stuck to top and bottom
        short_rowpad = np.full((viewsize, board_size), padval)

        # padding stuck to sides
        long_colpad = np.full((board_size + viewsize * 2, viewsize), padval)

        row_padded = np.concatenate((short_rowpad, layer, short_rowpad), axis=0)
        all_padded = np.concatenate((long_colpad, row_padded, long_colpad), axis=1)

        xstart = viewsize + x - viewsize
        xend = viewsize + x + viewsize + 1
        ystart = viewsize + y - viewsize
        yend = viewsize + y + viewsize + 1

        # print(xstart,xend,ystart,yend)
        part_board = all_padded[xstart:xend, ystart:yend]
        return part_board


    def find_center(self,obs): #,fullboard, board_size, viewsize, x, y,padval=1):
        #stats_help._print_object_info('obs',obs)

        last_block_start = 20 * (( obs.shape[2] // 20)-1)
        self_layer = obs[:,:,1+last_block_start] # present moment is 20 up
        #print(self_layer)
        indexes = np.where(self_layer == 1.0)
        x=indexes[0][0]
        y=indexes[1][0]
        #print(x,y)
        #obs_transformer._inspect_layered_obs(obs)
        return x,y

    def center(self, obs):
        x,y=self.find_center(obs)
        shp=obs.shape

        cent_layers_ar = []
        for lay in range(0,shp[2]):
            layer = obs[:,:,lay]
            cent_layer = self.center_layer(layer,x,y)
            cent_layer = np.expand_dims(cent_layer, axis=2)
            cent_layers_ar.append(cent_layer)

        cent_all= np.concatenate(cent_layers_ar,axis=2)

        #past
        #obs_transformer._inspect_layered_obs(cent_all,layer=1,offset=0,dim=3,small=False,layer_kind='agent')

        # present
        #obs_transformer._inspect_layered_obs(cent_all,layer=1,offset=20,dim=3,small=False,layer_kind='agent')

        #future
        #obs_transformer._inspect_layered_obs(cent_all,layer=[0,1,2,3],offset=40,dim=3,small=False,layer_kind='futron22')

        BLOCKING_DEBUG=False # horrible in train mode.  use in eval_rand
        if BLOCKING_DEBUG:
            input('Enter your input:')

        # add coordconv layer
        xx,yy = stats_help.coordconv(obs[:,:,0],)
        last_block_start = 20 * (( obs.shape[2] // 20)-1)
        cent_all[:,:,15+last_block_start] = xx
        cent_all[:,:,16+last_block_start] = yy

        return cent_all


    def reset(self):
        agent_obs = self.inner_env.reset()
        center_obs = self.center(agent_obs)
        return center_obs


    def step(self, action):
        agent_obs,  agent_reward, terminal, info = self.inner_env.step(action)

        center_obs = self.center(agent_obs)

        if False:
            stats_help._print_object_info('agent_obs',agent_obs)
            stats_help._print_object_info('agent_reward',agent_reward)
            stats_help._print_object_info('terminal',terminal)
            stats_help._print_object_info('info',info)

        return center_obs, agent_reward, terminal, info













import sys

from pommerman import obs_transformer

'''This is the basic docker agent runner'''
import abc
import logging
import json
from flask import Flask, jsonify, request

LOGGER = logging.getLogger(__name__)


class FutronPredictionServerWorker(PredictionServerWorker):

    def init(self):
        example_obs = obs_transformer.ObsTransformer.load_obs()
        example_obs = obs_transformer.ObsTransformer.obs_preproc_strategy(example_obs, strat='board_3d')
        obs_shape = example_obs.shape
        print(obs_shape)
        self.futron = Futron(obs_shape)

    def work(self):
        observation = zmq_recv_array(self.worker_socket, read_ident=True, copy=False)
        prediction = self.futron.predict(observation)
        zmq_send_array(self.worker_socket, prediction, send_ident='server', copy=False)


class FutronPredictionServerTask(PredictionServerTask):

    def get_worker(self,context):
        return FutronPredictionServerWorker(context)







import time
import threading
import zmq
import sys

def futron_worker_routine(worker_url, futron_model_path, context=None):

    example_obs = obs_transformer.ObsTransformer.load_obs()
    example_obs = obs_transformer.ObsTransformer.obs_preproc_strategy(example_obs, strat='board_3d')
    obs_shape = example_obs.shape
    futron = Futron(obs_shape, futron_storage_key=futron_model_path)

    """Worker routine"""
    context = context or zmq.Context.instance()
    # Socket to talk to dispatcher
    socket = context.socket(zmq.REP)
    socket.connect(worker_url)

    pid = os.getpid()
    c=0
    while True:

        #print('RCV WAIT server pid',pid)
        observation = zmq_recv_array(socket, )
        #print('RCVd server pid',pid)
        t_start = time.time()

        prediction = futron.predict(observation)

        t_end = time.time()
        print('Futron pred time', (t_end - t_start)*1000.0 )

        #stats_help._print_object_info('prediction',prediction)
        #obs_transformer._inspect_layered_obs(prediction,dim=4,layer_kind='futron',small=False)

        #print('SENDING server pid',pid)
        zmq_send_array(socket, prediction, )
        c+=1
        if c%100==0:
            print('.', end='')
        if c%1000==0:
            sys.stdout.flush()

        #print('SENT server pid',pid)


def futron_server( port=5555):
    """Server routine"""

    url_worker = "inproc://workers"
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

    # Launch pool of worker threads
    futron_model_path = "futron_model_01.keras"
    threadcount=1
    # increasing this causes problems, not sure why:
    #
    # Load keras model: FAIL futron_model_01.keras
    # pop from empty list pop from empty list
    #

    print(str(threadcount)+' threads')
    for i in range(threadcount):
        thread = threading.Thread(target=futron_worker_routine,  args=(url_worker,futron_model_path))
        thread.start()
    #time.sleep(4)

    try:
        zmq.proxy(clients, workers)
    except:
        # We never get here but clean up anyhow
        clients.close()
        workers.close()
        context.term()


