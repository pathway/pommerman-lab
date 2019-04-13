from . import BaseAgent
from .agentlibs import *

REDIS = False
if REDIS:
    from .. import redislib
from .. import characters
from gym import spaces
import numpy as np
from pommerman import constants
from pommerman import pomsettings
from pommerman import utility
import os
from tensorforce.execution import Runner
import tensorforce

import pommerman.obs_transformer

import gym
import stable_baselines
from stable_baselines.common.vec_env import DummyVecEnv, SubprocVecEnv
from stable_baselines import A2C, PPO2
from stable_baselines.common.policies import ActorCriticPolicy, FeedForwardPolicy, LstmPolicy  #, FeedForwardPolicy3
from stable_baselines.a2c.utils import conv, linear, conv_to_fc, batch_to_seq, seq_to_batch, lstm

import tensorflow as tf
import time
from stable_baselines.bench import Monitor

from ..agents import simple_agent


ENABLE_MEMTRON=True




import tensorflow as tf
slim = tf.contrib.slim


def cnn1( net ):
    net = slim.conv2d(net, 32, [3, 3], stride=1, padding="VALID")
    net = slim.conv2d(net, 32, [3, 3], stride=1, padding="VALID")
    return net


def cnn2( net ):
    net = slim.conv2d(net, 32, [5, 5], stride=1, padding="VALID")
    net = slim.conv2d(net, 32, [5, 5], stride=1, padding="VALID")
    net = slim.conv2d(net, 32, [3, 3], stride=1, padding="VALID")
    return net


def cnn_10( net ):
    net = slim.conv2d(net, 32, [5, 5], stride=1, padding="SAME")
    net = slim.conv2d(net, 32, [5, 5], stride=1, padding="SAME")
    net = slim.conv2d(net, 32, [3, 3], stride=1, padding="SAME")
    return net



class FeedForwardPolicy3(FeedForwardPolicy):
    __module__ = None
    def __init__(self, sess, ob_space, ac_space, n_env, n_steps, n_batch, reuse=False, layers=None, **kwargs):

        super(FeedForwardPolicy, self).__init__(sess, ob_space, ac_space, n_env, n_steps, n_batch, n_lstm=0,
                                                reuse=reuse, scale=True)
        with tf.variable_scope("model", reuse=reuse):
            activ = tf.nn.relu
            #processed_x = tf.layers.flatten(self.processed_x)
            #net_inputs = tf.transpose(self.processed_x, (0, 1, 2, 3), name="BCHW_to_BHWC")
            #net_inputs = tf.transpose(self.processed_x, (0, 2, 3, 1), name="BCHW_to_BHWC")
            net_inputs = tf.transpose(self.processed_x, (0, 1, 2, 3), name="BCHW_to_BHWC")
            net = net_inputs
            #net = slim.conv2d(net, 7,  [ 1, 1], stride=1, padding="SAME")
            #net = slim.conv2d(net, 12, [ 5, 5], stride=1, padding="SAME")
            #net = slim.conv2d(net, 1,  [ 5, 5], stride=1, padding="SAME")
            #net = tf.concat( [net_inputs , net],3 )
            net = cnn1( net )

            net = slim.flatten(net)
            net_torso = slim.fully_connected( net, 1000, activation_fn=tf.nn.relu)

            pi_latent = slim.fully_connected(net_torso, 64, activation_fn=tf.nn.relu)
            vf_latent = slim.fully_connected(net_torso, 64, activation_fn=tf.nn.relu)

            value_fn = linear(vf_latent, 'vf', 1)

            self.proba_distribution, self.policy, self.q_value = \
                self.pdtype.proba_distribution_from_latent(pi_latent, vf_latent, init_scale=0.01)

        self.value_fn = value_fn
        self.initial_state = None
        self._setup_init()




class FeedForwardPolicy10(FeedForwardPolicy):
    __module__ = None
    def __init__(self, sess, ob_space, ac_space, n_env, n_steps, n_batch, reuse=False, layers=None, **kwargs):

        super(FeedForwardPolicy, self).__init__(sess, ob_space, ac_space, n_env, n_steps, n_batch, n_lstm=0,
                                                reuse=reuse, scale=True)
        with tf.variable_scope("model", reuse=reuse):
            activ = tf.nn.relu
            #processed_x = tf.layers.flatten(self.processed_x)
            #net_inputs = tf.transpose(self.processed_x, (0, 1, 2, 3), name="BCHW_to_BHWC")
            #net_inputs = tf.transpose(self.processed_x, (0, 2, 3, 1), name="BCHW_to_BHWC")
            net_inputs = tf.transpose(self.processed_x, (0, 1, 2, 3), name="BCHW_to_BHWC")

            net = net_inputs
            #net = slim.conv2d(net, 7,  [ 1, 1], stride=1, padding="SAME")
            #net = slim.conv2d(net, 12, [ 5, 5], stride=1, padding="SAME")
            #net = slim.conv2d(net, 1,  [ 5, 5], stride=1, padding="SAME")
            #net = tf.concat( [net_inputs , net],3 )
            net = cnn_10( net )

            net = slim.flatten(net)
            net_torso = slim.fully_connected( net, 1000, activation_fn=tf.nn.relu)

            pi_latent = slim.fully_connected(net_torso, 64, activation_fn=tf.nn.relu)
            vf_latent = slim.fully_connected(net_torso, 64, activation_fn=tf.nn.relu)

            value_fn = linear(vf_latent, 'vf', 1)

            self.proba_distribution, self.policy, self.q_value = \
                self.pdtype.proba_distribution_from_latent(pi_latent, vf_latent, init_scale=0.01)

        self.value_fn = value_fn
        self.initial_state = None
        self._setup_init()









class FeedForwardPolicy20(FeedForwardPolicy):
    __module__ = None
    def __init__(self, sess, ob_space, ac_space, n_env, n_steps, n_batch, reuse=False, layers=None, **kwargs):

        super(FeedForwardPolicy, self).__init__(sess, ob_space, ac_space, n_env, n_steps, n_batch, n_lstm=0,
                                                reuse=reuse, scale=True)
        with tf.variable_scope("model", reuse=reuse):
            activ = tf.nn.relu
            #processed_x = tf.layers.flatten(self.processed_x)
            #net_inputs = tf.transpose(self.processed_x, (0, 1, 2, 3), name="BCHW_to_BHWC")
            #net_inputs = tf.transpose(self.processed_x, (0, 2, 3, 1), name="BCHW_to_BHWC")
            net_inputs = tf.transpose(self.processed_x, (0, 1, 2, 3), name="BCHW_to_BHWC")

            net = net_inputs
            #net = slim.conv2d(net, 7,  [ 1, 1], stride=1, padding="SAME")
            #net = slim.conv2d(net, 12, [ 5, 5], stride=1, padding="SAME")
            #net = slim.conv2d(net, 1,  [ 5, 5], stride=1, padding="SAME")
            #net = tf.concat( [net_inputs , net],3 )
            net = slim.conv2d(net, 32, [3, 3], stride=1, padding="VALID") # 9 wide
            net = slim.conv2d(net, 32, [3, 3], stride=1, padding="VALID") # 7 wide

            net = slim.conv2d(net, 32, [3, 3], stride=1, padding="VALID") # 5 wide ## added this recent

            net = slim.flatten(net)
            net_torso = slim.fully_connected( net, 1000, activation_fn=tf.nn.relu)

            pi_latent = slim.fully_connected(net_torso, 64, activation_fn=tf.nn.relu)
            vf_latent = slim.fully_connected(net_torso, 64, activation_fn=tf.nn.relu)

            value_fn = linear(vf_latent, 'vf', 1)

            self.proba_distribution, self.policy, self.q_value = \
                self.pdtype.proba_distribution_from_latent(pi_latent, vf_latent, init_scale=0.01)

        self.value_fn = value_fn
        self.initial_state = None
        self._setup_init()





def cnn_layer_nice( net, layers, sz, drop=True, stride=1 ):
    #weights_regularizer = slim.l2_regularizer(0.001)
    net = slim.conv2d(net, layers, sz, stride=stride, padding="VALID", activation_fn=tf.nn.leaky_relu )
    net = slim.batch_norm(net)
    if drop:
        net = slim.dropout(net,0.5)
    return net


class FeedForwardPolicy30(FeedForwardPolicy):
    __module__ = None
    def __init__(self, sess, ob_space, ac_space, n_env, n_steps, n_batch, reuse=False, layers=None, **kwargs):

        super(FeedForwardPolicy, self).__init__(sess, ob_space, ac_space, n_env, n_steps, n_batch, n_lstm=0,
                                                reuse=reuse, scale=True)
        with tf.variable_scope("model", reuse=reuse):
            net_inputs = tf.transpose(self.processed_x, (0, 1, 2, 3), name="BCHW_to_BHWC")

            net = net_inputs
            net = cnn_layer_nice(net, 24, [1,1], drop=False ) # 11 wide
            net = cnn_layer_nice(net, 24, [3,3] ) # 9
            net = cnn_layer_nice(net, 24, [3,3] ) # 7
            net = cnn_layer_nice(net, 24, [3,3] ) # 5

            # artitrarily call this the "up" direction
            geo_cube  = cnn_layer_nice(net, 24, [3,3] ) # 3x3

            head_type='SIMPLE_HEAD'
            if head_type=='SIMPLE_HEAD':
                net = slim.flatten(net) # this should be geocube?
                net_torso = slim.fully_connected(net, 1000, activation_fn=tf.nn.relu)

                pi_latent = slim.fully_connected(net_torso, 64, activation_fn=tf.nn.relu)
                vf_latent = slim.fully_connected(net_torso, 64, activation_fn=tf.nn.relu)

                value_fn = linear(vf_latent, 'vf', 1)

                self.proba_distribution, self.policy, self.q_value = \
                    self.pdtype.proba_distribution_from_latent(pi_latent, vf_latent, init_scale=0.01)

                # but we know that some actions are not possible now.
                # so mask them.
                #
                # 1) if wall/wood is say above, up is not valid
                # 2) if no bombs, then bomb is not valid
                # 3) flame is up, up is not valid
                # 4) flame is here, stop is not valid
                #
                # we need to:
                # construct a vector from the raw inputs net_inputs
                # multiply that vector with self.proba_distribution
                #
                # will this work?  How to handle self.policy, self.q_values?
                #

            else:
                # now we have all the rotations, how to combine them
                #pokey = cnn_layer_nice(geo_cube, 128, [3,3] ) # 1

                up_cube = geo_cube  # 3x3
                rt_cube = tf.image.rot90( geo_cube, k=1 )
                dn_cube = tf.image.rot90( geo_cube, k=2 )
                lf_cube = tf.image.rot90( geo_cube, k=3 )

                direction_neutral = tf.add_n( [up_cube, rt_cube, dn_cube, lf_cube] )
                direction_neutral_vect = slim.flatten( direction_neutral )

                stop_policy = slim.fully_connected( direction_neutral_vect, 1 )
                bomb_policy = slim.fully_connected( direction_neutral_vect, 1 )

                stop_q = slim.fully_connected( direction_neutral_vect, 1 )
                bomb_q = slim.fully_connected( direction_neutral_vect, 1 )

                up_vect = slim.flatten( up_cube )
                dn_vect = slim.flatten( dn_cube )
                rt_vect = slim.flatten( rt_cube )
                lf_vect = slim.flatten( lf_cube )

                dir_policy = tf.layers.Dense(1, name="dir_policy_dense")
                dir_q = tf.layers.Dense(1, name="dir_q")

                up_policy = dir_policy( up_vect)
                dn_policy = dir_policy( dn_vect)
                lf_policy = dir_policy( lf_vect)
                rt_policy = dir_policy( rt_vect)

                up_q = dir_q( up_vect)
                dn_q = dir_q( dn_vect)
                lf_q = dir_q( lf_vect)
                rt_q = dir_q( rt_vect)


                full_policy = tf.concat( [stop_policy,up_policy, dn_policy, lf_policy, rt_policy, bomb_policy  ],axis=1 )
                full_q = tf.concat( [stop_q,up_q, dn_q, lf_q, rt_q, bomb_q ], axis=1 )

                # must be len 6
                pi_latent = full_policy

                # must be len 6
                vf_latent = full_q # used for q values
                value_fn = linear(vf_latent, 'vf', 1)

                self.proba_distribution, self.policy, self.q_value = \
                    self.pdtype.proba_distribution_from_latent(pi_latent, vf_latent, init_scale=0.01)
                    # CategoricalProbabilityDistributionType

            def model_summary():
                model_vars = tf.trainable_variables()
                slim.model_analyzer.analyze_vars(model_vars, print_info=True)

            if False: model_summary()

        self.value_fn = value_fn
        self.initial_state = None
        self._setup_init()











class FeedForwardPolicy40(FeedForwardPolicy):
    __module__ = None
    def __init__(self, sess, ob_space, ac_space, n_env, n_steps, n_batch, reuse=False, layers=None, **kwargs):

        super(FeedForwardPolicy, self).__init__(sess, ob_space, ac_space, n_env, n_steps, n_batch, n_lstm=0,
                                                reuse=reuse, scale=True)
        with tf.variable_scope("model", reuse=reuse):
            net_inputs = tf.transpose(self.processed_x, (0, 1, 2, 3), name="BCHW_to_BHWC")

            net = net_inputs
            net = cnn_layer_nice(net, 24, [1,1], drop=False ) # 11 wide
            net = cnn_layer_nice(net, 24, [3,3] ) # 9
            net = cnn_layer_nice(net, 24, [5,5], stride=2 ) # 3x3

            pokey = cnn_layer_nice(net, 128, [3,3] ) # 1

            net = slim.flatten(pokey)

            net_torso = slim.fully_connected(net, 1000, activation_fn=tf.nn.relu)

            pi_latent = slim.fully_connected(net_torso, 64, activation_fn=tf.nn.relu)
            vf_latent = slim.fully_connected(net_torso, 64, activation_fn=tf.nn.relu)

            value_fn = linear(vf_latent, 'vf', 1)

            self.proba_distribution, self.policy, self.q_value = \
                self.pdtype.proba_distribution_from_latent(pi_latent, vf_latent, init_scale=0.01)

            # but we know that some actions are not possible now.
            # so mask them.
            #
            # 1) if wall/wood is say above, up is not valid
            # 2) if no bombs, then bomb is not valid
            # 3) flame is up, up is not valid
            # 4) flame is here, stop is not valid
            #
            # we need to:
            # construct a vector from the raw inputs net_inputs
            # multiply that vector with self.proba_distribution
            #
            # will this work?  How to handle self.policy, self.q_values?
            #

            def model_summary():
                model_vars = tf.trainable_variables()
                slim.model_analyzer.analyze_vars(model_vars, print_info=True)

            if 1: model_summary()

        self.value_fn = value_fn
        self.initial_state = None
        self._setup_init()








class FeedForwardPolicy4(FeedForwardPolicy):
    __module__ = None
    def __init__(self, sess, ob_space, ac_space, n_env, n_steps, n_batch, reuse=False, layers=None, **kwargs):

        super(FeedForwardPolicy, self).__init__(sess, ob_space, ac_space, n_env, n_steps, n_batch, n_lstm=0,
                                                reuse=reuse, scale=True)
        with tf.variable_scope("model", reuse=reuse):
            activ = tf.nn.relu
            #processed_x = tf.layers.flatten(self.processed_x)
            #net_inputs = tf.transpose(self.processed_x, (0, 1, 2, 3), name="BCHW_to_BHWC")
            #net_inputs = tf.transpose(self.processed_x, (0, 2, 3, 1), name="BCHW_to_BHWC")

            net_inputs = tf.transpose(self.processed_x, (0, 1, 2, 3), name="BCHW_to_BHWC")
            #net_inputs = self.processed_x

            net = net_inputs
            #net = slim.conv2d(net, 7,  [ 1, 1], stride=1, padding="SAME")
            #net = slim.conv2d(net, 12, [ 5, 5], stride=1, padding="SAME")
            #net = slim.conv2d(net, 1,  [ 5, 5], stride=1, padding="SAME")
            #net = tf.concat( [net_inputs , net],3 )
            net = cnn2( net )

            net = slim.flatten(net)
            net_torso = slim.fully_connected( net, 1000, activation_fn=tf.nn.relu)

            pi_latent = slim.fully_connected(net_torso, 64, activation_fn=tf.nn.relu)
            vf_latent = slim.fully_connected(net_torso, 64, activation_fn=tf.nn.relu)

            value_fn = linear(vf_latent, 'vf', 1)

            self.proba_distribution, self.policy, self.q_value = \
                self.pdtype.proba_distribution_from_latent(pi_latent, vf_latent, init_scale=0.01)

        self.value_fn = value_fn
        self.initial_state = None
        self._setup_init()




class FeedForwardPolicy5(FeedForwardPolicy):
    __module__ = None
    def __init__(self, sess, ob_space, ac_space, n_env, n_steps, n_batch, reuse=False, layers=None, **kwargs):

        super(FeedForwardPolicy, self).__init__(sess, ob_space, ac_space, n_env, n_steps, n_batch, n_lstm=0,
                                                reuse=reuse, scale=True)
        with tf.variable_scope("model", reuse=reuse):
            activ = tf.nn.relu
            net_inputs = tf.transpose(self.processed_x, (0, 1, 2, 3), name="BCHW_to_BHWC")
            net = net_inputs
            net = slim.conv2d(net, 32, [5, 5], stride=1, padding="VALID")
            net = slim.conv2d(net, 32, [5, 5], stride=1, padding="VALID")
            net = slim.flatten(net)
            net_torso = slim.fully_connected( net, 100, activation_fn=tf.nn.relu)

            pi_latent = slim.fully_connected(net_torso, 32, activation_fn=tf.nn.relu)
            vf_latent = slim.fully_connected(net_torso, 32, activation_fn=tf.nn.relu)
            value_fn = linear(vf_latent, 'vf', 1)

            self.proba_distribution, self.policy, self.q_value = \
                self.pdtype.proba_distribution_from_latent(pi_latent, vf_latent, init_scale=0.01)

        self.value_fn = value_fn
        self.initial_state = None
        self._setup_init()





# Try Coordconv : see https://gist.github.com/gcusso/5d8393bf436e58d38ac84918b65b510d

class RecurPolicy3(LstmPolicy):
    __module__ = None
    """
    Policy object that implements actor critic, using a feed forward neural network.

    :param sess: (TensorFlow session) The current TensorFlow session
    :param ob_space: (Gym Space) The observation space of the environment
    :param ac_space: (Gym Space) The action space of the environment
    :param n_env: (int) The number of environments to run
    :param n_steps: (int) The number of steps to run for each environment
    :param n_batch: (int) The number of batch to run (n_envs * n_steps)
    :param reuse: (bool) If the policy is reusable or not
    :param layers: ([int]) The size of the Neural network for the policy (if None, default to [64, 64])
    :param cnn_extractor: (function (TensorFlow Tensor, ``**kwargs``): (TensorFlow Tensor)) the CNN feature extraction
    :param feature_extraction: (str) The feature extraction type ("cnn" or "mlp")
    :param kwargs: (dict) Extra keyword arguments for the nature CNN feature extraction
    """

    def __init__(self, sess, ob_space, ac_space, n_env, n_steps, n_batch, reuse=False, layers=None, **kwargs):
        super().__init__(sess, ob_space, ac_space, n_env, n_steps, n_batch, n_lstm=1024,
                                                reuse=reuse)

        with tf.variable_scope("model", reuse=reuse):
            activ = tf.nn.relu
            #processed_x = tf.layers.flatten(self.processed_x)

            #net_inputs = tf.transpose(self.processed_x, (0, 1, 2, 3), name="BCHW_to_BHWC")
            #net_inputs = tf.transpose(self.processed_x, (0, 2, 3, 1), name="BCHW_to_BHWC")
            net_inputs = tf.transpose(self.processed_x, (0, 1, 2, 3), name="BCHW_to_BHWC")

            net = net_inputs
            #net = slim.conv2d(net, 7,  [ 1, 1], stride=1, padding="SAME")
            #net = slim.conv2d(net, 12, [ 5, 5], stride=1, padding="SAME")
            #net = slim.conv2d(net, 1,  [ 5, 5], stride=1, padding="SAME")

            #net = tf.concat( [net_inputs , net],3 )

            net = cnn2( net )
            net = slim.flatten(net)

            extracted_features = net

            input_sequence = batch_to_seq(extracted_features, self.n_env, n_steps)
            masks = batch_to_seq(self.masks_ph, self.n_env, n_steps)
            rnn_output, self.snew = lstm(input_sequence, masks, self.states_ph, 'lstm1', n_hidden=n_lstm,
                                         layer_norm=layer_norm)
            rnn_output = seq_to_batch(rnn_output)
            value_fn = linear(rnn_output, 'vf', 1)

            self.proba_distribution, self.policy, self.q_value = \
                self.pdtype.proba_distribution_from_latent(rnn_output, rnn_output)

        self.value_fn = value_fn
        self.initial_state = np.zeros((self.n_env, n_lstm * 2), dtype=np.float32)
        self._setup_init()




class RecurPolicy10(LstmPolicy):
    __module__ = None

    def __init__(self, sess, ob_space, ac_space, n_env, n_steps, n_batch, reuse=False, layers=None, **kwargs):
        super().__init__(sess, ob_space, ac_space, n_env, n_steps, n_batch, n_lstm=1024,
                                                reuse=reuse)

        with tf.variable_scope("model", reuse=reuse):
            activ = tf.nn.relu
            net_inputs = tf.transpose(self.processed_x, (0, 1, 2, 3), name="BCHW_to_BHWC")

            net = net_inputs
            net = cnn_10( net )
            net = slim.flatten(net)

            extracted_features = net

            input_sequence = batch_to_seq(extracted_features, self.n_env, n_steps)
            masks = batch_to_seq(self.masks_ph, self.n_env, n_steps)
            rnn_output, self.snew = lstm(input_sequence, masks, self.states_ph, 'lstm1', n_hidden=n_lstm,
                                         layer_norm=layer_norm)
            rnn_output = seq_to_batch(rnn_output)
            value_fn = linear(rnn_output, 'vf', 1)

            self.proba_distribution, self.policy, self.q_value = \
                self.pdtype.proba_distribution_from_latent(rnn_output, rnn_output)

        self.value_fn = value_fn
        self.initial_state = np.zeros((self.n_env, n_lstm * 2), dtype=np.float32)
        self._setup_init()




class RecurPolicy30(LstmPolicy):
    __module__ = None

    def __init__(self, sess, ob_space, ac_space, n_env, n_steps, n_batch, reuse=False, layers=None, **kwargs):
        super(LstmPolicy, self).__init__(sess, ob_space, ac_space, n_env, n_steps, n_batch, n_lstm=1024,
                                                reuse=reuse)

        with tf.variable_scope("model", reuse=reuse):
            net_inputs = tf.transpose(self.processed_x, (0, 1, 2, 3), name="BCHW_to_BHWC")

            net = net_inputs
            net = cnn_layer_nice(net, 24, [1,1], drop=False ) # 11 wide
            net = cnn_layer_nice(net, 24, [3,3] ) # 9
            net = cnn_layer_nice(net, 24, [5,5], stride=2 ) # 3x3

            pokey = cnn_layer_nice(net, 128, [3,3] ) # 1

            net = slim.flatten(pokey)
            extracted_features = net

            input_sequence = batch_to_seq(extracted_features, self.n_env, n_steps)
            masks = batch_to_seq(self.masks_ph, self.n_env, n_steps)
            n_lstm=1024
            layer_norm=True
            rnn_output, self.snew = lstm(input_sequence, masks, self.states_ph, 'lstm1', n_hidden=n_lstm,
                                         layer_norm=layer_norm)
            rnn_output = seq_to_batch(rnn_output)
            value_fn = linear(rnn_output, 'vf', 1)

            self.proba_distribution, self.policy, self.q_value = \
                self.pdtype.proba_distribution_from_latent(rnn_output, rnn_output)

        self.value_fn = value_fn
        self.initial_state = np.zeros((self.n_env, n_lstm * 2), dtype=np.float32)
        self._setup_init()






import traceback
import sys


import tensorflow as tf
slim = tf.contrib.slim

from tensorforce.contrib.openai_gym import OpenAIGym
from pprint import pprint as pp

from pommerman.scoreboard import scoreboard



#wrapped_env = TransformedEnv(env, visualize=args.render)  # using TransformedEnv, multi-agent env


# want to store: tournament score updates
# design:
# -push to list; consume list
# -who consumes and who pushes?
#     - master consumes, slaves push
#     - run whole prog as normal.
#           - but WITHOUT all WRITING to tensorboard -- need subfolder per process
#           - WITHOUT all saving agent file (corrupting)
#           - ONLY doing rollouts, collecting stats
#     - children write to redis queue; parent reads from redis queue
#     -
#     -
#     -




'''
class SinglizeMultiObsEnv:
    def __init__(self, wrap_env):
        self.wrap_env = wrap_env

    def __getattr__(self, attr):
        if attr=="wrapped_env":
            return self.wrap_env
        #traceback.print_stack(file=sys.stdout)
        return getattr(self.wrap_env,attr)

    def step(self, actions):
        obs, rewards, dones, info = self.wrapped_env.step(actions)
        return obs, rewards, dones, info


    def reset(self):
        obs = self.wrapped_env.reset()
        obs = ObsTransformer.featurize_partial(obs[0])
        obs = obs['allboards']
        return obs
'''




from . import base_agent



class StableBaselinesBridgedAgent_Pomm(object):
    episode = 0
    timestep = 0  # reffd from execution/runner.py", line 93
    modelfile = ''

    #def reset(self):
    #    pass

    '''
    def step(self, reward, observation):
        """Records the most recent transition and returns the agent's next action.
        We store the observation of the last time step since we want to store it
        with the reward.
    '''
    def featurize(self,states):
        ot = pommerman.obs_transformer.ObsTransformer()
        self._states = ot.obs_preproc_strategy(states,strat='3d_board')
        return self._states


    def _store_transition(self, last_observation, action, reward, is_terminal):
        self._replay.add(last_observation, action, reward, is_terminal)
        # add reflections/rotations
        # rotate obs: board
        # rotate obs: coords
        # rotate action

    def clear_replay(self):
        pass

    def predict(self,last_obs, observation, terminal, step_reward):
        # 1) make independent env model
        # 2) make env model part of agent model.
            # - concern of overfitting env model to agent policy at any step
        # Return:
        #    1) Prediction output state in SAME shape as input to allow multistep predict
        #    2) Predict based on deltas over delta-stack
        #    3) Prediction should itself feed into agent network
        pass

    def pom_save_model(self, folder=None):
        if folder: self.folder = folder
        self.file_path = self.folder+'/agent.pkl'

        self.inner_agent.save(self.file_path)
        print('Agent: Saved (apparently memory is automatically saved too) to '+self.file_path)

    def pom_load_model(self, folder=None):
        if folder: self.folder = folder
        self.file_path = self.folder+'/agent.pkl'

        try:
            self.inner_agent = PPO2.load(self.file_path, env=self.env, ) #tensorboard_log = self.log_dir ) #, learning_rate=self.lr )
                # cant set learning rate here.  lr can be a constant or a callable.  doesnt work if its constant,
                # constant LRs can only be setup during constructor and not on load()
            print('Agent: Loaded from '+self.file_path)

        except Exception as e:
            print(e)
            print('Agent: Load failed from '+self.file_path)
            #self.pom_save_model(self.folder)
            return



from pommerman.memtron import *
import time

import copy

class StableBaselinesRunner(tensorforce.execution.base_runner.BaseRunner):

    memtron=None
    perf_dict=None

    def close(self):
        pass

    def run(self, mode, num_timesteps=None, num_episodes=None, eval_games=10, max_episode_timesteps=None, deterministic=False,
            episode_finished=None, summary_report=None, summary_interval=None, timesteps=None, episodes=None
            ):

        ZMQ_SCORE = False
        REDIS = False
        MPQ_SCORE = True


        import json
        if mode == "TRAIN":

            print(' __ Train mode ______________________________________________________________________ ')

            obs_shape=pommerman.obs_transformer.ObsTransformer.obs_space_shape()

            ep_r_mean__before=None
            try:
                fn = self.agent.folder+'/perf_last.json'
                print(fn)
                with open(fn) as data_file:
                    perf_results = json.load(data_file)
                    print(fn+": data_loaded")
                    print(perf_results)
                    print(perf_results['ep_r_mean'])
                    ep_r_mean__before = perf_results['ep_r_mean']
            except Exception as e:
                print(e, str(e) )
                print(fn+" : Could not read ")


            self.perf_dict = self.agent.inner_agent.learn(log_interval=100000,total_timesteps=num_timesteps, #tb_log_name = 'sbl_agent'
                 ) #, tb_log_continue=True )
            import json
            fn = self.agent.folder + '/perf_last.json'
            print(fn, self.perf_dict)

            ep_r_mean__after = self.perf_dict['ep_r_mean']

            ep_r_mean__delta=None
            ep_r_mean__delta_ratio=None
            if ep_r_mean__before is not None and ep_r_mean__after is not None:
                ep_r_mean__delta = ep_r_mean__after - ep_r_mean__before
                ep_r_mean__delta_ratio = ep_r_mean__delta / abs(ep_r_mean__before)

            print( 'Before:', ep_r_mean__before, 'After:', ep_r_mean__after, 'Delta:', ep_r_mean__delta, 'DeltaRatio:',ep_r_mean__delta_ratio)
            '''
            Before: 0.27601
            After: 0.16650000000000004
            Delta: -0.10950999999999994
            DeltaRatio: -0.39676098692076356
            '''

            save_anyways = True

            if not save_anyways and ep_r_mean__delta_ratio is not None and \
                    ( ep_r_mean__delta_ratio < -0.15 ):
                print(" PERF: NOT GOOD ENOUGH. No save")
            else:
                print(" PERF: BETTER. Saving")
                with open(fn, 'w') as outfile:
                    json.dump(self.perf_dict, outfile)

                #if ep_rewmean > 0.2:
                #    print('GOOD: saving')
                self.agent.pom_save_model()
                #else:
                #    print('POOR: reloading')
                #    self.agent.pom_load_model()

        elif mode == "EVAL":

            print(' === Eval mode ===')

            if REDIS:
                rq_perf = redislib.redpom_q('perfq1')

            if ZMQ_SCORE:
                self.zcontext = zmq.Context()
                zsocket = self.zcontext .socket(zmq.REQ)
                #baseport = multipom.PORT_FUTRON
                #portcount = multipom.PROCS_FUTRON
                #ports = [baseport + i for i in range(0, portcount)]
                #port = random.choice(ports)
                zport=9999
                zsocket.connect("tcp://localhost:" + str(zport))

            if MPQ_SCORE:
                from multiprocessing.connection import Client
                mpq_address = ('localhost', 9999)


            #self.agent.env.envs[0].env.gym.model._end_if_training_agent_dies=False
            obs = self.agent.env.reset()

            step_r=[]
            ep_r=[]
            games=0.0

            res = scoreboard.init()
            total_res = scoreboard.init()

            games = 0
            learn_agent_score = None

            while games <= eval_games:
                # action, _states = self.agent.factory.act(obs,deterministic=deterministic)
                # prepare input
                # last, y = y[-1], y[:-1]

                # ingest this memory, and recall past memories/future predictions

                # agent predicting actions (returning internal states)

                #_prev_last_obs = copy.deepcopy(obs)
                #obs = self.memtron._memerate(obs)

                if False:
                    print('--- TRAINING AGENT -----------')
                    stats_help._print_object_info('obs',obs)
                    print('LAYER1')
                    obs_transformer._inspect_layered_obs(obs, dim=4, layer_kind='agent', small=False)
                    print('LAYER1')
                    obs_transformer._inspect_layered_obs(obs, dim=4, offset=20, layer_kind='agent', small=False)
                    print('FUTRON')
                    obs_transformer._inspect_layered_obs(obs, dim=4, offset=40, layer_kind='futron22', small=False)

                # am NOT using act here!!
                if IMPOSTER:
                    obs = pomsettings.dirty_stash['agent_obs_raw']
                    action = [ self.agent.imposter_agent.act(obs, action_space=self.agent.env.action_space) ]
                else:
                    #stats_help._print_object_info('obs',obs)
                    action, _states = self.agent.inner_agent.predict(obs,deterministic=deterministic)

                # submit actions to env
                obs, rewards, dones, info = self.agent.env.step(action)
                step_r.append(rewards[0])

                #sys.exit(1)

                # ingest this transition

                #team_mode = 'TEAM'
                team_mode = 'TEAM'

                if dones[0]:

                    #memtron.episode_reset()
                    games +=1
                    ep_r.append(sum(step_r) / float(len(step_r)) )
                    i = info[0]

                    print(info)

                    alive_ids = i['alive']
                    for my_id in [0,1,2,3]:

                        # indiv evaluation
                        if team_mode=='INDIV':
                            if my_id in alive_ids and i['result'] == constants.Result.Tie: k = 'tie'
                            if my_id in alive_ids and i['result'] == constants.Result.Win: k = 'win'
                            if my_id not in alive_ids: k = 'lose'

                        elif team_mode=='TEAM':
                            # team evaluation
                            if i['result']== constants.Result.Tie: k='tie'
                            elif my_id in info[0]['winners'] and i['result']== constants.Result.Win: k='win'
                            elif my_id not in info[0]['winners'] and i['result']== constants.Result.Win: k='lose'

                        res[my_id][k] = 1

                        ee = self.agent.env # vecenv

                        # descend through ridiculous naming pastiche...
                        while not hasattr(ee,'gym'):
                            if hasattr(ee,'envs'): ee = ee.envs[0]
                            elif hasattr(ee,'env'): ee = ee.env
                            elif hasattr(ee,'venv'): ee = ee.venv
                            elif hasattr(ee, 'inner_env'): ee = ee.inner_env

                        ee = ee.gym

                        cs = ee._agents[my_id].config_string
                        res[my_id]['config'] = cs
                        total_res[my_id]['config'] = cs


                    if False: #REDIS:
                        # send to redis q
                        rq_perf.enq(res)
                        pass

                    if ZMQ_SCORE:
                        zmq_send_json(zsocket, res)

                    if MPQ_SCORE:
                        mpq_conn = Client(mpq_address, )
                        mpq_conn.send(res)
                        mpq_conn.send('close')
                        mpq_conn.close()

                    total_res = scoreboard.add( total_res, res )
                    print(total_res)
                    res = scoreboard.init()
                    scoreboard.print(total_res)

            if ZMQ_SCORE:
                zsocket.close()


            print('FINAL SCORE:',learn_agent_score)
            return learn_agent_score

        else: print('INVALID MODE..')

        if REDIS: #False:  REDIS:
            while True:
                q = rq_perf.deq()
                if not q: break
                print(q)

        return


    def __init__(self, agent, environment, repeat_actions=1, history=None):
        super().__init__(agent, environment, repeat_actions, history)


import time
import keras
from keras import backend as K
import math

class Pom_BridgedAgent_StableBaselines_A2C( stable_baselines.A2C, StableBaselinesBridgedAgent_Pomm):
    pass


class Pom_BridgedAgent_StableBaselines_PPO( StableBaselinesBridgedAgent_Pomm):
    inner_agent = None



import os

from .. import memtron

IMPOSTER=False #True

class StableBaselinesAgentFactory(BaseAgent):
    agent_image = 'agent-sbl'

    file_path = None
    learner = True
    sbl_agent = None
    algorithm = None


    memtron = None
    centron = None

    def __init__(self, character=characters.Bomber,algorithm='ppo'):
        super(StableBaselinesAgentFactory, self).__init__(character)
        self.algorithm = algorithm

        if IMPOSTER:
            self.imposter_agent = simple_agent.SimpleAgent()
        '''
        global the_env
        lr=0.0005
        self.initialize(the_env, lr)
        '''

        print('StableBaselinesAgentFactory __init__', self, self.__repr__(),'PID:',os.getpid())

    def set_folder(self,folder):
        self.file_path = self.folder + + '/agent.pkl'
        self.folder=folder
        self.sbl_agent.file_path=file_path
        self.sbl_agent.folder=folder

    def predict_future(self, states ):
        return states_t_plus_1



    def featurize(self,states):
        ot = pommerman.obs_transformer.ObsTransformer()
        self._states = ot.obs_preproc_strategy(states,strat='board_3d')
        return self._states


    def act(self, obs, deterministic=True, action_space=None):
        if IMPOSTER:
            return self.imposter_agent.act( obs )
        if type(obs)==dict:
            print(obs)
            obs = self.featurize(obs)

        if obs.shape[2]==20: # no memtron
            if not self.memtron:
                example_obs = pommerman.obs_transformer.ObsTransformer.load_obs()
                example_obs = pommerman.obs_transformer.ObsTransformer.obs_preproc_strategy(example_obs,strat='board_3d')
                obs_shape = example_obs.shape
                self.memtron = Memtron(obs_shape,enable_futron=bool(pomsettings.pomset.args.futron),futron_is_remote=bool(pomsettings.pomset.args.futron_is_remote) )
            obs = self.memtron._memerate(obs)

            if int(pomsettings.pomset.args.centron):
                if not self.centron:
                    self.centron = memtron.Centron()
                obs = self.centron.center(obs)


        print('--- TRAINING AGENT -----------')
        print('LAYER1')
        obs_transformer._inspect_layered_obs(observation,dim=3,layer_kind='agent',small=False)
        print('LAYER1')
        obs_transformer._inspect_layered_obs(observation,dim=3,offset=20,layer_kind='agent',small=False)
        print('FUTRON')
        obs_transformer._inspect_layered_obs(observation,dim=3,offset=40,layer_kind='futron22',small=False)


        #obs_transformer._inspect_layered_obs(obs,dim=3,offset=20,layer_kind='agent',small=False)
        #obs_transformer._inspect_layered_obs(obs,dim=3,layer_kind='agent',small=False)
        #obs_transformer._inspect_layered_obs(obs,dim=3,offset=40,layer_kind='futron',small=False)

        action, _states = self.sbl_agent.inner_agent.predict(obs, deterministic=deterministic)
        return action


    def _master_act(self, states, deterministic=False, action_space=None):

        obs = self.featurize(states)

        if 0:
            print('ACT self:',self, self.__repr__() ,'PID:',os.getpid())
            print('ACT self.sbl_agent:',self.sbl_agent, self.sbl_agent.__repr__() ,'PID:',os.getpid())
            print('ACT self.sbl_agent.inner_agent:',self.sbl_agent.inner_agent, self.sbl_agent.inner_agent.__repr__() ,'PID:',os.getpid())

        # this is a proxy agent -- call the original agent instead
        action, _states = self.sbl_agent.inner_agent.predict(obs, deterministic=deterministic)

        return action


    def get_runner(self, env):
        runner = StableBaselinesRunner(agent=self.sbl_agent, environment=env)
        return runner

    def initialize(self, env, lr):

        if type(env.action_space) == spaces.Tuple:
            actions = {
                str(num): {
                    'type': int,
                    'num_actions': space.n
                } for num, space in enumerate(env.action_space.spaces)
            }
        else:
            actions = dict(type='int', num_actions=env.action_space.n)

        # default shapes
        out_width = env.action_space.n


        #if pomsettings.pomset.memtron_exists:
        #    LEARNER_INPUT_LAYERS = pomsettings.pomset.memtron_layers_out_total  # without futron
        #else:
        #    LEARNER_INPUT_LAYERS = 20
        env.observation_space = spaces.Box( high=1.0, low=0.0, shape=env.observation_space.shape)
        #(11,11,LEARNER_INPUT_LAYERS))

        #log_dir = "./sbl_logdir"

        if self.algorithm == "a2c":
            policy_net = FeedForwardPolicy3
            self.sbl_agent = Pom_BridgedAgent_StableBaselines_A2C(policy_net, env, ent_coef=0.1, verbose=1,
                          tensorboard_log=log_dir, learning_rate=lr)

        if self.algorithm in ["ppo","ppo10","ppo20","ppo30","ppo40","ppo5","lstm1","lstm30"]:

            policies={ 'ppo':FeedForwardPolicy4, 'ppo4':FeedForwardPolicy4, 'ppo5':FeedForwardPolicy5, "lstm1": RecurPolicy3,
                       'ppo10': FeedForwardPolicy10,'ppo20': FeedForwardPolicy20,
                       'ppo30': FeedForwardPolicy30,
                       'ppo40': FeedForwardPolicy40,
                       "lstm10":RecurPolicy10,"lstm30":RecurPolicy30,} #'ppo20': FeedForwardPolicy20,}

            policy_net = policies[self.algorithm]

            print( 'POLICY:', self.algorithm , policy_net )

            self.sbl_agent = Pom_BridgedAgent_StableBaselines_PPO()

            # n_steps are broken into nminibatches.
            # so n_steps=128, with nminibatches=4, means batch size is 32
            # we literally do 4 minibatches of 32 steps.
            # noptepochs is the loop OUTSIDE this loop

            train_regime='norm'
            if train_regime=='norm':
                n_steps=128
                nminibatches=4
                noptepochs=4
            if train_regime == 'middle1':
                n_steps = 64
                nminibatches = 4
                noptepochs = 4
            elif train_regime=='hyper1':
                GPU_MULT = 1
                n_steps=16
                nminibatches=4
                noptepochs=4*10
            elif train_regime=='mini1':
                GPU_MULT = 1
                n_steps=16
                nminibatches=4 #*10
                noptepochs=4
            elif train_regime=='mega1':
                n_steps=512
                nminibatches=1
                noptepochs=1

            self.sbl_agent.inner_agent = PPO2(policy_net, env, n_steps=n_steps, nminibatches=nminibatches, noptepochs=noptepochs, verbose=1,#tensorboard_log=log_dir,
                                              learning_rate=lr )
            self.sbl_agent.factory = self
            if 0:
                print('self.sbl_agent.inner_agent CONSTRUCTED',self.__repr__(),self.sbl_agent.__repr__(), self.sbl_agent.inner_agent.__repr__(),'PID:',os.getpid())


        # TODO: not clear if this is needed
        #self.sbl_agent.inner_agent.observation_space = spaces.Box( high=1.0, low=0.0, shape=(11,11,42))

        if IMPOSTER:
            self.sbl_agent.imposter_agent = self.imposter_agent

        self.set_env(env)
        self.sbl_agent.lr = lr
        #self.sbl_agent.log_dir = log_dir

        return self.sbl_agent

    def set_env(self, env):
        if hasattr(self,'sbl_agent') and self.sbl_agent is not None:
            self.sbl_agent.env = env
        if hasattr(self.sbl_agent,'inner_agent'):
            self.sbl_agent.inner_agent.env = env


def start_server():
    context = zmq.Context()
    socket = context.socket(zmq.REP)
    socket.bind("tcp://*:5555")
    count = 0

    while True:
        count += 1
        #  Wait for next request from client
        message = socket.recv_string()
        print("Received request: {} {}".format(message, count))
        #  Do some 'work'
        time.sleep(1)
        #  Send reply back to client
        socket.send_string("{} {} {}".format(label, message, count))


'''
Crazy distributed designs.

GOALS
0) fix the "sbl_agent is None" error whenever I try to include learning agent as opponent
1) reduce the number of tf sessions required (and thus memory)


Concept options
---------------

- agent code contains server code
    - code is all together

- docker or http agent contains opponent
    - better prep for tournament
    - all the vecenvs can share a single opponent that way


-----

PLAN01 
- initialize creates a server. This only happens on main process, and only after children are kicked off.
- act just calls the server. So all child process actors use main process agent.
- learn works as usual.

Problem: The learner is fully busy with learning loop.
So actor server has to be ANOTHER process.

PLAN02
- completely different classes for actor and learner

'''
