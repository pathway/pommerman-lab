#!/usr/bin/env python3
import sys
from baselines import logger
from baselines.common.cmd_util import make_atari_env, atari_arg_parser
from baselines.common.vec_env.vec_frame_stack import VecFrameStack
from baselines.ppo2 import ppo2
from baselines.ppo1.cnn_policy import CnnPolicy
from baselines.ppo1. import CnnPolicy
from baselines.ppo1.cnn_policy import CnnPolicy
from baselines.ppo1.cnn_policy import CnnPolicy
    , LstmPolicy, LnLstmPolicy, MlpPolicy
import multiprocessing
import tensorflow as tf

from .. import constants
from .. import characters
from . import random_agent
from . import base_agent
from . import simple_agent

from . import BaseAgent

from gym import spaces

import random

regime_params_base = {}


class BaselinesAgent(base_agent.BaseAgent):
    """"""
    learner = True
    algorithm = "dqn"

    def __init__(self, character=characters.Bomber):
        self._character = character

    def act(self, obs, action_space, dones=[]):

        # dones is flag on each step, whether terminal or not
        # comes from obs, rewards, dones, _ = self.env.step(actions)
        # See https://github.com/openai/baselines/blob/24fe3d6576dd8f4cdd5f017805be689d6fa6be8c/baselines/a2c/a2c.py#L91
        states = False  # non-reccurant
        actions, values, self.states, neglogpacs = self.model.step(obs, states, dones)

        thresh = constants.AGENT_COMPOSITE_RATIO
        # 1.0 : HARDEST always simple never random
        # 0.0:  EASIEST never simple always random
        if random.random() >= thresh:
            chosen_agent = "random"

            # at least inform this agent so it can pickup where it left off
            self.agents["simple"]._inform(obs)
        else:
            chosen_agent = "simple"

        res = self.agents[chosen_agent].act(obs, action_space)
        return res

    def initialize(self, env):
        if type(env.action_space) == spaces.Tuple:
            actions = {
                str(num): {"type": int, "num_actions": space.n}
                for num, space in enumerate(env.action_space.spaces)
            }
        else:
            actions = dict(type="int", num_actions=env.action_space.n)

        if self.algorithm == "dqn":
            regime_params = regime_params_base
            out_width = env.action_space.n

            input_shape = ObsTransformer.obs_space_shape().shape

            # Now we are in Keras Rl land...
            """
			input_x = Input(shape=(1,) + input_shape)
			# x = Reshape((1, 2, 2))(x)

			# When instantiating agent network, multiply board
			# by -1 or +1 depending on which side agent is playing.
			# This allows agent to otherwise be ambivalent to side.
			x = Flatten()(input_x)
			x = BatchNormalization()(x)
			x = Activation('relu')(x)
			x = Dense(out_width)(x)
			predictions = Activation('linear')(x)

			model = keras.models.Model(inputs=input_x, outputs=predictions)

			# see https://github.com/keras-rl/keras-rl/blob/master/examples/duel_dqn_cartpole.py
			memory = SequentialMemory(limit=100000, window_length=1)
			"""
            """
			test_policy = ValidGreedyQPolicy()
			test_policy = ValidGreedyQPolicy()
			test_policy.env=env
			policy = ValidEpsGreedyQPolicy(0.1)
			policy.env=env
			"""

            """

			policy = EpsGreedyQPolicy(0.1)
			# policy = ValidEpsGreedyQPolicy(0.1)
			policy.env = env

			test_policy = None
			# GreedyQPolicy

			self.krl_agent = rl.agents.dqn.DQNAgent(model=model, batch_size=regime_params['memory_batch_size'],
			                                        gamma=regime_params['gamma'],
			                                        nb_actions=env.action_space.n, memory=memory,
			                                        nb_steps_warmup=regime_params['steps_warmup'],
			                                        target_model_update=regime_params['steps_target_model_update'],
			                                        policy=policy, test_policy=test_policy,
			                                        enable_double_dqn=True)
			self.krl_agent.compile(optimizer=Adam(lr=regime_params['learning_rate']), metrics=['mae'])
			"""

            # return self.krl_agent
        return None


def train(env_id, num_timesteps, seed, policy):

    ncpu = multiprocessing.cpu_count()
    if sys.platform == "darwin":
        ncpu //= 2
    config = tf.ConfigProto(
        allow_soft_placement=True,
        intra_op_parallelism_threads=ncpu,
        inter_op_parallelism_threads=ncpu,
    )
    config.gpu_options.allow_growth = True  # pylint: disable=E1101
    tf.Session(config=config).__enter__()

    env = VecFrameStack(make_atari_env(env_id, 8, seed), 4)
    policy = {
        "cnn": CnnPolicy, "lstm": LstmPolicy, "lnlstm": LnLstmPolicy, "mlp": MlpPolicy
    }[
        policy
    ]
    ppo2.learn(
        policy=policy,
        env=env,
        nsteps=128,
        nminibatches=4,
        lam=0.95,
        gamma=0.99,
        noptepochs=4,
        log_interval=1,
        ent_coef=.01,
        lr=lambda f: f * 2.5e-4,
        cliprange=lambda f: f * 0.1,
        total_timesteps=int(num_timesteps * 1.1),
    )


def main():
    parser = atari_arg_parser()
    parser.add_argument(
        "--policy",
        help="Policy architecture",
        choices=["cnn", "lstm", "lnlstm", "mlp"],
        default="cnn",
    )
    args = parser.parse_args()
    logger.configure()
    train(
        args.env, num_timesteps=args.num_timesteps, seed=args.seed, policy=args.policy
    )


if __name__ == "__main__":
    main()


from ..agents.tensorforce_agent import AgentBridge_KerasRL_Pomm, ObsTransformer


class BaselinesRLAgent(base_agent.BaseAgent, AgentBridge_KerasRL_Pomm):

    learner = True
    algorithm = None
    krl_agent = None

    def __init__(self, character=characters.Bomber, algorithm="dqn"):
        super(KerasRLAgent, self).__init__(character)
        self.algorithm = algorithm

    def act(self, obs, action_space):
        """This agent has its own way of inducing actions. See train_with_tensorforce."""
        return None

    def initialize(self, env):
        if type(env.action_space) == spaces.Tuple:
            actions = {
                str(num): {"type": int, "num_actions": space.n}
                for num, space in enumerate(env.action_space.spaces)
            }
        else:
            actions = dict(type="int", num_actions=env.action_space.n)

        if self.algorithm == "dqn":
            regime_params = regime_params_base
            out_width = env.action_space.n

            input_shape = ObsTransformer.obs_space_shape().shape
            input_x = Input(shape=(1,) + input_shape)
            # x = Reshape((1, 2, 2))(x)

            # When instantiating agent network, multiply board
            # by -1 or +1 depending on which side agent is playing.
            # This allows agent to otherwise be ambivalent to side.
            x = Flatten()(input_x)
            x = BatchNormalization()(x)
            x = Activation("relu")(x)
            x = Dense(out_width)(x)
            predictions = Activation("linear")(x)

            model = keras.models.Model(inputs=input_x, outputs=predictions)

            # see https://github.com/keras-rl/keras-rl/blob/master/examples/duel_dqn_cartpole.py
            memory = SequentialMemory(limit=100000, window_length=1)

            """
            test_policy = ValidGreedyQPolicy()
            test_policy = ValidGreedyQPolicy()
            test_policy.env=env
            policy = ValidEpsGreedyQPolicy(0.1)
            policy.env=env
            """

            policy = EpsGreedyQPolicy(0.1)
            # policy = ValidEpsGreedyQPolicy(0.1)
            policy.env = env

            test_policy = None
            # GreedyQPolicy

            self.krl_agent = rl.agents.dqn.DQNAgent(
                model=model,
                batch_size=regime_params["memory_batch_size"],
                gamma=regime_params["gamma"],
                nb_actions=env.action_space.n,
                memory=memory,
                nb_steps_warmup=regime_params["steps_warmup"],
                target_model_update=regime_params["steps_target_model_update"],
                policy=policy,
                test_policy=test_policy,
                enable_double_dqn=True,
            )
            self.krl_agent.compile(
                optimizer=Adam(lr=regime_params["learning_rate"]), metrics=["mae"]
            )

        return self.krl_agent
