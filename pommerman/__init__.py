'''Entry point into the pommerman module'''
import gym
import inspect
from . import agents
from . import configs
from . import constants
from . import forward_model
from . import helpers
from . import utility

gym.logger.set_level(40)
REGISTRY = None


def _register():
    global REGISTRY
    REGISTRY = []
    for name, f in inspect.getmembers(configs, inspect.isfunction):
        if not name.endswith('_env'):
            continue

        config = f()

        # Going to permanently set params that were hardcoded in the config.
        # I would prefer to have these changeable by args
        # change this to overwrite these here, based on command line settings...

        kwargs = config['env_kwargs']
        #if int(pomsettings.pomset.args.boardsize):
        #    kwargs['board_size']= int(pomsettings.pomset.args.boardsize)

        gym.envs.registration.register(
            id=config['env_id'],
            entry_point=config['env_entry_point'],
            kwargs=kwargs
        )
        REGISTRY.append(config['env_id'])


# Register environments with gym
_register()

def make(config_id, agent_list, game_state_file=None, render_mode='human'):
    '''Makes the pommerman env and registers it with gym'''
    assert config_id in REGISTRY, "Unknown configuration '{}'. " \
        "Possible values: {}".format(config_id, REGISTRY)
    env = gym.make(config_id)

    for id, agent in enumerate(agent_list):
        assert isinstance(agent, agents.BaseAgent)
        # NOTE: This is IMPORTANT so that the agent character is initialized
        agent.init_agent(id, env.spec._kwargs['game_type'])

    env.set_agents(agent_list)
    env.set_init_game_state(game_state_file)
    env.set_render_mode(render_mode)
    return env


from . import cli

# This file is bullshit.  Code in __init__ means we dont have time for explicit reconfig
# using code or arguments.
