'''Entry point into the agents module set'''
from .base_agent import BaseAgent
from .docker_agent import DockerAgent
from .player_agent import PlayerAgent, PlayerAgentBlocking
from .http_agent import HttpAgent
from .random_agent import RandomAgent
from .simple_agent import SimpleAgent
from .stimpy_agent import StimpyAgent
from .simplepeace_agent import SimplePeaceAgent
from .mouse_agent import MouseAgent
from .zombie_agent import ZombieAgent
from .composite_agent import CompositeAgent
# from .baselines_agent import BaselinesAgent
from .stable_baselines_agent import StableBaselinesAgentFactory
from .artful_dodger_agent import ArtfulDodgerAgent
from .tensorforce_agent import *
from .dopamine_agent import DopamineAgentFactory
from .mouse_agent import MouseAgent

