'''This is the base abstraction for agents in pommerman.
All agents should inherent from this class'''
from .. import characters


class BaseAgent:
    """Parent abstract Agent."""
    learner = False
    action_space = False

    def __init__(self, character=characters.Bomber):
        self._character = character

    #def reset(self):
    #    self._character.reset()


    def __getattr__(self, attr):
        #if not hasattr(self,'_character'):
        #    return None
        return getattr(self._character, attr)
        '''
        print('baseagent getattr',attr)
        if attr=='agent_id':
            return self._character.agent_id
        if attr=='position':
            return self._character.position
        if attr == '_character':
            import traceback
            traceback.print_stack()

            return self._character
        '''
        return getattr(self._character, attr)


    def act(self, obs, action_space):
        raise NotImplementedError()

    def episode_end(self, reward):
        """This is called at the end of the episode to let the agent know that
        the episode has ended and what is the reward.

        Args:
          reward: The single reward scalar to this agent.
        """
        pass

    def init_agent(self, id, game_type):
        self._character = self._character(id, game_type)

    def initialize(self, env=None, lr=None):
        self.env = env
        self.lr = lr


    @staticmethod
    def has_user_input():
        return False

    def shutdown(self):
        pass
