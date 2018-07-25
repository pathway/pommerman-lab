from . import BaseAgent
#import gym.spaces.discrete

class RandomAgent(BaseAgent):
    """The Random Agent that returns random actions given an action_space."""

    def act(self, obs, action_space):
        return action_space.sample()

if __name__=="__main__":
    r=RandomAgent()
    obs=gym.spaces.discrete.Discrete(3)
    actn_spc = gym.spaces.discrete.Discrete(1)
    res=r.act(obs,actn_spc)
    print(obs,actn_spc,res)
