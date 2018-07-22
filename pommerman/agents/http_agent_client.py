from . import BaseAgent
import gym.spaces.discrete
import json
from .. import utility
import requests

class HttpClientAgent(BaseAgent):
    """."""

    _http_endpoint = 'http://127.0.0.1:5000/action'

    def act(self, obs, action_space):
        try:
            req = requests.post(
                self._http_endpoint,
                timeout=0.15,
                json={
                    "obs":
                    json.dumps(obs, cls=utility.PommermanJSONEncoder),
                    "action_space":
                    json.dumps(action_space, cls=utility.PommermanJSONEncoder)
                })
            action = req.json()['action']
        except requests.exceptions.Timeout as e:
            print('Timeout!')
            # TODO: Fix this. It's ugly.
            action = [0] * len(action_space.shape)
            if len(action) == 1:
                action = action[0]
        return action


if __name__=="__main__":
    r=HttpClientAgent()
    obs=gym.spaces.discrete.Discrete(3)
    actn_spc = gym.spaces.discrete.Discrete(1)
    res=r.act(obs,actn_spc)
    print(obs,actn_spc,res)

