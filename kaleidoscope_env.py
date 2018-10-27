from collections import OrderedDict
import numpy as np
from gym import spaces
from stable_baselines.common.vec_env.base_vec_env import *
import stats_help

class KaleidoscopeVecEnv(VecEnvWrapper):

    def __init__(self, venv):
        VecEnvWrapper.__init__(self, venv)
        self.count=8
        self.num_envs = venv.num_envs * self.count
        print('     --------------------------------------------------')
        print('')
        print('       xxx[::::::::::>  Kaleidoscope  )xxx[::::::::::> ')
        print('')
        print('     --------------------------------------------------')
        print('')

    def step_async(self, actions):
        #print ('kaleido!')
        res= self.venv.step_async(actions)
        return res

    def _tmbl_obs(self,obs):
        # tumble the obs
        tmbls=[]
        for t in range(0,8):
            tmbl_obs = stats_help.np_tumbler(obs,t,axes=(1,2,))
            tmbls.append(tmbl_obs)
        res = np.concatenate(tmbls, axis=0)
        return res

    def reset(self):
        obs = self.venv.reset()
        tmbl_obs = self._tmbl_obs(obs)
        return tmbl_obs

    def step_wait(self):
        #print ('kaleido!')
        res = self.venv.step_wait()
        # ([int] or [float], [float], [bool], dict)
        # observation, reward, done, information

        obs=res[0]
        tmbl_obs = self._tmbl_obs(obs)
        rew  = np.repeat(res[1], self.count, axis=0)
        done = np.repeat(res[2], self.count, axis=0)
        info = res[3] * self.count

        # ( actions, values, states, information )
        # actions is really "observations"...
        # now tumble all the results from above
        # ignore: states, information, values
        new_res = ( tmbl_obs, rew, done, info )
        return new_res

    def close(self):
        return self.venv.close()
