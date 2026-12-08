import gymnasium as gym
from gymnasium import spaces
import numpy as np
from acc_env import Simulation

class ACCEnv(gym.Env):
    metadata = {'render_modes': []}
    def __init__(self, config=None, scenario='random'):
        self.sim=Simulation(config)
        self.scenario=scenario
        self.action_space=spaces.Box(-1,1,(1,),dtype=np.float32)
        self.observation_space=spaces.Box(np.array([0,-1,-1,-1,-1],np.float32),np.ones(5,np.float32))
    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        episode_seed=int(self.np_random.integers(0,2**31))
        return self.sim.reset(episode_seed,(options or {}).get('scenario',self.scenario), (options or {}).get('road')),{}
    def step(self, action):
        return self.sim.step(action)
