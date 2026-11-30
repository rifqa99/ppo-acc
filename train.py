"""Train PPO, select on validation seeds; hold-out test seeds live in evaluate.py."""
import argparse
import json
import random
import numpy as np
from pathlib import Path
from dataclasses import asdict
import torch
from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import EvalCallback
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.env_checker import check_env
from gym_env import ACCEnv

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--steps',type=int,default=200_000)
    p.add_argument('--seed',type=int,default=0);p.add_argument('--out',default='runs/ppo')
    args=p.parse_args();out=Path(args.out);out.mkdir(parents=True,exist_ok=True)
    torch.set_num_threads(1)
    
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.use_deterministic_algorithms(True)

    env=ACCEnv();check_env(env)
    validation=Monitor(ACCEnv());validation.reset(seed=10_000)
    model=PPO('MlpPolicy',Monitor(env),seed=args.seed,device='cpu',verbose=1,
              n_steps=1024,batch_size=64,n_epochs=10,learning_rate=3e-4,
              gamma=0.99,gae_lambda=0.95,clip_range=0.2,
              policy_kwargs=dict(net_arch=dict(pi=[64,64],vf=[64,64])))
    (out/'config.json').write_text(json.dumps(dict(environment=asdict(env.sim.c),
        steps=args.steps,seed=args.seed),indent=2))
    callback=EvalCallback(validation,best_model_save_path=str(out),log_path=str(out),
                          eval_freq=10_000,n_eval_episodes=5,deterministic=True)
    model.learn(args.steps,callback=callback)
    model.save(out/'final_model');env.close();validation.close()
