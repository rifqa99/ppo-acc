import argparse
import csv
import json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from acc_env import Simulation,Config,baseline

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--model');p.add_argument('--episodes',type=int,default=10)
    p.add_argument('--fixed-gap',type=float,default=None);p.add_argument('--out',default='results/baseline')
    args=p.parse_args()
    if args.episodes<1:p.error('episodes must be positive')
    model=None
    if args.model:
        from stable_baselines3 import PPO
        model=PPO.load(args.model,device='cpu')
    out=Path(args.out);out.mkdir(parents=True,exist_ok=True)
    results=[]
    for scenario in ('constant','brake','stop_go','random'):
        for episode in range(args.episodes):
            sim=Simulation(Config(fixed_gap=args.fixed_gap));obs=sim.reset(20_000+episode,scenario)
            rows=[];total=0
            while True:
                action=model.predict(obs,deterministic=True)[0] if model else baseline(sim)
                obs,r,term,trunc,info=sim.step(action);rows.append(info);total+=r
                if term or trunc:break
            err=np.array([x['gap']-x['target'] for x in rows])
            results.append(dict(scenario=scenario,seed=20_000+episode,success=info['success'],
                violation=info['violation'],lost=info['lost'],duration=info['time'],
                gap_rmse=float(np.sqrt(np.mean(err**2))),min_gap=min(x['gap'] for x in rows),
                min_ttc=min(x['ttc'] for x in rows),
                jerk_rms=float(np.sqrt(np.mean([x['jerk']**2 for x in rows]))),reward=total))
            if episode==0:
                with (out/f'{scenario}.csv').open('w',newline='') as f:
                    writer=csv.DictWriter(f,fieldnames=rows[0]);writer.writeheader();writer.writerows(rows)
                fig,axs=plt.subplots(3,1,figsize=(9,8),sharex=True)
                ts=[x['time'] for x in rows]
                for key in ('gap','target'):axs[0].plot(ts,[x[key] for x in rows],label=key)
                for key in ('ego','lead'):axs[1].plot(ts,[x[key] for x in rows],label=key)
                axs[2].plot(ts,[x['acceleration'] for x in rows],label='ego acceleration')
                for ax,label in zip(axs,('Gap (m)','Speed (m/s)','Acceleration (m/s²)')):
                    ax.set_ylabel(label);ax.legend();ax.grid(alpha=.3)
                axs[2].set_xlabel('Time (s)');fig.suptitle(scenario);fig.tight_layout()
                fig.savefig(out/f'{scenario}.png',dpi=150);plt.close(fig)
    with (out/'episodes.csv').open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=results[0]);writer.writeheader();writer.writerows(results)
    summary={s:dict(episodes=args.episodes,success_rate=float(np.mean([r['success'] for r in results if r['scenario']==s])),
                    mean_gap_rmse=float(np.mean([r['gap_rmse'] for r in results if r['scenario']==s])))
             for s in ('constant','brake','stop_go','random')}
    (out/'summary.json').write_text(json.dumps(summary,indent=2));print(json.dumps(summary,indent=2))
