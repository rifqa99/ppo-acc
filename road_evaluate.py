"""Matched road tests. Load PPO with its saved configuration and archived source."""
import argparse
import csv
import hashlib
import json
import sys
from dataclasses import asdict, replace
from pathlib import Path
import numpy as np


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--run', type=Path)
    p.add_argument('--episodes', type=int, default=25, help='per road/profile; 100 per road by default')
    p.add_argument('--out', type=Path, required=True)
    args = p.parse_args()
    if args.episodes < 1:
        p.error('episodes must be positive')
    model = None
    config = None
    if args.run:
        saved = json.loads((args.run/'config.json').read_text())
        if saved.get('environment_version') != 'acc-road-v2':
            p.error('Road evaluation requires a freshly trained v2 policy')
        sys.path.insert(0, str((args.run/'source').resolve()))
        from stable_baselines3 import PPO
        model = PPO.load(args.run/'best_model.zip', device='cpu')
        config = saved['environment']
    from acc_env import Config, Simulation, baseline, ROADS
    c = Config(**config) if config else Config()
    args.out.mkdir(parents=True, exist_ok=False)
    records = []
    for road in ROADS:
        for scenario in ('constant', 'brake', 'stop_go', 'random'):
            for seed in range(20000, 20000+args.episodes):
                reference = None
                for controller in (('PD', 'PPO') if model else ('PD',)):
                    sim = Simulation(replace(c, road=road))
                    obs = sim.reset(seed, scenario)
                    rows = []
                    while True:
                        action = baseline(sim) if controller == 'PD' else model.predict(obs, deterministic=True)[0]
                        obs, reward, term, trunc, info = sim.step(action)
                        rows.append(dict(**info, reward=reward))
                        if term or trunc:
                            break
                    lead = np.array([r['lead'] for r in rows])
                    if reference is None:
                        reference = lead
                    else:
                        n = min(len(lead), len(reference))
                        np.testing.assert_array_equal(lead[:n], reference[:n])
                    rms = lambda values: float(np.sqrt(np.mean(np.square(values))))
                    records.append(dict(controller=controller, road=road, scenario=scenario, seed=seed,
                        completed=info['success'], collision=info['collision'], violation=info['violation'],
                        termination_cause=info['termination_cause'], duration=info['time'],
                        gap_rmse=rms([r['gap']-r['target'] for r in rows]),
                        speed_rmse=rms([r['ego']-r['lead'] for r in rows]),
                        jerk_rms=rms([r['jerk'] for r in rows]),
                        peak_jerk=max(abs(r['jerk']) for r in rows),
                        acceleration_rms=rms([r['acceleration'] for r in rows]),
                        command_mse=float(np.mean([r['command']**2 for r in rows])),
                        saturation_fraction=float(np.mean([r['saturation'] for r in rows])),
                        min_gap=min(r['gap'] for r in rows), min_ttc=min(r['ttc'] for r in rows),
                        time_below_ttc4=c.dt*sum(r['ttc']<4 for r in rows),
                        episode_return=sum(r['reward'] for r in rows)))
                    if seed == 20000:
                        write_csv(args.out/f'{controller}_{road}_{scenario}.csv', rows)
    write_csv(args.out/'episodes.csv', records)
    summaries = []
    for road in ROADS:
        for controller in (('PD', 'PPO') if model else ('PD',)):
            selected = [r for r in records if r['road']==road and r['controller']==controller]
            summaries.append(dict(road=road, controller=controller, episodes=len(selected),
                **{f'mean_{key}':float(np.mean([r[key] for r in selected])) for key in
                   ('completed','collision','violation','duration','gap_rmse','speed_rmse','jerk_rms','command_mse','saturation_fraction')}))
    write_csv(args.out/'summary.csv', summaries)
    manifest = dict(environment=asdict(c), seeds=list(range(20000,20000+args.episodes)),
                    suite='test', matched_lead_prefixes='passed', trajectories='first seed of each road/profile/controller',
                    model_sha256=hashlib.sha256((args.run/'best_model.zip').read_bytes()).hexdigest() if model else None)
    (args.out/'manifest.json').write_text(json.dumps(manifest, indent=2, allow_nan=False))
    print(f'DONE | episodes={len(records)} | output={args.out}')


def write_csv(path, rows):
    with path.open('w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


if __name__ == '__main__':
    main()
