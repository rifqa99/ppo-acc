"""Inspect a saved policy on its fixed validation suite."""

import argparse
import csv
import hashlib
import json
import shutil
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import torch
from stable_baselines3 import PPO


def write_csv(path, rows):
    with path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--run", type=Path, required=True)
    args = parser.parse_args()

    run_dir = args.run.resolve()
    source_dir = run_dir / "source"
    model_path = run_dir / "best_model.zip"

    if not source_dir.is_dir() or not model_path.is_file():
        parser.error("The run must contain source/ and best_model.zip")

    # Import the environment saved with this experiment.
    sys.path.insert(0, str(source_dir))
    from gym_env import ACCEnv

    config = json.loads(
        (run_dir / "config.json").read_text(encoding="utf-8")
    )

    seeds = config["validation_seeds"]
    scenarios = config["validation_scenarios"]

    output_dir = run_dir / "validation_inspection"
    output_dir.mkdir(exist_ok=False)

    shutil.copy2(
        Path(__file__).resolve(),
        output_dir / "inspect_policy.py",
    )

    (output_dir / "inspection.json").write_text(
        json.dumps(
            {
                "model": str(model_path),
                "model_sha256": hashlib.sha256(
                    model_path.read_bytes()
                ).hexdigest(),
                "validation_seeds": seeds,
                "validation_scenarios": scenarios,
                "deterministic_actions": True,
                "device": "cpu",
            },
            indent=2,
        ),
        encoding="utf-8",
    )

    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)

    model = PPO.load(model_path, device="cpu")
    env = ACCEnv()
    summaries = []

    try:
        # Refuse to silently inspect a different environment configuration.
        from dataclasses import asdict

        if asdict(env.sim.c) != config["environment"]:
            raise ValueError(
                "Saved environment configuration does not match ACCEnv."
            )

        for scenario in scenarios:
            for seed in seeds:
                observation, _ = env.reset(
                    seed=seed,
                    options={"scenario": scenario},
                )

                rows = []

                while True:
                    action, _ = model.predict(
                        observation,
                        deterministic=True,
                    )

                    observation, reward, terminated, truncated, info = (
                        env.step(action)
                    )

                    rows.append(
                        {
                            **info,
                            "action": float(np.asarray(action).item()),
                            "reward": float(reward),
                        }
                    )

                    if terminated or truncated:
                        break

                filename = f"{scenario}_seed{seed}"
                write_csv(output_dir / f"{filename}.csv", rows)

                errors = np.array(
                    [row["gap"] - row["target"] for row in rows]
                )
                jerks = np.array([row["jerk"] for row in rows])

                summary = {
                    "scenario": scenario,
                    "seed": seed,
                    "completed": bool(info["success"]),
                    "violation": bool(info["violation"]),
                    "lost": bool(info["lost"]),
                    "duration_seconds": float(info["time"]),
                    "reward": float(sum(row["reward"] for row in rows)),
                    "gap_rmse": float(np.sqrt(np.mean(errors**2))),
                    "minimum_gap": float(
                        min(row["gap"] for row in rows)
                    ),
                    "jerk_rms": float(np.sqrt(np.mean(jerks**2))),
                    "maximum_absolute_jerk": float(
                        np.max(np.abs(jerks))
                    ),
                }
                summaries.append(summary)

                times = [row["time"] for row in rows]
                fig, axes = plt.subplots(
                    4, 1, figsize=(10, 10), sharex=True
                )

                for key in ("gap", "target"):
                    axes[0].plot(
                        times,
                        [row[key] for row in rows],
                        label=key,
                    )

                axes[0].axhline(
                    env.sim.c.min_gap,
                    color="red",
                    linestyle="--",
                    label="minimum gap",
                )

                for key in ("ego", "lead"):
                    axes[1].plot(
                        times,
                        [row[key] for row in rows],
                        label=key,
                    )

                axes[2].plot(
                    times,
                    [row["acceleration"] for row in rows],
                    label="ego acceleration",
                )

                axes[3].plot(times, jerks, label="ego jerk")

                labels = (
                    "Gap (m)",
                    "Speed (m/s)",
                    "Acceleration (m/s²)",
                    "Jerk (m/s³)",
                )

                for ax, label in zip(axes, labels):
                    ax.set_ylabel(label)
                    ax.grid(alpha=0.3)
                    ax.legend()

                axes[-1].set_xlabel("Time (s)")
                fig.suptitle(
                    f"{scenario} | seed={seed}"
                    f" | completed={summary['completed']}"
                )
                fig.tight_layout()
                fig.savefig(
                    output_dir / f"{filename}.png",
                    dpi=160,
                )
                plt.close(fig)

                print(
                    f"INSPECT | scenario={scenario} | seed={seed}"
                    f" | completed={summary['completed']}"
                    f" | duration={summary['duration_seconds']:.1f}s"
                    f" | gap_rmse={summary['gap_rmse']:.3f}m"
                    f" | min_gap={summary['minimum_gap']:.3f}m"
                    f" | jerk_rms={summary['jerk_rms']:.3f}",
                    flush=True,
                )

        write_csv(output_dir / "summary.csv", summaries)

        completed = sum(row["completed"] for row in summaries)
        print(
            f"DONE | completed={completed}/{len(summaries)}"
            f" | saved={output_dir}",
            flush=True,
        )

    finally:
        env.close()


if __name__ == "__main__":
    main()