"""Compare PPO and PD on the saved experiment's validation suite."""

import argparse
import csv
import hashlib
import json
import shutil
import sys
from dataclasses import asdict
from pathlib import Path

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
    parser.add_argument(
        "--suite",
        choices=("validation", "test"),
        default="validation",
    )
    args = parser.parse_args()

    run_dir = args.run.resolve()
    source_dir = run_dir / "source"
    model_path = run_dir / "best_model.zip"

    if not source_dir.is_dir() or not model_path.is_file():
        parser.error("The run must contain source/ and best_model.zip")

    # Load the environment and PD controller saved with the experiment.
    sys.path.insert(0, str(source_dir))
    from gym_env import ACCEnv
    from acc_env import baseline, Config

    config = json.loads(
        (run_dir / "config.json").read_text(encoding="utf-8")
    )

    scenarios = config["validation_scenarios"]

    if args.suite == "validation":
        seeds = config["validation_seeds"]
    else:
        seeds = list(range(20000, 20100))

    output_dir = run_dir / f"ppo_vs_pd_{args.suite}"
    output_dir.mkdir(exist_ok=False)

    trajectory_dir = output_dir / "trajectories"
    trajectory_dir.mkdir()

    shutil.copy2(
        Path(__file__).resolve(),
        output_dir / "compare_controllers.py",
    )

    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)

    model = PPO.load(model_path, device="cpu")
    env = ACCEnv(Config(**config["environment"]))

    episode_records = []
    initial_observations = {}
    lead_trajectories = {}

    try:
        if asdict(env.sim.c) != config["environment"]:
            raise ValueError(
                "Saved configuration does not match the environment."
            )

        for scenario in scenarios:
            for seed in seeds:
                for controller in ("PD", "PPO"):
                    observation, _ = env.reset(
                        seed=seed,
                        options={"scenario": scenario},
                    )

                    pair = (scenario, seed)

                    if controller == "PD":
                        initial_observations[pair] = observation.copy()
                    else:
                        np.testing.assert_array_equal(
                            observation,
                            initial_observations[pair],
                        )

                    rows = []

                    while True:
                        if controller == "PPO":
                            action, _ = model.predict(
                                observation,
                                deterministic=True,
                            )
                        else:
                            action = baseline(env.sim)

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

                    lead = np.array([row["lead"] for row in rows])

                    if controller == "PD":
                        lead_trajectories[pair] = lead
                    else:
                        # Failed episodes may have different lengths.
                        # Compare their common prefix.
                        reference = lead_trajectories[pair]
                        length = min(len(lead), len(reference))

                        np.testing.assert_array_equal(
                            lead[:length],
                            reference[:length],
                        )

                    errors = np.array(
                        [row["gap"] - row["target"] for row in rows]
                    )
                    jerks = np.array([row["jerk"] for row in rows])
                    speed_errors = np.array(
                        [row["ego"] - row["lead"] for row in rows]
                    )

                    record = {
                        "controller": controller,
                        "scenario": scenario,
                        "seed": seed,
                        "completed": bool(info["success"]),
                        "violation": bool(info["violation"]),
                        "lost": bool(info["lost"]),
                        "duration_seconds": float(info["time"]),
                        "return": float(
                            sum(row["reward"] for row in rows)
                        ),
                        "gap_rmse": float(
                            np.sqrt(np.mean(errors**2))
                        ),
                        "speed_rmse": float(
                            np.sqrt(np.mean(speed_errors**2))
                        ),
                        "jerk_rms": float(
                            np.sqrt(np.mean(jerks**2))
                        ),
                        "peak_absolute_jerk": float(
                            np.max(np.abs(jerks))
                        ),
                        "minimum_gap": float(
                            min(row["gap"] for row in rows)
                        ),
                        "minimum_ttc": float(
                            min(row["ttc"] for row in rows)
                        ),
                    }

                    episode_records.append(record)

                    write_csv(
                        trajectory_dir
                        / f"{controller}_{scenario}_seed{seed}.csv",
                        rows,
                    )

                    print(
                        f"EPISODE | {controller} | {scenario}"
                        f" | seed={seed}"
                        f" | completed={record['completed']}"
                        f" | gap_rmse={record['gap_rmse']:.3f}m"
                        f" | jerk_rms={record['jerk_rms']:.3f}",
                        flush=True,
                    )

        write_csv(output_dir / "episodes.csv", episode_records)

        summaries = []

        for scenario in [*scenarios, "ALL"]:
            for controller in ("PD", "PPO"):
                selected = [
                    row for row in episode_records
                    if row["controller"] == controller
                    and (
                        scenario == "ALL"
                        or row["scenario"] == scenario
                    )
                ]

                def mean_of(key):
                    return float(
                        np.mean([row[key] for row in selected])
                    )

                summary = {
                    "controller": controller,
                    "scenario": scenario,
                    "episodes": len(selected),
                    "completion_rate": mean_of("completed"),
                    "violation_rate": mean_of("violation"),
                    "lost_rate": mean_of("lost"),
                    "mean_duration_seconds": mean_of("duration_seconds"),
                    "mean_return": mean_of("return"),
                    "mean_gap_rmse": mean_of("gap_rmse"),
                    "mean_speed_rmse": mean_of("speed_rmse"),
                    "mean_jerk_rms": mean_of("jerk_rms"),
                    "worst_peak_absolute_jerk": max(
                        row["peak_absolute_jerk"] for row in selected
                    ),
                    "minimum_gap": min(
                        row["minimum_gap"] for row in selected
                    ),
                }
                summaries.append(summary)

                print(
                    f"SUMMARY | {controller} | {scenario}"
                    f" | completed={summary['completion_rate']:.0%}"
                    f" | violation={summary['violation_rate']:.0%}"
                    f" | lost={summary['lost_rate']:.0%}"
                    f" | gap_rmse={summary['mean_gap_rmse']:.3f}m"
                    f" | speed_rmse={summary['mean_speed_rmse']:.3f}m/s"
                    f" | jerk_rms={summary['mean_jerk_rms']:.3f}",
                    flush=True,
                )

        write_csv(output_dir / "summary.csv", summaries)

        metadata = {
            "suite": args.suite,
            "seeds": seeds,
            "scenarios": scenarios,
            "model_sha256": hashlib.sha256(
                model_path.read_bytes()
            ).hexdigest(),
            "initial_state_checks": "passed",
            "lead_trajectory_common_prefix_checks": "passed",
            "numpy_version": np.__version__,
            "torch_version": str(torch.__version__),
            "device": "cpu",
        }

        (output_dir / "comparison.json").write_text(
            json.dumps(metadata, indent=2),
            encoding="utf-8",
        )

        print(f"DONE | saved={output_dir}", flush=True)

    finally:
        env.close()


if __name__ == "__main__":
    main()