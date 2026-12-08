"""Compare saved training and validation histories across three seeds."""

import argparse
import json
import shutil
from datetime import datetime, timezone
from pathlib import Path

import matplotlib
matplotlib.use("Agg")

import matplotlib.pyplot as plt
import pandas as pd


RUN_FOLDERS = {
    42: "ppo_seed42_20261130_113802_732281",
    123: "ppo_seed123_20261130_133522_934228",
    999: "ppo_seed999_20261130_134712_527281",
}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--root",
        type=Path,
        default=Path("/content/drive/MyDrive/Makale_ACC"),
    )
    args = parser.parse_args()

    histories = {}

    # Read and validate inputs before creating the output folder.
    for seed, folder in RUN_FOLDERS.items():
        run_dir = args.root / folder

        config = json.loads(
            (run_dir / "config.json").read_text(encoding="utf-8")
        )

        if config["training_seed"] != seed:
            raise ValueError(f"Unexpected training seed in {run_dir}")

        training = pd.read_csv(
            run_dir / "training_logs" / "progress.csv"
        )
        validation = pd.read_csv(
            run_dir / "validation_summary.csv"
        )

        histories[seed] = {
            "config": config,
            "training": training,
            "validation": validation,
            "run_dir": run_dir,
        }

    # Confirm the main experimental settings are identical.
    reference = histories[42]["config"]

    for seed, history in histories.items():
        for key in (
            "environment",
            "ppo",
            "requested_timesteps",
            "validation_seeds",
            "validation_scenarios",
            "eval_freq",
        ):
            if history["config"][key] != reference[key]:
                raise ValueError(
                    f"Seed {seed} has different settings: {key}"
                )

    timestamp = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
    output_dir = args.root / f"history_comparison_{timestamp}"
    output_dir.mkdir(exist_ok=False)

    shutil.copy2(
        Path(__file__).resolve(),
        output_dir / "compare_histories.py",
    )

    panels = [
        (
            "training",
            "time/total_timesteps",
            "rollout/ep_rew_mean",
            "Training episode return",
            "Mean return",
        ),
        (
            "training",
            "time/total_timesteps",
            "rollout/ep_len_mean",
            "Training episode length",
            "Steps",
        ),
        (
            "validation",
            "training_timesteps",
            "mean_reward",
            "Fixed validation return",
            "Mean return",
        ),
        (
            "validation",
            "training_timesteps",
            "success_rate",
            "Fixed validation completion",
            "Completion rate",
        ),
        (
            "validation",
            "training_timesteps",
            "mean_gap_rmse",
            "Fixed validation distance error",
            "Gap RMSE (m)",
        ),
        (
            "validation",
            "training_timesteps",
            "mean_jerk_rms",
            "Fixed validation jerk",
            "Jerk RMS (m/s³)",
        ),
    ]

    fig, axes = plt.subplots(3, 2, figsize=(14, 12))

    for ax, (kind, x, y, title, ylabel) in zip(
        axes.flat, panels
    ):
        for seed, history in histories.items():
            points = history[kind][[x, y]].dropna()

            ax.plot(
                points[x],
                points[y],
                label=f"Seed {seed}",
                marker="o" if kind == "validation" else None,
                markersize=3,
                linewidth=1.5,
            )

        ax.set_title(title)
        ax.set_xlabel("Training timesteps")
        ax.set_ylabel(ylabel)
        ax.grid(alpha=0.3)
        ax.legend()
        ax.ticklabel_format(axis="x", style="plain", useOffset=False)

        if y == "success_rate":
            ax.set_ylim(-0.03, 1.03)

    fig.tight_layout()
    fig.savefig(output_dir / "histories.png", dpi=180)
    plt.close(fig)

    summaries = []

    for seed, history in histories.items():
        validation = history["validation"]
        best = validation.loc[validation["mean_reward"].idxmax()]
        final = validation.iloc[-1]

        summary = {
            "seed": seed,
            "best_validation_step": int(best["training_timesteps"]),
            "best_validation_reward": float(best["mean_reward"]),
            "best_completion_rate": float(best["success_rate"]),
            "best_gap_rmse": float(best["mean_gap_rmse"]),
            "best_jerk_rms": float(best["mean_jerk_rms"]),
            "final_validation_step": int(final["training_timesteps"]),
            "final_validation_reward": float(final["mean_reward"]),
            "final_completion_rate": float(final["success_rate"]),
            "final_gap_rmse": float(final["mean_gap_rmse"]),
            "final_jerk_rms": float(final["mean_jerk_rms"]),
        }
        summaries.append(summary)

        print(
            f"HISTORY | seed={seed}"
            f" | best_step={summary['best_validation_step']}"
            f" | best_reward={summary['best_validation_reward']:.2f}"
            f" | best_gap_rmse={summary['best_gap_rmse']:.3f}m"
            f" | final_reward={summary['final_validation_reward']:.2f}"
            f" | final_gap_rmse={summary['final_gap_rmse']:.3f}m",
            flush=True,
        )

    pd.DataFrame(summaries).to_csv(
        output_dir / "summary.csv", index=False
    )

    for kind in ("training", "validation"):
        combined = pd.concat(
            [
                history[kind].assign(training_seed=seed)
                for seed, history in histories.items()
            ],
            ignore_index=True,
        )
        combined.to_csv(
            output_dir / f"combined_{kind}.csv",
            index=False,
        )

    print(f"DONE | saved={output_dir}", flush=True)


if __name__ == "__main__":
    main()