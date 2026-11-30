"""Train reproducible PPO with a fixed validation suite.

All outputs are saved under --out.
For Colab, pass a Google Drive directory through --out.

Checkpoints support model recovery, but are not exact snapshots of
the environment and all random-generator states for seamless resumption.
"""

import argparse
import csv
import json
import platform
import random
import subprocess
import sys
from dataclasses import asdict
from pathlib import Path

import gymnasium
import numpy as np
import stable_baselines3
import torch

from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import (
    BaseCallback,
    CheckpointCallback,
)
from stable_baselines3.common.env_checker import check_env
from stable_baselines3.common.logger import (
    KVWriter,
    Logger,
    configure,
)
from stable_baselines3.common.monitor import Monitor

from gym_env import ACCEnv


VALIDATION_SEEDS = (10000, 10001, 10002, 10003, 10004)
VALIDATION_SCENARIOS = ("constant", "brake", "stop_go", "random")


def set_random_seeds(seed):
    """Configure deterministic CPU training."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)


def get_git_commit():
    """Return the source repository commit when available."""
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "HEAD"],
            cwd=Path(__file__).resolve().parent,
            stderr=subprocess.DEVNULL,
            text=True,
        ).strip()
    except (OSError, subprocess.CalledProcessError):
        return None

class LineOutputFormat(KVWriter):
    """Print one compact line whenever PPO dumps its training metrics."""

    def write(self, key_values, key_excluded, step=0):
        fields = [
            ("time/total_timesteps", "steps", ".0f"),
            ("rollout/ep_rew_mean", "reward", ".2f"),
            ("rollout/ep_len_mean", "ep_len", ".1f"),
            ("train/approx_kl", "kl", ".5f"),
            ("train/clip_fraction", "clip", ".3f"),
            ("train/entropy_loss", "entropy_loss", ".3f"),
            ("train/value_loss", "value_loss", ".2f"),
            ("train/explained_variance", "expl_var", ".3f"),
            ("train/std", "action_std", ".3f"),
            ("time/fps", "fps", ".0f"),
        ]

        parts = []

        for key, label, number_format in fields:
            if key not in key_values:
                continue

            if "stdout" in key_excluded.get(key, ()):
                continue

            value = float(key_values[key])
            parts.append(f"{label}={value:{number_format}}")

        if parts:
            print("TRAIN | " + " | ".join(parts), flush=True)

    def close(self):
        pass


class FixedValidationCallback(BaseCallback):
    """Evaluate identical scenarios and seeds at every checkpoint.

    Select the best model by mean episode return.
    Evaluation uses deterministic actions and never steps the training
    environment.
    """

    def __init__(self, output_dir, eval_freq=10000, verbose=1):
        super().__init__(verbose=verbose)

        self.output_dir = Path(output_dir)
        self.eval_freq = eval_freq
        self.best_mean_reward = -np.inf
        self.last_eval_step = None

        self.validation_env = ACCEnv()
        self.summary_path = self.output_dir / "validation_summary.csv"
        self.episodes_path = self.output_dir / "validation_episodes.csv"

    @staticmethod
    def append_rows(path, rows):
        """Append records, creating the CSV header on first use."""
        write_header = not path.exists()

        with path.open("a", newline="", encoding="utf-8") as file:
            writer = csv.DictWriter(file, fieldnames=list(rows[0]))

            if write_header:
                writer.writeheader()

            writer.writerows(rows)

    def evaluate_suite(self):
        records = []

        for scenario in VALIDATION_SCENARIOS:
            for seed in VALIDATION_SEEDS:
                # Resetting with the same seed reproduces the same
                # initial state and lead-vehicle acceleration schedule.
                observation, _ = self.validation_env.reset(
                    seed=seed,
                    options={"scenario": scenario},
                )

                total_reward = 0.0
                squared_errors = []
                squared_jerks = []
                minimum_gap = float("inf")
                minimum_ttc = float("inf")
                episode_steps = 0

                while True:
                    action, _ = self.model.predict(
                        observation,
                        deterministic=True,
                    )

                    observation, reward, terminated, truncated, info = (
                        self.validation_env.step(action)
                    )

                    total_reward += float(reward)
                    episode_steps += 1

                    error = info["gap"] - info["target"]
                    squared_errors.append(error**2)
                    squared_jerks.append(info["jerk"]**2)

                    minimum_gap = min(minimum_gap, info["gap"])
                    minimum_ttc = min(minimum_ttc, info["ttc"])

                    if terminated or truncated:
                        break

                records.append(
                    {
                        "training_timesteps": int(self.num_timesteps),
                        "scenario": scenario,
                        "reset_seed": seed,
                        "episode_reward": total_reward,
                        "episode_steps": episode_steps,
                        "duration_seconds": float(info["time"]),
                        "success": bool(info["success"]),
                        "violation": bool(info["violation"]),
                        "lost": bool(info["lost"]),
                        "gap_rmse": float(
                            np.sqrt(np.mean(squared_errors))
                        ),
                        "jerk_rms": float(
                            np.sqrt(np.mean(squared_jerks))
                        ),
                        "minimum_gap": float(minimum_gap),
                        "minimum_ttc": float(minimum_ttc),
                    }
                )

        mean_reward = float(
            np.mean([row["episode_reward"] for row in records])
        )

        summary = {
            "training_timesteps": int(self.num_timesteps),
            "episodes": len(records),
            "mean_reward": mean_reward,
            "std_reward": float(
                np.std([row["episode_reward"] for row in records])
            ),
            "success_rate": float(
                np.mean([row["success"] for row in records])
            ),
            "violation_rate": float(
                np.mean([row["violation"] for row in records])
            ),
            "lost_rate": float(
                np.mean([row["lost"] for row in records])
            ),
            "mean_gap_rmse": float(
                np.mean([row["gap_rmse"] for row in records])
            ),
            "mean_jerk_rms": float(
                np.mean([row["jerk_rms"] for row in records])
            ),
        }

        self.append_rows(self.episodes_path, records)
        self.append_rows(self.summary_path, [summary])

        self.logger.record("validation/mean_reward", mean_reward)
        self.logger.record(
            "validation/success_rate", summary["success_rate"]
        )
        self.logger.record(
            "validation/mean_gap_rmse", summary["mean_gap_rmse"]
        )
        self.logger.record(
            "validation/mean_jerk_rms", summary["mean_jerk_rms"]
        )

        if mean_reward > self.best_mean_reward:
            self.best_mean_reward = mean_reward
            self.model.save(self.output_dir / "best_model")

            (self.output_dir / "best_validation.json").write_text(
                json.dumps(summary, indent=2),
                encoding="utf-8",
            )

        self.last_eval_step = int(self.num_timesteps)

        if self.verbose:
            print(
                f"\nFixed validation at {self.num_timesteps} steps: "
                f"reward={mean_reward:.2f}, "
                f"success={summary['success_rate']:.1%}, "
                f"gap RMSE={summary['mean_gap_rmse']:.3f} m",
                flush=True,
            )

    def _on_training_start(self):
        # Establish the untrained policy's validation performance.
        self.evaluate_suite()

    def _on_step(self):
        if self.n_calls % self.eval_freq == 0:
            self.evaluate_suite()

        return True

    def _on_training_end(self):
        # Evaluate the final policy even if its step count does not
        # coincide with a scheduled evaluation.
        if self.last_eval_step != self.num_timesteps:
            self.evaluate_suite()

    def close(self):
        self.validation_env.close()


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument("--steps", type=int, default=200000)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--out", type=Path, default=Path("runs/ppo"))
    parser.add_argument("--eval-freq", type=int, default=10000)
    parser.add_argument("--checkpoint-freq", type=int, default=10000)

    args = parser.parse_args()

    if args.steps <= 0:
        parser.error("--steps must be positive")

    if args.eval_freq <= 0 or args.checkpoint_freq <= 0:
        parser.error("Evaluation and checkpoint frequencies must be positive")

    if not 0 <= args.seed < 2**32:
        parser.error("--seed must be between 0 and 2**32 - 1")

    # A fresh output directory prevents accidental mixing of experiments.
    args.out.mkdir(parents=True, exist_ok=False)

    set_random_seeds(args.seed)

    # Use a separate instance for interface checks.
    checking_env = ACCEnv()

    try:
        check_env(checking_env)
    finally:
        checking_env.close()

    # Reset global generators after the environment checker.
    set_random_seeds(args.seed)

    training_env = Monitor(
        ACCEnv(),
        filename=str(args.out / "training.monitor.csv"),
    )

    ppo_parameters = {
        "n_steps": 1024,
        "batch_size": 64,
        "n_epochs": 10,
        "learning_rate": 3e-4,
        "gamma": 0.99,
        "gae_lambda": 0.95,
        "clip_range": 0.2,
        "ent_coef": 0.0,
        "vf_coef": 0.5,
        "max_grad_norm": 0.5,
        "policy_kwargs": {
            "net_arch": {
                "pi": [64, 64],
                "vf": [64, 64],
            }
        },
    }

    config = {
        "environment": asdict(training_env.unwrapped.sim.c),
        "requested_timesteps": args.steps,
        "training_seed": args.seed,
        "validation_seeds": list(VALIDATION_SEEDS),
        "validation_scenarios": list(VALIDATION_SCENARIOS),
        "validation_selection_metric": "mean_episode_reward",
        "eval_freq": args.eval_freq,
        "checkpoint_freq": args.checkpoint_freq,
        "device": "cpu",
        "torch_threads": 1,
        "deterministic_algorithms": True,
        "ppo": ppo_parameters,
        "versions": {
            "python": sys.version,
            "numpy": np.__version__,
            "torch": torch.__version__,
            "gymnasium": gymnasium.__version__,
            "stable_baselines3": stable_baselines3.__version__,
        },
        "platform": platform.platform(),
        "git_commit": get_git_commit(),
    }

    (args.out / "config.json").write_text(
        json.dumps(config, indent=2),
        encoding="utf-8",
    )

    validation = FixedValidationCallback(
        output_dir=args.out,
        eval_freq=args.eval_freq,
    )

    checkpoint = CheckpointCallback(
        save_freq=args.checkpoint_freq,
        save_path=str(args.out / "checkpoints"),
        name_prefix="ppo",
    )

    try:
        model = PPO(
            "MlpPolicy",
            training_env,
            seed=args.seed,
            device="cpu",
            verbose=1,
            **ppo_parameters,
        )

        model.set_logger(
            configure(
                str(args.out / "training_logs"),
                ["stdout", "csv"],
            )
        )

        model.learn(
            total_timesteps=args.steps,
            callback=[validation, checkpoint],
        )

        model.save(args.out / "final_model")

        (args.out / "completion.json").write_text(
            json.dumps(
                {
                    "status": "completed",
                    "actual_timesteps": int(model.num_timesteps),
                    "best_validation_reward": validation.best_mean_reward,
                },
                indent=2,
            ),
            encoding="utf-8",
        )

    finally:
        training_env.close()
        validation.close()


if __name__ == "__main__":
    main()