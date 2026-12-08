"""Reproducible PPO training with fixed validation and automatic saving."""

import argparse
import csv
import hashlib
import json
import os
import platform
import random
import subprocess
import sys
import traceback
from dataclasses import asdict
from datetime import datetime, timezone
from pathlib import Path

# Set Python's hash seed before importing the training libraries.
# Re-execute once if the requested setting is not already active.
if __name__ == "__main__":
    bootstrap = argparse.ArgumentParser(add_help=False)
    bootstrap.add_argument("--seed", type=int, default=42)
    bootstrap_args, _ = bootstrap.parse_known_args()

    if not 0 <= bootstrap_args.seed < 2**32:
        bootstrap.error("--seed must be between 0 and 2**32 - 1")

    requested_seed = str(bootstrap_args.seed)

    if os.environ.get("PYTHONHASHSEED") != requested_seed:
        os.environ["PYTHONHASHSEED"] = requested_seed
        os.execv(sys.executable, [sys.executable, *sys.argv])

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
from stable_baselines3.common.logger import CSVOutputFormat, KVWriter, Logger
from stable_baselines3.common.monitor import Monitor

from gym_env import ACCEnv
from acc_env import Config, ROADS, ENVIRONMENT_VERSION


VALIDATION_SEEDS = (10000, 10001, 10002, 10003, 10004)
VALIDATION_SCENARIOS = ("constant", "brake", "stop_go", "random")

SOURCE_DIR = Path(__file__).resolve().parent


class Tee:
    """Write console output to both the terminal and a log file."""

    def __init__(self, terminal, log_file):
        self.terminal = terminal
        self.log_file = log_file

    def write(self, text):
        self.terminal.write(text)
        self.log_file.write(text)
        self.flush()
        return len(text)

    def flush(self):
        self.terminal.flush()
        self.log_file.flush()

    def isatty(self):
        return False


class LineOutputFormat(KVWriter):
    """Print one text line per PPO logging update."""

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


def save_json(path, data):
    path.write_text(
        json.dumps(data, indent=2, allow_nan=False),
        encoding="utf-8",
    )


def append_csv(path, rows):
    new_file = not path.exists()

    with path.open("a", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))

        if new_file:
            writer.writeheader()

        writer.writerows(rows)


def git_output(*arguments):
    try:
        return subprocess.check_output(
            ["git", *arguments],
            cwd=SOURCE_DIR,
            stderr=subprocess.DEVNULL,
            text=True,
        ).strip()
    except (OSError, subprocess.CalledProcessError):
        return None


def set_seeds(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)


def save_experiment_setup(run_dir, args):
    """Archive the actual source files, not only the Git commit."""
    snapshot = run_dir / "source"
    snapshot.mkdir()

    hashes = {}

    candidates = set(SOURCE_DIR.glob("*.py"))
    candidates.update(SOURCE_DIR.glob("requirements*.txt"))
    candidates.update(SOURCE_DIR.glob("*.md"))

    for file in sorted(candidates):
        content = file.read_bytes()
        (snapshot / file.name).write_bytes(content)
        hashes[file.name] = hashlib.sha256(content).hexdigest()

    save_json(run_dir / "source_hashes.json", hashes)

    packages = subprocess.check_output(
        [sys.executable, "-m", "pip", "freeze"],
        text=True,
    )
    (run_dir / "requirements-lock.txt").write_text(
        packages,
        encoding="utf-8",
    )

    save_json(
        run_dir / "metadata.json",
        {
            "started_utc": datetime.now(timezone.utc).isoformat(),
            "command": [sys.executable, *sys.argv],
            "source_directory": str(SOURCE_DIR),
            "git_commit": git_output("rev-parse", "HEAD"),
            "git_status": git_output("status", "--porcelain"),
            "python": sys.version,
            "platform": platform.platform(),
            "processor": platform.processor(),
            "python_hash_seed": os.environ.get("PYTHONHASHSEED"),
            "training_seed": args.seed,
            "versions": {
                "numpy": np.__version__,
                "torch": str(torch.__version__),
                "gymnasium": gymnasium.__version__,
                "stable_baselines3": stable_baselines3.__version__,
            },
        },
    )


class FixedValidationCallback(BaseCallback):
    """Evaluate the same 140 episodes and save the best mean-return model."""

    def __init__(self, run_dir, eval_freq, config=None):
        super().__init__(verbose=0)

        self.run_dir = run_dir
        self.eval_freq = eval_freq
        self.env = ACCEnv(config)
        self.best_reward = -float("inf")
        self.last_eval_step = None

    def evaluate_suite(self):
        records = []

        for road, scenario in ((road, scenario) for road in ROADS for scenario in VALIDATION_SCENARIOS):
            for seed in VALIDATION_SEEDS:
                observation, _ = self.env.reset(
                    seed=seed,
                    options={"scenario": scenario, "road": road},
                )

                total_reward = 0.0
                errors = []
                jerks = []
                minimum_gap = float("inf")
                minimum_ttc = float("inf")

                while True:
                    action, _ = self.model.predict(
                        observation,
                        deterministic=True,
                    )

                    observation, reward, terminated, truncated, info = (
                        self.env.step(action)
                    )

                    total_reward += float(reward)
                    errors.append(info["gap"] - info["target"])
                    jerks.append(info["jerk"])
                    minimum_gap = min(minimum_gap, info["gap"])
                    minimum_ttc = min(minimum_ttc, info["ttc"])

                    if terminated or truncated:
                        break

                records.append(
                    {
                        "training_timesteps": int(self.num_timesteps),
                        "scenario": scenario,
                        "road": road,
                        "reset_seed": seed,
                        "episode_reward": total_reward,
                        "episode_steps": len(errors),
                        "duration_seconds": float(info["time"]),
                        "success": bool(info["success"]),
                        "violation": bool(info["violation"]),
                        "lost": bool(info["lost"]),
                        "gap_rmse": float(
                            np.sqrt(np.mean(np.square(errors)))
                        ),
                        "jerk_rms": float(
                            np.sqrt(np.mean(np.square(jerks)))
                        ),
                        "minimum_gap": float(minimum_gap),
                        "minimum_ttc": float(minimum_ttc),
                    }
                )

        def mean_of(key):
            return float(np.mean([row[key] for row in records]))

        summary = {
            "training_timesteps": int(self.num_timesteps),
            "episodes": len(records),
            "mean_reward": mean_of("episode_reward"),
            "std_reward": float(
                np.std([row["episode_reward"] for row in records])
            ),
            "success_rate": mean_of("success"),
            "violation_rate": mean_of("violation"),
            "lost_rate": mean_of("lost"),
            "mean_duration_seconds": mean_of("duration_seconds"),
            "mean_gap_rmse": mean_of("gap_rmse"),
            "mean_jerk_rms": mean_of("jerk_rms"),
        }

        append_csv(self.run_dir / "validation_episodes.csv", records)
        append_csv(self.run_dir / "validation_summary.csv", [summary])

        is_best = summary["mean_reward"] > self.best_reward

        if is_best:
            self.best_reward = summary["mean_reward"]
            self.model.save(self.run_dir / "best_model")
            save_json(self.run_dir / "best_validation.json", summary)

        print(
            f"VALID | steps={self.num_timesteps}"
            f" | reward={summary['mean_reward']:.2f}"
            f" | completed={summary['success_rate']:.0%}"
            f" | violation={summary['violation_rate']:.0%}"
            f" | lost={summary['lost_rate']:.0%}"
            f" | duration={summary['mean_duration_seconds']:.1f}s"
            f" | gap_rmse={summary['mean_gap_rmse']:.3f}m"
            f" | jerk_rms={summary['mean_jerk_rms']:.3f}"
            f" | best={'yes' if is_best else 'no'}",
            flush=True,
        )

        self.last_eval_step = int(self.num_timesteps)

    def _on_training_start(self):
        self.evaluate_suite()

    def _on_step(self):
        if self.n_calls % self.eval_freq == 0:
            self.evaluate_suite()
        return True

    def _on_training_end(self):
        if self.last_eval_step != self.num_timesteps:
            self.evaluate_suite()

    def close(self):
        self.env.close()


def run_training(args, run_dir):
    save_experiment_setup(run_dir, args)
    set_seeds(args.seed)

    config = Config(road=args.road, fixed_gap=args.fixed_gap, reward_variant=args.reward_variant)
    checking_env = ACCEnv(config)

    try:
        check_env(checking_env)
    finally:
        checking_env.close()

    # The checker must not affect the subsequent training RNG sequence.
    set_seeds(args.seed)

    env = Monitor(
        ACCEnv(config),
        filename=str(run_dir / "training.monitor.csv"),
    )

    validation = FixedValidationCallback(run_dir, args.eval_freq, config)

    parameters = {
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
            "net_arch": {"pi": [64, 64], "vf": [64, 64]},
        },
    }

    save_json(
        run_dir / "config.json",
        {
            "environment": asdict(env.unwrapped.sim.c),
            "environment_version": ENVIRONMENT_VERSION,
            "training_seed": args.seed,
            "requested_timesteps": args.steps,
            "device": "cpu",
            "torch_threads": 1,
            "deterministic_algorithms": True,
            "validation_seeds": list(VALIDATION_SEEDS),
            "validation_scenarios": list(VALIDATION_SCENARIOS),
            "validation_roads": list(ROADS),
            "selection_metric": "mean_validation_episode_return",
            "eval_freq": args.eval_freq,
            "checkpoint_freq": args.checkpoint_freq,
            "ppo": parameters,
        },
    )

    log_dir = run_dir / "training_logs"
    log_dir.mkdir()

    # Explicit output formats: no SB3 table formatter is installed.
    logger = Logger(
        folder=str(log_dir),
        output_formats=[
            CSVOutputFormat(str(log_dir / "progress.csv")),
            LineOutputFormat(),
        ],
    )

    model = None

    try:
        model = PPO(
            "MlpPolicy",
            env,
            seed=args.seed,
            device="cpu",
            verbose=0,
            **parameters,
        )
        model.set_logger(logger)

        checkpoint = CheckpointCallback(
            save_freq=args.checkpoint_freq,
            save_path=str(run_dir / "checkpoints"),
            name_prefix="ppo",
            verbose=0,
        )

        print(
            f"START | seed={args.seed} | requested_steps={args.steps}"
            f" | device=cpu | validation_episodes=140",
            flush=True,
        )
        print(f"OUTPUT | {run_dir}", flush=True)

        model.learn(
            total_timesteps=args.steps,
            callback=[validation, checkpoint],
        )

        model.save(run_dir / "final_model")

        save_json(
            run_dir / "completion.json",
            {
                "status": "completed",
                "actual_timesteps": int(model.num_timesteps),
                "best_validation_reward": validation.best_reward,
            },
        )

        print(
            f"DONE | actual_steps={model.num_timesteps}"
            f" | best_reward={validation.best_reward:.2f}",
            flush=True,
        )

    except BaseException as error:
        # Best-effort recovery; this is not an exact continuation snapshot.
        if model is not None:
            try:
                model.save(run_dir / "interrupted_model")
            except Exception:
                traceback.print_exc()

        save_json(
            run_dir / "failure.json",
            {
                "status": "interrupted_or_failed",
                "error": repr(error),
                "actual_timesteps": (
                    int(model.num_timesteps) if model is not None else 0
                ),
            },
        )
        raise

    finally:
        env.close()
        validation.close()
        logger.close()


def main():
    default_root = (
        Path("/content/drive/MyDrive/Makale_ACC")
        if Path("/content").exists()
        else SOURCE_DIR / "runs"
    )

    parser = argparse.ArgumentParser()
    parser.add_argument("--road", choices=(*ROADS, "randomized"), default="flat")
    parser.add_argument("--fixed-gap", type=float, default=None, help="Optional constant gap in metres; default is 5 + 1.5*v")
    parser.add_argument("--reward-variant", choices=("full", "no_ttc", "no_comfort", "symmetric"), default="full")
    parser.add_argument("--steps", type=int, default=200000)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--root", type=Path, default=default_root)
    parser.add_argument("--name", default=None)
    parser.add_argument("--eval-freq", type=int, default=10000)
    parser.add_argument("--checkpoint-freq", type=int, default=10000)
    args = parser.parse_args()

    if min(args.steps, args.eval_freq, args.checkpoint_freq) <= 0:
        parser.error("Steps and callback frequencies must be positive")

    if not 0 <= args.seed < 2**32:
        parser.error("--seed must be between 0 and 2**32 - 1")

    # Prevent saving into an ordinary local directory that only looks
    # like a mounted Drive path.
    drive_root = Path("/content/drive")

    if args.root.is_absolute() and drive_root in args.root.parents:
        if not (drive_root / "MyDrive").is_dir():
            parser.error("Mount Google Drive before starting training")

    timestamp = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S_%f")
    name = args.name or f"ppo_seed{args.seed}_{timestamp}"

    if name in (".", "..") or "/" in name or "\\" in name:
        parser.error("--name must be a single folder name")

    run_dir = args.root.expanduser().resolve() / name
    run_dir.mkdir(parents=True, exist_ok=False)

    original_stdout = sys.stdout
    original_stderr = sys.stderr

    with (run_dir / "console.log").open(
        "w", encoding="utf-8", buffering=1
    ) as console_log:
        sys.stdout = Tee(original_stdout, console_log)
        sys.stderr = Tee(original_stderr, console_log)

        try:
            run_training(args, run_dir)
        except BaseException:
            traceback.print_exc()
            raise SystemExit(1)
        finally:
            sys.stdout = original_stdout
            sys.stderr = original_stderr


if __name__ == "__main__":
    main()