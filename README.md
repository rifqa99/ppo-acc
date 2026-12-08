# Road-aware ACC research code (v2)

The default following target is **5 + 1.5 × ego speed** in metres (speed in m/s), shared by PPO and PD. `--fixed-gap 20` selects an optional manuscript-continuity comparison. A constant 20 m target is not the primary protocol.

## Setup and use

```bash
pip install -r requirements.txt
python -m unittest discover -v
python train.py --road flat --steps 200000 --seed 123 --root runs --name nominal_seed123
python train.py --road randomized --steps 200000 --seed 123 --root runs --name randomized_seed123
python road_evaluate.py --run runs/randomized_seed123 --out results/randomized_seed123
python road_evaluate.py --out results/pd_only
```

In Colab, mount Google Drive before training. The default output root there is `/content/drive/MyDrive/Makale_ACC`. Run the commands from the extracted code folder. Training uses CPU, one Torch thread, deterministic algorithms, source snapshots, configuration, and package versions. PPO may round the requested interaction budget up to a complete rollout; actual steps are recorded.

Use `road_evaluate.py` for the new road-condition tests. The older comparison scripts are retained for pilot-run inspection. Their four-profile validation comparison is not the new seven-road evaluation.

## Changes and assumptions

- Flat, uphill, downhill, sinusoidal variable grade, wet, gravel, and combined variable-grade/wet conditions.
- Force-equivalent acceleration balance includes aerodynamic drag, rolling resistance, gravity, actuator lag, and friction-limited traction/braking. Acceleration requests are converted to force by the configured mass.
- Grade is rise/run. Pilot assumptions: mass 1500 kg, dry friction 0.9, wet 0.3, gravel 0.5, nominal slope magnitude 0.05, rolling coefficient 0.012 (gravel 0.03), drag area 0.65 square metres. These are configurable experimental assumptions, not calibrated vehicle or measured surface values. Source and calibrate before publication.
- The lead vehicle follows a prescribed kinematic trajectory; road physics applies to the ego vehicle. This is an exogenous traffic reference, not a two-vehicle drivetrain model.
- Forward-only motion; speed is clamped to [0, 40] m/s. No rollback model, tyre slip dynamics, or emergency safety shield.
- Five observations retained. Grade/friction and lead intentions are hidden. Acceleration observation is clipped to [-1,1]; physical acceleration remains unmodified in logs.
- Realised jerk, command, actuator response, traction, road parameters and saturation recorded separately.
- A gap below 4 m terminates as a safety-buffer failure. Physical overlap (gap <= 0) has a separate collision flag. Because episodes stop at the buffer, collision rate is censored and must never be presented alone as proof of safety.
- Full reward plus independently trainable no-TTC, no-comfort and symmetric-distance ablations (`--reward-variant`). Effort reward remains a squared realised-acceleration proxy; evaluation also reports command MSE. Neither is fuel consumption.

## Evaluation protocol

Training reset seeds differ from validation seeds 10000–10004 and test seeds starting at 20000. Validation runs all seven roads and four profiles (140 episodes), choosing the best mean-return checkpoint. Randomized training samples a road family at episode reset; parameter ranges and profile families are shared with evaluation. This implementation therefore tests unseen seed realisations, not held-out road combinations or extrapolation. Such holdouts remain a later protocol extension.

The default final test is 25 seeds × four profiles = 100 episodes per road. PD and PPO use identical initial states and exogenous lead trajectories, checked on their shared prefix. CSV outputs include duration, termination cause, tracking, comfort, TTC exposure, saturation and command effort. First-seed trajectories are saved for each combination. Other episode metrics are retained in episodes.csv. Report failures and duration with RMSE; early termination biases averages. Multiple policy seeds must be analysed as training replications, not pooled as independent episode replications.

Old checkpoints require retraining because dynamics changed, even though observation dimension remains five. Do not mix old and new results. PD gains are existing pilot gains, not newly tuned. MPC, parameter calibration, PD tuning, held-out parameter combinations, multi-seed aggregation and final publication experiments remain future work.

## Verification in this revision

10 simulator unit checks passed. A 28-episode PD smoke suite covered every road/profile pair. This checks execution and physical directionality, not controller superiority. PPO training validation depends on installation of Gymnasium, Torch and Stable-Baselines3; see VALIDATION.md for the actual verification status. No manuscript results have been replaced with unrun experiments.
