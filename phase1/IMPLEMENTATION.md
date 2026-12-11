# Phase 1 implementation on the UiA workspace

The project runs from `/home/coder/simulations/phase1` on the 1 TiB Ceph mount at `/home/coder`. The mount was verified with `findmnt`. Persistence across a Coder workspace restart remains untested.

## Server and renderer

- The H100 80 GB HBM3 was idle at the start. Driver 595.91.07 exposes CUDA 13.2. The project Python completed an allocation, device fill and host readback through the CUDA driver. The classifier runs on the CPU. The container cgroup limits were 28 CPUs and 256 GiB of memory.
- The provided launcher is `/usr/local/bin/isaaclab`, pointing at Isaac Lab 2.3.2 in `/workspace/isaaclab` at commit `37ddf626871758333d6ed89cf64ad702aef127d0`. The first failing checklist command was `python3 -c …`, which returned `python3: command not found`. The launcher probe `TERM=xterm timeout 15 isaaclab -p -c '…'` separately returned `Unable to find any Python executable at path: '/workspace/isaaclab/_isaac_sim/python.sh'`. `namei` reported permission denied under `/isaac-sim`. The checkout registers `Isaac-Velocity-Flat-G1-v0` but its controller and simulator were never launched.
- The isolated Isaac Lab 3.0.0 wheel dry run resolved Newton, MJWarp and CUDA PyTorch. Coder CLI returned `You are not logged in`, so the deadline, charging rules and remaining credits are unverified. The dry run proposed downloading 178 packages. The installation and Newton tests remain pending. The shared installation and drivers were left intact. [Isaac Lab installation](https://isaac-sim.github.io/IsaacLab/v3.0.0/source/isaaclab/installation.html)
- The detached remote tmux test wrote all 12 timestamps. An actual eduVPN disconnect and reconnect still needs verification from the client. See `runs/m0/reconnect-test.log`.
- The fallback used MuJoCo 3.3.7 with EGL and Python 3.12.16. The renderer produced five changing 320 × 240 RGB and depth frames. Center-pixel depth matched camera-axis ray intersections within 1.1 mm. The sampled workspace-wide GPU memory peak was 160 MiB and recording plus validation took 0.24 s inside Python. The far-plane background accounts for the largest depth values. Only RGB was collected for the classifier dataset. See `runs/m0/camera.json`, `camera_sample.npz` and `camera-gpu.csv`.

## Reproduce the fallback

From the project root, run the following in the remote session. Choose a fresh model output directory if repeating training from scratch.

```bash
uv python install 3.12.16
uv venv --python 3.12.16
uv pip sync requirements.lock
bash smoke.sh
bash run_camera.sh

set -e -o pipefail
export MUJOCO_GL=egl OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
.venv/bin/python collect.py runs/data 2>&1 | tee runs/collection.log
dataset=$(tail -n 1 runs/collection.log)
run_dir=runs/reproduction
mkdir -p "$run_dir"

.venv/bin/python recognize.py "$dataset" "$run_dir" --epochs 2 --validation-only 2>&1 | tee "$run_dir/train.log"
.venv/bin/python recognize.py "$dataset" "$run_dir" --epochs 80 --resume --validation-only 2>&1 | tee -a "$run_dir/train.log"
.venv/bin/python recognize.py "$dataset" "$run_dir" --epochs 80 --resume 2>&1 | tee -a "$run_dir/train.log"
.venv/bin/python response.py "$dataset" "$run_dir/feedback.pkl" "$run_dir/replay"
```

The checkpoint contains the model, Adam optimizer state, epoch and random state. Adam uses the configured constant learning rate. Training atomically replaces the checkpoint and retains the preceding epoch in `*.previous.pkl`. Use `--resume` with the same dataset and a total epoch target. An equal target evaluates without advancing training. Load only checkpoints from a trusted run. The collector reuses validated episode files in the same content-versioned directory and atomically publishes the manifest after all matched renders pass validation.

## Data and evaluation

- The permitted sample uses original procedural capsule figures with no external human motion clips or restricted PEM material. The manifest records 18 generated source variants, all accepted for pipeline debugging, with one variant per activity in each split. There are no real person IDs. Shared generators across splits limit independence, and the chair and floor poses are approximations.
- Each source variant has a stand, walk and turn render, for 54 episodes at 15 Hz, with matching human world coordinates across the three renders. Simulated time starts at zero. Camera transforms map MuJoCo camera coordinates into world coordinates. Camera axes point right, up and backward. Intrinsics use pixel coordinates with their origin at the upper left. The visibility fields are joint-based proxies for in-frame coverage and occlusion by room geometry. Body self-occlusion remains unmeasured.
- All baselines use the same eight-frame causal history at a two-frame stride. The rotation baseline integrates scripted yaw rate and warps past images to the current orientation. Translation, parallax and newly revealed regions remain uncompensated. Feedback adds yaw rate and world-frame acceleration derived from the scripted trajectory. The delayed ablation shifts those channels by eight samples, approximately 0.53 s. G1 joint signals and simulated G1 IMU observations remain unavailable.
- The classifier receives images and the configured feedback channels. Exact camera and human pose, source IDs, and onset and rest labels are reserved for validation and scoring. Reports include class support, window-level confusion matrices, per-condition metrics, source-level fall detection delays, prediction entropy, preprocessing and inference timings, and error examples. The pilot has insufficient independent sources for uncertainty intervals or continuous exposure for false alarms per hour.

## Results from the bounded pilot

The recorded dataset is `runs/data/d95f3cb0db75f463`. A clean collection took 21.5 s and wrote 78.7 MB of compressed observations. Revalidating and reusing all episodes took 1.46 s. The three model runs resumed from epoch 2 to epoch 80. Adam advanced from step 12 to 480 in each run. Epochs 80 and 79 are stored in `runs/models`. The final model used per-image centering and tanh hidden units after an exploratory run showed weak fall scores.

| Method | Test macro-F1 | Stand | Walk | Turn | Fall precision | Fall recall | Missed fall renders |
|---|---:|---:|---:|---:|---:|---:|---:|
| Vision | 0.538 | 0.405 | 0.581 | 0.596 | 0.657 | 0.307 | 0 / 3 |
| Rotation compensation | 0.564 | 0.412 | 0.546 | 0.673 | 0.600 | 0.200 | 2 / 3 |
| Vision and scripted feedback | 0.528 | 0.399 | 0.572 | 0.575 | 0.639 | 0.307 | 0 / 3 |
| Delayed feedback | 0.530 | 0.399 | 0.588 | 0.571 | 0.649 | 0.320 | 0 / 3 |

Here a missed fall render means no post-onset window predicted fall as its highest-probability class. All three fall renders replay the same held-out procedural variant. The rotation baseline scored highest on macro-F1 and missed the standing and walking fall renders. The feedback baseline underperformed vision alone on macro-F1. This pilot leaves the effect of measured G1 motion unresolved.

The feedback replay used the held-out fall variant with the walking camera. At 2.000 s the model requested a stop after two consecutive frames with fall probability at or above 0.50. The first local test alert carried the pending stop state. At 2.333 s the sampled linear and yaw speeds were 0.013 m/s and 0.006 rad/s, meeting the configured scripted-observer stop thresholds. The local alert file records the subsequent stop confirmation. The offline replay, trace and alert are in `runs/replay`. Classifier uncertainty and frame timings are in the trace and evaluation reports.

Full per-class and per-condition metrics are in `runs/models/results.json`. The production milestones still depend on the Newton physics and camera smoke tests, a compatible G1 controller and link-mounted camera, permitted human motion clips, and measured G1 telemetry and stopping. The available RGB pilot demonstrates the data, classifier and local alert workflow with procedural inputs.

## Isolated Newton follow-up

The remote `g1-phase1` tmux session now owns the simulator work. From the remote terminal, attach with `tmux attach-session -t g1-phase1` and detach with Ctrl+B then D. The user confirmed eduVPN was on. An actual client disconnect and a workspace restart remain untested.

The isolated `.venv-newton` installation completed with Isaac Lab 3.0.0, Newton 1.6.1, MJWarp 3.12.0, Warp 1.17.0 and PyTorch 2.11.0+cu130. Its launcher Python allocated a CUDA tensor on the H100. The broad preset enumeration hit its 60 s limit. The plain task listing and targeted camera help succeeded. Cartpole completed five RSL-RL iterations with 16 Newton/MJWarp environments and saved `model_4.pt`. Resuming with the optimizer state produced `model_5.pt`.

The Newton Warp camera produced six changing 96 × 96 frames in each modality. RGB values ranged from 20 to 238. The first depth validator rejected the renderer's zero-valued ray misses. The corrected probe verified positive changing surface depth between 4.90 and 5.13 m, with zeros retained for rays that missed the scene. Samples and exact settings are in [results](results/newton-smoke.json). Workspace-wide GPU sampling included concurrent Cartpole work during the RGB probe.

The flat-ground G1 task spawned the minimal G1 model and recorded 16 passive steps from 37 joints. The backend-specific RSL-RL checkpoint was available from the Isaac Lab asset server.

```bash
tmux new-session -A -s g1-phase1
cd /home/coder/simulations/phase1
uv venv --python 3.12.16 .venv-newton
uv pip install --python .venv-newton/bin/python isaaclab==3.0.0 \
  --index https://pypi.nvidia.com --torch-backend cu130
bash scripts/newton_smoke.sh
bash scripts/newton_camera.sh
bash scripts/newton_resume.sh logs/rsl_rl/cartpole/2026-12-11_10-09-52/model_4.pt
.venv-newton/bin/python scripts/g1_spawn.py
bash scripts/g1_controller.sh
checkpoint=$(sed -n 's/^CHECKPOINT=//p' runs/newton/g1-controller.log)
bash scripts/g1_motion.sh "$checkpoint"
```

## Corrected room and seated replay

The chair now sits outside the ordinary-motion lane. The quick-sit trajectory approaches it from the front, uses fixed ankle positions and lowers the torso onto the seat. Both backends use the same fixture coordinates and body dimensions. The replay remains procedural and kinematic.

The collector checks every clip before rendering. The geometry report samples capsule-to-furniture and floor clearance at 200 Hz and includes the exact onset and rest timestamps. It separately checks seat support and foot drift for quick sits with a 1 mm tolerance. The matched G1 recordings also check episode resets, camera attachment, image dimensions, and equality of human joint coordinates and timestamps across stand, walk and turn.

- [Geometry validation](results/replay-geometry.json)
- [Bend from the three G1 conditions](results/samples/g1-bend-clearance.jpg)
- [Sit from the three G1 conditions](results/samples/g1-seated-replay.jpg)
- [Oblique view of the chair contact](results/samples/seated-replay-oblique.jpg)

Run the following from the Phase 1 project root inside tmux. Use a new output directory when changing geometry, collection parameters or the controller.

```bash
.venv/bin/python -m scripts.check_replay_geometry runs/replay-layout-v2/geometry.json
checkpoint=$(sed -n 's/^CHECKPOINT=//p' runs/newton/g1-controller.log)
bash scripts/g1_motion.sh "$checkpoint" --clip quick_sit-validation
.venv/bin/python -m scripts.review_g1_pair runs/newton
source .venv-newton/bin/activate
python -m scripts.g1_motion "$checkpoint" runs/newton/layout-v2 --all-clips
```

The earlier classifier scores and scripted alert replay use the original layout. They describe that historical run.

The corrected capture completed with 54 matched episodes in each backend. The Newton capture is under `runs/newton/layout-v2` and the MuJoCo capture is `runs/data/6949b73155fe969f`. The [capture summary](results/layout-v2-summary.json) records per-episode in-frame joint coverage and the geometry revision. The smallest chair clearance during ordinary motion was 2.9 cm. The largest sampled seat overlap during the sit was 0.35 mm, within the 1 mm contact tolerance.
