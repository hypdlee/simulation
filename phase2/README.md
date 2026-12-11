# Phase 2 care-home simulation

See the [Phase 2 specification](PHASE_2_README.md). This directory contains the G1 configuration audit, bounded two-grip stopping probes, paired armchair RGB capture, sensor-fault streams and local incident demonstration. Phase 1 remains available separately.

## Results

- **G1 configuration.** The controller-compatible integration asset is NVIDIA's `g1_minimal.usd` from the Isaac 6.2 asset collection. The Phase 1 Newton policy expects 37 imported joints. The official reference URDF has 29 movable joints and 18 exact names in common with this articulation. No zero-width runtime joint range was found. The audit records names, authored and effective limits, link properties, actuator groups and foot colliders. The exact purchased configuration and a compatible official 29-DoF controller remain unverified. [Audit](results/g1-audit.json) · [Pinned Unitree reference](https://github.com/unitreerobotics/unitree_ros/blob/382cc78ce359d789ed26c7ecdc29b638d9fcd776/robots/g1_description/g1_29dof.urdf)
- **Robot stops.** Four probes per grip use two request offsets for walking and turning. Effective Newton floor shape coefficients were 1.00 and 0.35, with unchanged foot shape coefficient 0.80. Both nominal walking probes confirmed in 1.10–1.32 s. Neither nominal turn confirmed by 3.60 s. All four lower-grip probes confirmed in 0.56–1.92 s. A nominal repeat loading the verified local USD confirmed one of the two turns, showing run-to-run variability. These are solver sensitivity settings and finite-window results. Loaded ankle speed is a slip proxy. Grip was varied across otherwise identical whole-floor runs. Contact-patch slip, hardware friction, phase-synchronized triggering and timestep sensitivity remain open. [Contact results](results/contact-stops.json)
- **Armchair capture.** Three original synthetic kinematic trajectories cover a normal rise, controlled return and sideways fall to the floor. Each runs with G1 stand, walk and turn. The armchair legs, seat, armrests and back are included in capsule clearance checks at 200 Hz. The two controlled motions use planted ankles. The fall uses a scripted lateral step and reach. Hands do not use authored load-bearing furniture contact. All nine 320 × 240 RGB clips contain 60 synchronized frames. Human coordinates match exactly across observer conditions. [Nine-view review](samples/armchair-nine-clip-review.jpg) · [Fall replay](samples/armchair-fall-walk.gif) · [Geometry and visibility](results/armchair-review.json)
- **Fixed robot comparison.** Fresh independent physics runs still differed by centimetres. A separate rendering pass replays one measured G1 root and joint trajectory per movement condition, with the corresponding measured sensor trace and camera transform. The nine rerenders passed the fixed-camera gate. This mode uses recorded physics and runs no new physical trajectory during the render. [Fixed-trajectory verification](results/armchair-fixed-review.json)
- **Fault injection.** The runner generated 27 one-factor streams with yaw-rate bias, delayed telemetry or dropped RGB frames. Original timestamps and source indices are preserved, and invalid startup feedback is masked. Model sensitivity scores remain open. [Fault manifest](results/sensor-faults.json)
- **Local incident test.** A scripted possible-fall cue exercised both policies independently of the recognition collection. The conservative controller requested a stop at 1.90 s and confirmed at 2.56 s. The state-gated controller requested at 2.02 s and confirmed at 3.02 s. A confirmation requires 0.20 s of measured speed and yaw within the configured limits, finite IMU, foot load and upright posture. The incident logs preserve both observation and stop history. The separation field estimates link-centre to capsule-centre distance. [Replay](samples/incident-replay.gif) · [Conservative log](results/conservative-incident.json) · [State-gated log](results/state-gated-incident.json)

The armchair set contains three source motions and is marked integration-only. Training or evaluating by splitting its rerenders would leak source motion. The extension below adds those scenario families and tests transfer of the frozen Phase 1 models. A new Phase 2 recognition benchmark with independent permitted motions remains open. The [UR Fall Detection dataset](https://fenix.ur.edu.pl/~mkepski/ds/uf.html) is a candidate for noncommercial research under its published terms. It provides RGB-D and accelerometer sequences and would require a validated pose reconstruction before replay. [AMASS](https://amass.is.tue.mpg.de/) requires registration before download. No external human motion or restricted PEM material was ingested. Phase 2 RGB was verified. Depth remains at the Phase 1 feasibility level.

## Run and resume

Open a remote session with `tmux new-session -A -s g1-phase2`, then run these commands from the repository root. This uses the existing Phase 1 isolated Isaac Lab 3.0/Newton/MJWarp environment and pinned G1 policy. If its log is unavailable, set `G1_CHECKPOINT_FILE` to the verified local checkpoint. The runner stages the pinned USD on the home volume and verifies both SHA-256 values before launch.

```bash
bash phase2/run.sh contact phase2/runs/contact-nominal-reproduction --grip nominal
bash phase2/run.sh contact phase2/runs/contact-lower-reproduction --grip lower
bash phase2/run.sh armchair phase2/runs/armchair-reproduction
bash phase2/run.sh armchair phase2/runs/fixed-reproduction --fixed-reference phase2/runs/armchair-reproduction
bash phase2/run.sh incident phase2/runs/incident-reproduction
PYTHONPATH=phase1 phase1/.venv/bin/python -m phase2.faults \
  phase2/runs/armchair-reproduction phase2/runs/faults-reproduction
```

To resume an interrupted capture, rerun its exact command against the same output directory. The runner checks the run identity and skips completed trace and capture pairs. Each bounded launch uses a timeout. Raw captures and logs stay under `phase2/runs/` on the Ceph home mount. Coder's CLI returned `You are not logged in`, leaving the deadline and credits unverified. A workspace restart and a client VPN interruption were not tested in this phase.

The [review tool](review.py) generates the compact audit and contact sheets from captures. By default it reads nominal and lower contact runs from `contact-nominal` and `contact-lower` and the physical armchair capture from `armchair-v2`. Pass `--armchair` to select another armchair output within the run root. Pass Unitree's pinned `g1_29dof.urdf` to `--reference-urdf` for the independent comparison.

## Extended scenarios and frozen-model transfer

The extension adds a walker turn, protective-step recovery, walker-associated fall, reach and recovery, fall near a table, an already-on-the-floor state, and a deliberate crouch-to-lie motion. The two floor observations end in the same pose and have different event histories. Walker grip alignment and collision clearance are checked against moving frame geometry at 200 Hz. Contact is authored, and the walker and avatar do not exchange force.

Each of the seven sources was captured with the G1 standing, walking and turning. The combined challenge adds one separate synthetic recovery source, lower floor grip and a partition. The partition occluded 14–19% of projected body-joint rays on average across its three captures. This geometric measure uses simulator truth and serves only as a diagnostic. The review verifies identical human and walker poses and timestamps across each source's three renders. [Extended clips](samples/extended-review.jpg) · [Capture and visibility results](results/extended-review.json)

The frozen transfer check used the previous Phase 1 models on identical causal RGB and telemetry windows. It pools the Phase 1 output probabilities into ordinary motion, observed fall and already on the floor. The main comparison contains 30 clips from ten authored sources, including three fall sources with three views each. The challenge contains three ordinary-activity clips from one additional source. No Phase 2 model or threshold was fit on these episodes.

| Method | Main macro-F1 | Missed fall renders | Challenge fall predictions / 138 windows |
|---|---:|---:|---:|
| Vision | 0.277 | 8 / 9 | 0 |
| Rotation compensation | 0.274 | 9 / 9 | 0 |
| Vision plus measured G1 feedback | 0.277 | 8 / 9 | 3 |
| Delayed measured feedback | 0.274 | 9 / 9 | 1 |

The Phase 1 models transferred poorly to these authored motions. The challenge counts are overlapping windows from a short exposure. A representative false-alarm rate, model training on independent permitted recordings, and conclusions about older adults remain open. [Transfer metrics and errors](results/frozen-transfer.json)

```bash
bash phase2/run.sh extended phase2/runs/extended-walker --room walker
bash phase2/run.sh extended phase2/runs/extended-table --room table
bash phase2/run.sh extended phase2/runs/extended-floor-v2 --room floor
bash phase2/run.sh extended phase2/runs/extended-challenge-v2 --room challenge --grip lower
export PYTHONPATH=phase1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
phase1/.venv/bin/python -m phase2.review_extended phase2/runs \
  phase2/results/extended-review.json phase2/samples/extended-review.jpg
phase1/.venv/bin/python -m phase2.evaluate_transfer phase1/runs/g1-benchmark \
  phase2/results/frozen-transfer.json phase2/runs/armchair-v2 \
  phase2/runs/extended-{walker,table,floor-v2,challenge-v2}
```

## Recognition failure repair and stopping follow-up

The [frozen transfer results](results/frozen-transfer.json) remain the baseline. The new event rule tracks the synthetic avatar's blue clothing in RGB, checks the downward change over eight frames, and retains an observed fall for the remainder of a short encounter. A horizontal pose already present at first observation is tracked separately. Missing visual evidence can produce an unclear state. The features use image pixels and past frames. Simulator poses, human timestamps and contact flags are excluded from inference.

| Method | Macro-F1 | Missed fall renders |
|---|---:|---:|
| Best frozen Phase 1 result | 0.277 | 8 / 9 |
| RGB track with random forest | 0.680 | 5 / 9 |
| RGB track and gyro with random forest | 0.684 | 6 / 9 |
| RGB event rule with event history | 0.923 | 0 / 9 |

The figures use the same 30 simulator clips and 10 source IDs; 3 source IDs contribute the 9 fall renders. The event rule was designed after inspecting the failures. Its threshold was calibrated while excluding each scored source and all its views in turn. This is an exploratory repair on the inspected simulator set. The separate combined challenge had zero fall predictions in 138 ordinary windows. The color tracker remains specific to the rendered avatar and needs a general detector before testing with recorded people. [Repair results](results/recognition-repair.json)

A separate live Newton replay used the threshold calibrated without the sideways-fall source. The RGB rule issued a stop at 2.00 s, and G1 met the unchanged measured stop criteria at 3.00 s. [Live replay](samples/live-rgb-repair.gif) · [Incident log](results/live-rgb-repair-incident.json)

For the locomotion failures, a 0.30 s command ramp still missed both nominal-grip turns and one lower-grip turn. Holding the last policy action at a stable double-support opportunity led to termination in all eight motion probes. Both approaches remain rejected. The default stays with the pretrained controller and zero-velocity request, with explicit reporting when the measured stop fails confirmation. Reliable turn stopping remains unresolved and needs a controller with a validated transition into a stationary stance. [Stopping probes](results/stop-repair-probes.json)

```bash
export PYTHONPATH=phase1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
phase1/.venv/bin/python -m phase2.repair_recognition phase2/results/recognition-repair.json \
  --stress phase2/runs/extended-challenge-v2 phase2/runs/armchair-v2 \
  phase2/runs/extended-{walker,table,floor-v2}
bash phase2/run.sh incident phase2/runs/live-rgb-reproduction \
  --recognizer-config phase2/configs/rgb-event.json
```

## Watch the live Isaac Lab scene

The Phase 2 incident runner can serve an interactive third-person view through Isaac Lab's Newton Warp Viser visualizer. The robot-mounted camera still supplies the RGB used by the fall rule. See the [Isaac Lab visualization documentation](https://isaac-sim.github.io/IsaacLab/v3.0.0/source/concepts/visualization.html).

In remote VS Code, use the **Ports** panel to forward remote port `8765`. Run the following from the remote repo. The optional Viser package was tested at version 1.0.30.

```bash
cd ~/simulations
uv pip install --python phase1/.venv-newton/bin/python viser==1.0.30
tmux new-session -A -s g1-phase2
bash phase2/run.sh incident "phase2/runs/viewer-$(date +%s)" \
  --recognizer-config phase2/configs/rgb-event.json --viewer-port 8765
```

Open the forwarded address when the terminal prints **Viser preview ready**. It is normally `http://localhost:8765`. The scene waits 15 seconds before starting, plays at up to real time, and holds the final scene for 45 seconds. Drag to orbit and scroll to zoom. The server binds to remote loopback and uses no public share URL. See [VS Code port forwarding](https://code.visualstudio.com/docs/remote/ssh#_forwarding-a-port-creating-ssh-tunnel) or watch the [recorded G1 camera replay](samples/live-rgb-repair.gif).
