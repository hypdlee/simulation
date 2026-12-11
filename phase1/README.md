# Phase 1 — G1 activity recognition on the UiA H100 workspace

**Objective.** Test whether measured robot motion helps distinguish a fall from a quick sit or a bend when the observing robot moves. Replay the same human motion while the simulated G1 stands, walks and turns. Compare recognition methods on the same observations, then demonstrate a simulated stop and a test carer alert. This phase can start without a physical G1.

## Start here — instructions for Codex in remote VS Code

Implement this plan in the remote workspace, beginning with Milestone 0. Read the repository's AGENTS.md if present. Inspect the university-provided Isaac Lab installation before changing dependencies. Create or reuse a project under the verified persistent home volume and record actual paths, versions and results there. Check for existing jobs before launching another one. Keep setup and checks bounded until you know the workspace deadline and remaining GPU budget. Report the first failing command and its error if a milestone is blocked, then continue any work that does not depend on it.

The Coder screenshot shows an Isaac Lab template, an H100 80 GB, 28 CPU cores, 256 GiB RAM, a 1 TiB home disk and driver 595.91.07. It also shows a daily cost of 250 credits and a balance display of 250/300. Treat both credit values as a screenshot snapshot. Confirm the current deadline, charging rules and storage persistence in Coder or with UiA before committing to a long run. The template name does not establish the installed Isaac Lab version or supported backends.

## Simulator decision

Use **Isaac Lab with the Newton/MJWarp backend** on the H100. Isaac Gym is deprecated. Isaac Lab 3.x can run Newton without launching full Isaac Sim. NVIDIA's Isaac Sim requirements explicitly exclude H100 GPUs because they lack RT cores. Headless mode removes the need for a window, while a renderer still has its own hardware requirements.

Try the **Newton Warp camera renderer** as a separate headless test on this image. For the published 3.0.0 example the selectors are `physics=newton_mjwarp renderer=newton_renderer presets=rgb`. Check the installed task help, because names and launchers vary by release. Test the actual RGB and depth outputs independently. If RGB works but depth does not, build the RGB pilot and report the modality. If the camera path fails, keep G1 physics and classifier training on the H100, export versioned human, robot and camera trajectories with timestamps, and test an offscreen renderer such as MuJoCo or a supported RTX workstation. Validate coordinates, pose replay, camera intrinsics and frame timing on a short paired sample before generating a dataset across tools. A projected simulator skeleton can debug the pipeline as an oracle and cannot satisfy the camera benchmark.

## Keep work running across eduVPN disconnects

Start tmux **inside the remote VS Code terminal** after connecting over eduVPN. Run Codex or the training command inside that remote session so a local disconnect is independent of the running program.

```bash
hostname
nvidia-smi
command -v tmux
tmux new-session -A -s g1-phase1
```

Detach with **Ctrl+B**, then **D**. Reconnect eduVPN and VS Code to the same workspace, then run:

```bash
tmux ls
tmux attach-session -t g1-phase1
```

First test with a harmless timestamp job in a fresh pane:

```bash
mkdir -p "$HOME/g1-phase1/runs"
for i in $(seq 1 12); do
  date -Is >> "$HOME/g1-phase1/runs/reconnect-test.log"
  sleep 10
done
```

Detach, briefly disconnect eduVPN, reconnect, and verify the log includes timestamps from the disconnected interval. A short successful test verifies connection loss only. Coder can stop the workspace at its deadline even if tmux is running. A workspace stop, restart, eviction or node failure ends the process. Check the workspace's scheduling controls and use a permitted deadline extension or an approved batch system if UiA offers one. Treat the persistent volume as a recovery dependency and verify which paths survive restarts. Leave the workspace schedule and credit settings alone unless the user asks to change them.

Write logs and rolling checkpoints under verified persistent storage. Keep the last known good checkpoint, save via an atomic rename where the training code supports it, and record the exact resume command. Save model, optimiser, scheduler and training step where supported. Test resuming a short job and confirm iterations advance. For data generation use stable episode IDs and mark episodes complete only after validation so interrupted batches can continue without duplicating samples. For shell logging use Bash with `set -o pipefail` and `2>&1 | tee -a "$run_dir/train.log"` on the actual command. A log is useful for diagnosis and a checkpoint is what enables training recovery.

## Milestone 0 — verify server and software

Inspect the template startup notes and existing checkout or environment. From remote Bash, inspect without dumping secrets:

```bash
hostname
nvidia-smi
free -h
df -h "$HOME"
findmnt -T "$HOME"
command -v git uv python python3 isaaclab tmux
```

Run a CUDA tensor allocation with the **same Python interpreter the launcher uses**. Record the Isaac Lab release or Git commit, backend, Python, PyTorch, CUDA availability and resolved launch commands. For a confirmed 3.0 checkout, the following are examples from its root. Use the bundled environment's equivalent launcher if different.

```bash
uv run isaaclab list_envs --show_presets
uv run isaaclab train --rl_library rsl_rl --task Isaac-Cartpole --num_envs 16 --max_iterations 5 --viz none physics=newton_mjwarp
uv run isaaclab train --task Isaac-Cartpole-Camera --help
```

Try the documented camera example only after verifying its task and preset. Use a bounded run with one or a few environments. Save several changing camera frames from the sensor API or recording path and verify shape, timestamps, variation and any advertised depth semantics. Log peak GPU memory and elapsed time. If the existing template cannot launch Newton, diagnose its dependencies and network access first. An isolated pinned project environment is the fallback if the template permits installation. Do not replace the shared installation or change server drivers.

**Done when** the project has a GPU smoke-test log, a reconnect-test result, a checkpoint/resume result or documented checkpoint prerequisite, and a camera feasibility decision. These commands have not been run on the UiA workspace by the author of this README.

## Milestones 1–5

| Milestone | Implement | Evidence to save |
|---|---|---|
| **1. G1 and room** | Use the installed flat-ground G1 task and a compatible pretrained controller where available. Check model variant, joint order and command conventions. Build one room and mount one forward-facing camera on a documented link. | Standing, walking and turning traces. Separate commands, available simulated IMU/joint signals and executed motion. Record backend, controller source, scenario seeds and camera calibration. |
| **2. Human replay** | Start with permitted sitting and bending motions, then add walking, quick sits, fall in progress, deliberate lying down and already on the floor. Replay frame-timed human motion without contact with G1. Check root placement, timing, posture and floor contact. | Source and licence manifest, accepted/rejected clips and reason codes. Use stand-ins for debugging until suitable motions are available. Keep restricted PEM material out of the pilot. |
| **3. Matched dataset** | Use the same human replay, room, appearance and initial placement in all three G1 conditions. Start with one 320 × 240 camera at 15–30 Hz simulated time where supported. Store observations and telemetry on one simulation clock. Scale only after a representative collection and I/O benchmark. | Video or RGB-D, robot feedback, onset/rest labels, visibility, timestamps, episode manifest and train/validation/test splits. Use about 10–20 independent source clips initially for debugging. |
| **4. Recognition** | Train comparable small temporal models using vision alone, motion-compensated vision, and vision plus joint/IMU feedback. Use a simple IMU rotation-compensation baseline and document translation limits, or a deployable depth/odometry method if available. Test shuffled or delayed robot feedback. | Frozen splits and configs, model checkpoints, results by movement condition, confusion matrix and failure examples. |
| **5. Simulated response and handover** | Add a simple response state machine and local test alert. Log the stop request and measured simulated stop separately. Let an urgent test alert carry the latest confirmed state and update it if stopping is confirmed later. | One reproducible end-to-end replay with activity, uncertainty, stop state and alert delivery. Serve any dashboard privately through an authorised forwarded port, or export replay and logs for offline review. |

## Evaluation and completion

- Group all renders of one source movement together. Hold out people when IDs permit it. Assign fixed splits before tuning. Keep onset labels, exact simulator pose and other ground truth out of classifier inputs. If used for an oracle, label the result accordingly.
- Use causal time windows. Compare all methods on identical test episodes. Report per-class precision and recall, macro-F1, missed falls, recognition delay, uncertainty and processing time. Estimate false alarms per simulated hour only with sufficient continuous ordinary-activity exposure and report the duration. Group uncertainty estimates by source motion or person where the sample permits.
- Log changes in visibility, distance and occlusion. They can explain errors alongside the robot's camera motion. “Already on the floor” describes what was observed, independent of whether a fall was seen.
- If a G1 controller cannot be made compatible promptly, use a scripted moving camera for the perception check. Track G1 gait and stopping as incomplete. If fall assets are unavailable, finish ordinary-activity integration and record the missing fall evaluation.
- Phase 1 is complete when the workflow is reproducible, the three models have a matched evaluation and one simulated response run reaches a test alert. Deliver project source, setup and resume commands, a permitted sample, configs, results, checkpoints and a short replay. Report negative results and untested components. The original 6–8 week estimate is provisional and depends on asset and backend integration.

The H100 improves physics and training capacity. The remaining constraints are renderer compatibility, workspace lifetime and credits, permitted human motion assets, independent sample size and transfer to real sensors. Event-camera simulation is optional after the RGB or RGB-D experiment works. Physical G1 validation and a carer study are later phases.

## References

- [NVIDIA Isaac Gym deprecation](https://developer.nvidia.com/isaac-gym/)
- [Isaac Lab 3.0.0 installation](https://isaac-sim.github.io/IsaacLab/v3.0.0/source/isaaclab/installation.html) and [renderer configuration](https://isaac-sim.github.io/IsaacLab/v3.0.0/source/how-to/configure_rendering.html)
- [Isaac Sim 6.2 system requirements](https://docs.isaacsim.omniverse.nvidia.com/6.2.0/installation/requirements.html)
- [Coder workspace scheduling and background jobs](https://coder.com/docs/workspaces/workspace-scheduling/) and [tmux getting started](https://github.com/tmux/tmux/wiki/Getting-Started)

## Workspace implementation

See [IMPLEMENTATION.md](IMPLEMENTATION.md) for the verified server state, fallback commands, artifacts, experimental results and remaining milestones.
