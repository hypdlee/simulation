# Phase 2 — Human and Unitree G1 realism in a simulated care home

## Task for Codex on UiA

Read this document in full, the Phase 1 README and any repository AGENTS.md. Inspect the existing project and run outputs before editing. Reuse its simulator, controller, recording and evaluation code where compatible. Begin with the G1 configuration audit and the armchair scenario below. Run bounded checks on the UiA H100 and save reviewable results under verified persistent storage. Report any unmet prerequisite with the failing command or missing asset and continue independent work. Never substitute a different G1 asset or controller silently.

Phase 2 studies **human activity recognition from a moving G1 and the robot's simulated non-contact response**. It uses existing permitted motion sources and clearly labelled synthetic scenarios. It requires no new participant recordings or physical robot. The output ends at a structured incident log. The dashboard, carer messages, acknowledgement and escalation are deferred, as are contact assistance, lifting, VLA and claims about clinical outcomes.

Research question: when do measured G1 joint and IMU signals improve discrimination between falls and realistic everyday movements, and how do visibility, floor grip and sensor faults affect the robot's subsequent simulated stop?

## 1. Workspace and prerequisites

Use the existing UiA Isaac Lab environment with Newton/MJWarp on the H100. Check installed versions, the working Phase 1 G1 controller and telemetry, and actual renderer outputs. Full Isaac Sim officially excludes H100 GPUs, so start with the Newton Warp renderer. Establish RGB first and add depth only after saving and inspecting its actual output. If rendering is blocked, retain headless G1 physics and export time-stamped robot, human, furniture and camera trajectories for a validated offscreen rendering path. Before scaling, compare a short replay across tools for pose, camera calibration, units, coordinate conventions and frame timing. Projected ground-truth keypoints are useful for debugging and must be marked as oracle data.

Run via remote tmux where available. A VPN disconnect can leave the remote job running while Coder keeps the workspace up. Workspace shutdown ends the process. Check the deadline, credits and persistent volume before large runs. Save logs, configurations, completed episode IDs and checkpoints there, with an explicit resume command. Keep the existing Phase 1 workflow available. For Phase 2 configure a local incident sink independently of any Phase 1 alert implementation.

## 2. Use one traceable Unitree G1 configuration

- If the exact purchased hardware variant is known, target it. Otherwise use a provisional official 29-DoF G1 description that matches the available controller and label the selection as provisional. Unitree also offers a 23-DoF base G1 and multiple EDU configurations. The correct variant depends on model file, motor version, active or locked joints, and controller compatibility.
- Pin the Unitree asset revision and file, joint order and names, controller revision or checkpoint hash, physics backend, timestep and control period. Audit imported joint position, effort and velocity limits, per-link mass and inertia, foot and body colliders, actuator saturation, control scales and joint locks against the selected asset. Record differences introduced by the importer or controller. Use each joint's specified limit and the controller's operating envelope. A brochure maximum is insufficient for defining an actuator curve or a safe walking speed.
- Attach the virtual camera to the documented sensor frame where available. Record camera transform, intrinsics, resolution and rate, and indicate which values are assumptions. Record the IMU frame and joint and sensor conventions. Verify that only signals realistically available to a future implementation enter the recognition model.
- Test standing, slow straight walking and turning before introducing the human. Request stops across gait phases on a nominal floor and a lower-grip patch. Verify contact geometry, normal loads and slip behaviour before tuning friction. Record the backend's effective contact settings and solver options. Check timestep sensitivity on a short run if penetration, chatter or slip appears sensitive to the numerical settings.
- Robot foot-to-floor coefficients, contact compliance, actuator latency and sensor noise are simulation parameters unless independently measured for the matching hardware and surface. Label them as reference settings or sensitivity sweeps. Do not equate friction values across different solvers or present a selected value as a measured property of wet tile, vinyl or carpet. Record base speed, yaw rate, commanded and executed motion, foot slip, saturation, stopping distance and balance failures.

## 3. Model realistic human actions and furniture contacts

Base scenarios on observations of older adults in long-term care. Include weight transfer, interrupted standing, reaching for support, protective steps, loss of balance and slow or incomplete recovery where supported by the motion. Mark every trajectory as permitted motion capture, permitted video reconstruction or synthetic authored motion, with source, licence, subject or source-motion ID and modifications. Existing research can guide scenario selection without implying access to its participant videos. Keep restricted PEM data out of this pilot. Avoid population claims about older adults based on avatar appearance, slowed motions or young adult staged falls.

Use kinematic replay for the main controlled study. Retarget with consistent root placement, units and timestamps. Check foot planting, hand and seat alignment, posture, floor and furniture penetration, onset and rest timing, and continuity. For walker-assisted motion, verify hand position relative to the walker throughout. Furniture can occlude the human and serve as an authored support point. Kinematic replay does not solve force transfer, traction or impact dynamics. Validate the replay against source views when available and record why any clip is rejected. Keep synthetic stand-ins for engineering checks if suitable fall motions are unavailable and mark fall evaluation incomplete.

Robot sole traction and human shoe traction are independent. Changing robot friction must leave a kinematic human trajectory unchanged. If testing how human friction or furniture compliance changes the fall itself, make that a separately validated physics-driven study with a controlled active human model. A passive ragdoll is suitable for a pipeline demonstration and does not model balance recovery. Phase 2 does not estimate human impact forces or injury risk.

| Priority | Scenario | Matched comparison |
|---|---|---|
| First | Armchair transfer with sideways loss of balance during a rise | Normal rise, interrupted rise or quick controlled return to the chair |
| Next | Turning with a walker and ultimately falling | Stumble followed by a protective step or a successful grab |
| Next | Overreaching near a table or chair with loss of balance | Bending, kneeling or picking up an object and recovering |
| Next | G1 enters and first observes a person already on the floor | Intentional lying down or an earlier fall outside the viewing interval |

Minimum first scene: one armchair, one person, one G1 and one moving robot-mounted camera. Build three credible human trajectories for the armchair case: normal rise, quick controlled return, and loss of balance ending on the floor. Replay each under G1 stationary, walking and turning conditions. The resulting nine clips are integration evidence. Expand the number of independent source motions before drawing conclusions.

## 4. Collect paired episodes and test robustness

Use two matched comparisons. First replay the same human trajectory while varying G1 motion. Hold room, starting geometry, rendering settings and human timing fixed within a pair. Second hold the G1 trajectory fixed while comparing similar human actions with different outcomes. Drive the G1 independently of predictions during recognition collection. Evaluate prediction-triggered responses in separate closed-loop trajectories.

Start with baseline conditions, then vary one factor at a time: floor grip, occlusion, lighting, viewpoint or sensor timing. Include the same visual surface with different friction when isolating robot-contact effects. Record actual camera trajectory, distance and visible body fraction because motion changes what the robot can see. Add one held-out combined condition, for example a second layout with partial occlusion, lower grip and a previously unseen human motion. Treat extreme combinations as stress tests. Keep realistic scene dimensions, chair or walker placement, and human-to-furniture alignment.

At first use one camera and a small batch. Validate RGB or optional depth semantics and frame alignment. Add IMU bias, delay, dropped frames or feedback packets one at a time and record the applied values. Use imperfect observations for deployable inputs. Keep exact poses, contact flags and visibility masks for labels, diagnostics or clearly marked oracle experiments. Event-camera simulation can follow a usable RGB or RGB-D baseline and requires a separate sensor-model check.

For each episode save: source motion and person IDs when available, motion provenance, activity and onset/rest labels, simulated timestamps and sensor timestamps, robot command and executed state, joint and IMU streams, camera calibration and outputs, scenario and material settings, random seed, visibility, model and controller versions, and split. Keep all replays and derived variants of a source motion in one split. Hold out people where IDs and sample size permit. Freeze tuning and evaluation splits before inspecting final test scores.

## 5. Recognition and response evaluation

Compare vision alone, motion-compensated vision, and vision plus robot joint/IMU feedback on identical held-out episodes and causal time windows. Match training and tuning budgets. Test mismatched or delayed feedback as a control. Report precision and recall by activity, macro-F1, missed falls, recognition delay, and errors at different uncertainty thresholds. Report false alarms per simulated hour only with continuous ordinary-activity exposure and a stated denominator. Evaluate by movement condition and factor, and report how many independent motions or people support each result. Count “already on the floor” separately from “fall observed.” Include unclear observations and avoid treating abstention as success by default.

Compare a conservative simulated policy that requests a stop on a possible fall with a policy that also uses robot state and recognition uncertainty. Use the same movement constraints in both. Predefine simulated stopping confirmation using measured translational and angular velocities sustained for a configured interval, with stability and sensor validity checks. Record time, predicted activity, confidence, stop request, measured stop confirmation or failure, stopping distance and minimum person–robot separation. Report unnecessary stops, missed events and simulated limit breaches. Keep simulator truth available for independent scoring. The output is a local incident log. An example entry is “Person on floor observed. Cause unknown. Stop requested. Stop confirmation pending.” Preserve the event history when confirmation arrives.

## 6. Milestones and completion

| Order | Work | Evidence |
|---|---|---|
| 0 | Verify Phase 1 runtime, the selected G1/controller and rendering | Versioned audit, pinned assets and a short verified camera capture |
| 1 | Verify robot contact and stopping on two grip conditions | Repeatable traces of slip, stops, distances and balance failures |
| 2 | Build and review the three armchair trajectories | Motion provenance, contact and timing review, nine synchronized example clips |
| 3 | Expand to walker, reach and already-on-floor cases, then add controlled perturbations | Reproducible dataset, fixed splits and one held-out combined challenge |
| 4 | Run matched recognition and non-contact response comparisons | Baseline results, metrics, failures, incident log and short replay |

Deliver working code and configurations in the existing project, run and resume commands, logs, a permitted sample, an incident replay, and a concise results report. Explicitly flag any unavailable assets, sensors or uncompleted tests. The scientific result is a sensitivity and failure analysis for the sampled simulation conditions, with physical G1 stopping, human biomechanics and care-home reliability requiring later validation.

## References

- [Unitree G1 specifications](https://www.unitree.com/g1/) and [official Unitree model variants](https://github.com/unitreerobotics/unitree_ros/tree/master/robots/g1_description)
- [Unitree RL Lab](https://github.com/unitreerobotics/unitree_rl_lab)
- [Isaac Lab MJWarp asset preparation](https://isaac-sim.github.io/IsaacLab/v3.0.0/source/how-to/prepare_asset_for_newton.html) and [renderer setup](https://isaac-sim.github.io/IsaacLab/v3.0.0/source/how-to/configure_rendering.html)
- [Isaac Sim hardware requirements](https://docs.isaacsim.omniverse.nvidia.com/6.2.0/installation/requirements.html)
- [Coder workspace scheduling](https://coder.com/docs/workspaces/workspace-scheduling/)
- [Video study of falls in long-term care](https://pubmed.ncbi.nlm.nih.gov/23083889/)
- [Protective responses during real-life falls](https://pubmed.ncbi.nlm.nih.gov/36477785/) and [falls during sit-to-stand transfers](https://www.sciencedirect.com/science/article/pii/S0003999322017117)
- Candidate assets and baseline data: [CMU Motion Capture](https://mocap.cs.cmu.edu/), [AMASS](https://amass.is.tue.mpg.de/), [UR Fall Detection](https://fenix.ur.edu.pl/~mkepski/ds/uf.html) and [CMDFall](https://www.mica.edu.vn/perso/Tran-Thi-Thanh-Hai/CMDFALL.html). Check both the source licence and the suitability of individual motions before ingesting.
