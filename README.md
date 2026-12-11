# Simulation

## Phase 1 — activity recognition from a moving observer

The pilot tests whether observer motion helps distinguish falls, quick sits and bends. It replays each procedural human motion while a scripted camera stands, walks or turns.

- [Experiment plan](phase1/README.md)
- [Setup, checkpoint resume and current status](phase1/IMPLEMENTATION.md)
- [Matched test results](phase1/results/pilot-summary.json)
- [Local test alert from the stop replay](phase1/results/test-alert.json)

The verified fallback uses MuJoCo EGL and 54 matched RGB episodes. The H100 also passed Newton/MJWarp physics, RGB and depth camera checks, and a Cartpole checkpoint resume in the remote `g1-phase1` tmux session. See the [Newton smoke results](phase1/results/newton-smoke.json) and [scripted stop replay](phase1/results/samples/scripted-stop.gif).

The corrected room keeps the chair clear of the ordinary-motion path and aligns the quick-sit replay with the seat. See the [three G1 views](phase1/results/samples/g1-seated-replay.jpg), [oblique seat contact view](phase1/results/samples/seated-replay-oblique.jpg), and [automated geometry checks](phase1/results/replay-geometry.json). The matched classifier results linked above use the original layout.

The [measured G1 benchmark](phase1/results/g1-recognition-summary.json) uses the corrected Newton recordings. Vision alone scored 0.621 macro-F1, compared with 0.548 for vision plus measured joint and IMU feedback. In the [live simulated G1 replay](phase1/results/samples/g1-live-stop.gif), the held-out fall triggered a stop request and a local alert, with [measured confirmation](phase1/results/g1-live-response.json) 1.12 seconds later.

## Phase 2 — care-home simulation

See the [Phase 2 folder](phase2/README.md) for the G1 configuration audit, two-grip stopping probes, matched armchair recordings, sensor fault streams, and local incident replay.

Phase 2 also includes [walker, reach, and floor-state scenarios](phase2/results/extended-review.json), a lower-grip partial-occlusion challenge, and a [frozen-model transfer check](phase2/results/frozen-transfer.json).

See the [Phase 2 recognition repair](phase2/README.md#recognition-failure-repair-and-stopping-follow-up) for the improved synthetic RGB event rule, live stop demonstration, and unresolved turn-stopping failures.
