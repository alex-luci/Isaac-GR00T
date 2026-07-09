# RTC Inference Findings For Bimanual SO101

This note summarizes the RTC debugging and CSV analysis done for physical bimanual SO101 inference.

The main question was whether the visible robot jerk/back-and-forth motion came from:

- policy output quality,
- chunk-boundary discontinuities,
- RTC parameter choice,
- hardware/camera problems,
- or inference/control-loop orchestration.

## Setup

The relevant run configuration was:

```bash
python -m gr00t.eval.run_gr00t_server \
  --model_path /home/roboticslab/finetuned-models/bi_so101_clothes/checkpoint-90000 \
  --embodiment_tag new_embodiment \
  --port 5555 \
  --rtc_overlap_steps=<N> \
  --rtc_frozen_steps=<N> \
  --rtc_ramp_rate=<R> \
  --rtc_action_horizon=16
```

The real robot eval script used:

```bash
uv run python eval_bi_so101.py \
  --action_horizon=8 \
  --control_hz 25 \
  --radians=false
```

Important horizons:

```text
model padded tensor horizon:       40
new_embodiment meaningful horizon: 16
eval execution horizon:             8
```

The server predicts a meaningful `new_embodiment` chunk of 16 actions. The eval script executes only the first 8 actions, then asks for the next chunk.

That means the next chunk should overlap against the unexecuted tail of the previous chunk:

```text
previous model chunk: 0..15
eval executes:        0..7
RTC should reuse:     8..15
```

So the coherent RTC setting is:

```bash
--rtc_action_horizon=16
--rtc_overlap_steps=8
```

Using `--rtc_action_horizon=8` was wrong for this checkpoint. It caused RTC to copy previous steps `0..7`, which had already been executed. That can cause replay/backtracking.

## RTC Parameters

### `rtc_action_horizon`

This does not change how many actions the server predicts. It tells RTC how many steps in the previous chunk are meaningful before padding.

For this checkpoint:

```bash
--rtc_action_horizon=16
```

Using `8` makes RTC overlap the already-executed part of the previous chunk. Using `40` risks overlapping padded or less meaningful trailing model outputs.

### `rtc_overlap_steps`

This controls how many steps at the start of the new chunk are initialized from the tail of the previous chunk.

For this setup:

```text
rtc_action_horizon=16
eval action_horizon=8
```

So:

```bash
--rtc_overlap_steps=8
```

is the coherent value. It copies previous steps `8..15`.

The `os4` runs were visually and numerically bad because current RTC slicing copies the last `overlap_steps`. With `overlap_steps=4`, it copies previous steps `12..15`, skipping over `8..11`. That creates a boundary jump.

### `rtc_frozen_steps`

This controls how many overlapped steps are copied exactly and not denoised.

Higher values increase boundary continuity but can create a hold/correct pattern. In the CSVs, `frozen_steps=2` was too sticky.

### `rtc_ramp_rate`

This controls how quickly the non-frozen overlap steps transition from old chunk influence to new model prediction.

Higher values are more responsive. Lower values are stickier/smoother but can resist progress.

## Camera Issue

The original camera failure was unrelated to RTC.

The failure:

```text
OpenCVCamera(/dev/video4) read failed (status=False)
```

was reproduced with direct OpenCV probing. `/dev/video4` could read by itself, but `/dev/video2` and `/dev/video4` could not stream together. Whichever wrist camera opened first got frames, and the other returned `False`.

The device paths showed both wrist cameras on the same USB controller/hub:

```text
/dev/video2: pci-0000:81:00.0-usb-0:1.1.3.2
/dev/video4: pci-0000:81:00.0-usb-0:1.1.3.3
```

That was a USB topology/bandwidth/device issue, not a GR00T issue.

## CSV Files Analyzed

RTC files included:

```text
rtc_f0_r2_os8.csv
rtc_f0_r3_os8.csv
rtc_f1_r1.csv
rtc_f1_r2.csv
rtc_f1_r3.csv
rtc_f1_r4_os8.csv
rtc_f2_r1.csv
```

`*_os4.csv` files were excluded from final ranking because overlap 4 is structurally wrong for this setup and was clearly much jerkier.

Non-RTC comparison file:

```text
test1_ah8_ctrl_25.csv
```

This was the relevant non-RTC run at 25 Hz and action horizon 8.

## Main Metrics

The CSVs contain, per step:

```text
wall_t
chunk_idx
step_idx
step_dt
<joint>.target_raw
<joint>.target_sent
<joint>.actual
<joint>.error
```

Metrics used:

- Boundary target delta: command change from `step 7 -> next chunk step 0`.
- Intra-chunk target delta: command changes where both samples are inside the same chunk.
- Intra-chunk acceleration: second difference inside one chunk.
- Intra-chunk jerk: third difference inside one chunk.
- Direction flip rate: per-joint target velocity sign reversals inside chunks.
- Stop rate: per-joint large movement followed by near-zero movement inside chunks.
- Actual boundary delta: actual joint position change from `step 7 -> next chunk step 0`.
- Wall-clock gap: time between logged commands at normal steps vs chunk boundaries.

## Overlap 4 Findings

All `os4` runs were bad:

```text
f1_r1_os4 command jerk mean: 13.64
f1_r2_os4 command jerk mean: 15.39
f1_r3_os4 command jerk mean: 15.61
```

Compared with `os8` runs:

```text
f1_r3_os8 command jerk mean: 2.69
f0_r2_os8 command jerk mean: 2.29
```

Boundary jumps were also about 5x larger:

```text
f1_r1_os4 boundary jump mean: 20.57
f1_r2_os4 boundary jump mean: 22.11
f1_r3_os4 boundary jump mean: 20.40
```

Compared with:

```text
f1_r3_os8 boundary jump mean: 3.80
```

Conclusion:

```text
Do not use rtc_overlap_steps=4 with current RTC slicing for action_horizon=8 and rtc_action_horizon=16.
```

## Best Chunk Boundary Transition

Boundary means `step 7 -> next chunk step 0`, target command L2 change.

| Run | Boundary Mean | Boundary P95 | Actual Boundary Mean |
|---|---:|---:|---:|
| `rtc_f1_r3` | 3.795 | 11.556 | 5.266 |
| `rtc_f1_r1` | 3.888 | 10.903 | 5.631 |
| `rtc_f2_r1` | 4.043 | 9.773 | 5.996 |
| `rtc_f1_r2` | 4.560 | 10.423 | 7.031 |
| `rtc_f0_r2_os8` | 4.742 | 13.117 | 5.721 |
| `rtc_f1_r4_os8` | 4.940 | 12.606 | 7.097 |
| `rtc_f0_r3_os8` | 5.073 | 13.403 | 6.255 |

Best chunk transition:

```text
rtc_f1_r3.csv
```

Equivalent server settings:

```bash
--rtc_overlap_steps=8
--rtc_frozen_steps=1
--rtc_ramp_rate=3.0
--rtc_action_horizon=16
```

`rtc_f1_r1` is close and has slightly better p95, but `rtc_f1_r3` has the best mean boundary jump and best actual boundary movement.

## Best Intra-Chunk Smoothness

This ignores all chunk transitions and measures only windows entirely inside one chunk.

| Run | Intra Jerk Mean | Intra Jerk P95 | Intra Accel Mean | Direction Flip Rate | Stop Rate |
|---|---:|---:|---:|---:|---:|
| `rtc_f0_r3_os8` | 1.708 | 3.101 | 1.364 | 0.0618 | 0.0134 |
| `rtc_f0_r2_os8` | 1.797 | 3.415 | 1.397 | 0.0810 | 0.0181 |
| `rtc_f1_r3` | 1.861 | 3.792 | 1.512 | 0.0972 | 0.0232 |
| `rtc_f1_r4_os8` | 1.964 | 4.128 | 1.728 | 0.0590 | 0.0195 |
| `rtc_f1_r2` | 2.043 | 4.005 | 1.619 | 0.0687 | 0.0174 |
| `rtc_f1_r1` | 2.138 | 4.060 | 1.547 | 0.0912 | 0.0242 |
| `rtc_f2_r1` | 2.741 | 6.111 | 1.915 | 0.1478 | 0.0235 |

Best inside-chunk smoothness:

```text
rtc_f0_r3_os8.csv
```

But that run has the worst boundary transition among the `os8` RTC runs.

## Overall Best For The Main Problem

The main observed issue was chunk-transition jerk. For that problem, choose:

```text
rtc_f1_r3.csv
```

Settings:

```bash
--rtc_overlap_steps=8
--rtc_frozen_steps=1
--rtc_ramp_rate=3.0
--rtc_action_horizon=16
```

If the priority changes to inside-chunk smoothness instead of chunk-boundary smoothness, `f0_r3_os8` is smoother inside chunks, but it has worse transitions.

## Non-RTC AH8 25 Hz Comparison

Relevant file:

```text
test1_ah8_ctrl_25.csv
```

Boundary-only comparison:

| Run | Target Boundary Mean | Boundary / Intra Ratio | Actual Boundary Mean | Boundary Wall Time |
|---|---:|---:|---:|---:|
| non-RTC `test1_ah8_ctrl_25` | 6.999 | 1.688x | 5.817 | 0.1085s |
| RTC `rtc_f1_r3` | 3.795 | 1.000x | 5.266 | 0.1102s |
| RTC `rtc_f1_r1` | 3.888 | 0.980x | 5.631 | 0.1058s |

The non-RTC file confirms the original boundary problem:

```text
Without RTC, the commanded target jump at chunk boundaries is about 1.69x normal intra-chunk movement.
With rtc_f1_r3, the commanded boundary jump is about equal to normal intra-chunk movement.
```

So RTC fixed the target command discontinuity.

Non-RTC largest boundary artifacts:

```text
chunk 51 -> 52: L2 23.48, right_shoulder_lift delta -15.43
chunk 102 -> 103: L2 20.63, right_elbow_flex delta +14.88
chunk 11 -> 12: L2 19.86, right_shoulder_lift delta +12.00
```

With `rtc_f1_r3`, boundary per-joint boundary/intra ratios are close to 1.0. With non-RTC they are often near 2.0.

## Values And Artifacts

The target values look plausible. There was no evidence of garbage values or clipping:

```text
target_raw == target_sent
raw-sent max difference: 0
```

Example ranges from `rtc_f1_r3`:

| Joint | Target Min | Target Max |
|---|---:|---:|
| left_shoulder_lift | -110.755 | 52.589 |
| left_elbow_flex | -69.143 | 96.092 |
| right_shoulder_lift | -109.903 | 64.950 |
| right_elbow_flex | -84.335 | 95.943 |
| right_wrist_flex | 9.250 | 103.097 |
| right_gripper | 0.907 | 44.836 |

These are plausible for the configured robot/action representation.

There are still sudden changes inside chunks. Example from `rtc_f1_r3`:

```text
chunk 79, step 0 -> 1:
  L2 jump 23.35
  biggest joint: right_shoulder_lift +14.4

chunk 58, step 0 -> 1:
  L2 jump 21.83
  biggest joint: right_shoulder_lift -15.1

chunk 118, step 0 -> 1:
  L2 jump 20.42
  biggest joint: right_elbow_flex +12.0
```

These are policy output artifacts inside the predicted chunk. RTC cannot fully fix them because RTC only constrains the beginning of the next chunk.

## Orchestration And Timing

The wall-clock timing shows a consistent inference gap at chunk boundaries:

```text
normal intra-step wall_dt: ~0.0426s
boundary wall_dt:         ~0.105s to 0.110s
```

For `rtc_f1_r3`:

```text
target intra delta mean:      3.7937
target boundary delta mean:   3.7950
actual intra delta mean:      3.1007
actual boundary delta mean:   5.2662
boundary wall_dt mean:        0.1102s
```

This means the commanded boundary target is normal, but the robot has about 2.6x more time at the boundary because the loop waits for inference. That can look like a pause, settle, or sudden catch-up even if the next target is reasonable.

This is an orchestration/inference-latency issue.

## Diagnosis

The data separates the problem into three parts:

### 1. Original chunk-boundary command discontinuity

This was a policy/chunking artifact.

Evidence:

```text
non-RTC boundary target jump: 6.999
rtc_f1_r3 boundary target jump: 3.795
```

RTC fixed this.

### 2. Remaining visible boundary jerk

This is mostly orchestration/inference latency.

Evidence:

```text
normal control step: ~0.0426s
chunk boundary gap: ~0.110s
```

Even with good target continuity, actual robot movement at the boundary is larger than intra-chunk actual movement.

### 3. Inside-chunk sudden changes

These are policy output quality issues. RTC cannot solve them.

Evidence:

```text
largest intra-chunk jumps can be larger than largest boundary jumps.
```

## Recommended Current RTC Setting

Use:

```bash
--rtc_overlap_steps=8
--rtc_frozen_steps=1
--rtc_ramp_rate=3.0
--rtc_action_horizon=16
```

This corresponds to:

```text
rtc_f1_r3.csv
```

It gives the best chunk-boundary transition, which is the main issue RTC is meant to solve.

## Recommended Next Engineering Work

Further RTC parameter tuning is unlikely to fix the remaining visible jerk. The next improvements should target the control loop:

1. Start next inference before the current 8 actions are exhausted.
2. Keep command publishing at fixed 25 Hz while inference is running.
3. Use a buffer so the robot never waits at a chunk boundary.
4. Add execution-side velocity/acceleration limiting.
5. Optionally smooth target commands inside chunks, but this may add lag.

The most important next change is asynchronous/overlapped inference. The current loop executes 8 actions, then waits for inference, producing a boundary wall-clock gap of about 110 ms.

## Final Recommendation

For the current synchronous eval script:

```bash
--rtc_overlap_steps=8
--rtc_frozen_steps=1
--rtc_ramp_rate=3.0
--rtc_action_horizon=16
```

For the next code change:

```text
Implement asynchronous prefetch of the next action chunk so chunk boundary wall_dt stays near 0.04s instead of 0.11s.
```
