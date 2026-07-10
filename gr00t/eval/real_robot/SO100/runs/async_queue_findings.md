# Async Inference Queue Findings For Bimanual SO101

This note summarizes the async inference queue implementation and CSV analysis done for
physical bimanual SO101 inference.

The main question was whether we could remove the chunk-boundary wait by continuously
requesting predictions from the policy server and locally maintaining an action queue:

```text
predict old[0..15]
while robot executes old, request new prediction from latest robot state
when new arrives, splice new suffix into the future queue
repeat so the robot does not wait at chunk boundaries
```

For this experiment, RTC was intentionally disabled. The goal was to test whether client-side
queueing and interpolation could replace the synchronous `get_action -> execute horizon -> wait`
pattern.

## Setup

The inference server should be started without RTC flags:

```bash
python -m gr00t.eval.run_gr00t_server \
  --model_path /home/roboticslab/finetuned-models/bi_so101_clothes/checkpoint-90000 \
  --embodiment_tag new_embodiment \
  --port 5555
```

The real robot eval script used the async branch:

```bash
uv run python eval_bi_so101.py \
  --robot.type=bi_so101_follower \
  --policy_host=localhost \
  --policy_port=5555 \
  --radians=false \
  --control_hz 25 \
  --async_queue_hold_steps=<H> \
  --async_queue_ramp_steps=<R> \
  --async_queue_min_splice_steps=<S>
```

Important horizons:

```text
model meaningful horizon: 16
old eval action_horizon:   8
async queue horizon:      full predicted model horizon
```

In async mode, `--action_horizon=8` is accepted for command compatibility, but the queue uses
the full predicted action chunk.

## Implementation Summary

The implementation is client-side and does not change the policy server protocol.

The bimanual eval loop now:

- creates one background inference worker,
- gives that worker its own `PolicyClient` and ZMQ socket,
- keeps robot hardware access on the main thread,
- requests the first chunk before robot motion starts,
- executes actions at `--control_hz`,
- requests new predictions as soon as possible,
- splices completed predictions into the future action queue,
- holds the last action only if the queue fully underruns.

This preserves the existing synchronous server. The async behavior is built around the blocking
`PolicyClient.get_action()` call by running it in one background thread.

## Async Parameters

### `async_queue_hold_steps`

Number of splice steps that resend the last executed target before ramping.

This was intended as a simple stop-before-ramp stabilizer. In practice, it was bad for this task
because predictions arrive every about 2 control steps. With `hold_steps=1`, the robot repeatedly
received:

```text
hold, ramp, hold, ramp, hold, ramp, ...
```

That produced visible shaking.

Recommendation:

```bash
--async_queue_hold_steps=0
```

### `async_queue_ramp_steps`

Number of splice steps blended from the last executed target into the new chunk.

For a new raw action `new[t]` and previous executed target `prev`, ramped actions are:

```text
(1 - alpha) * prev + alpha * new[t]
```

where alpha increases over the ramp.

Observed behavior:

- `ramp_steps=3` was too aggressive.
- `ramp_steps=5` was the smoothest async setting tested.
- `ramp_steps=8` helped when paired with `min_splice_steps=8`, but still had end-of-ramp jumps.

### `async_queue_min_splice_steps`

Minimum number of executed steps between integrating completed predictions.

Allowed range:

```text
2..8
```

Default:

```bash
--async_queue_min_splice_steps=2
```

This preserves the original async behavior unless explicitly changed.

When this value is greater than 2, predictions still run continuously. The client keeps only the
freshest completed prediction and discards older completed predictions until the minimum splice
interval is reached.

Action-chunk logs record:

```text
chunk_status=integrated
chunk_status=discarded
min_splice_steps=<S>
```

## CSV Files Analyzed

Async files:

```text
async_h1_r3.csv
async_h0_r3.csv
async_h0_r5.csv
async_h0_r5_s4.csv
async_h0_r5_s8.csv
async_h0_r8_s8.csv
```

Companion chunk logs:

```text
*_action_chunks.csv
```

Baselines:

```text
rtc_f1_r3.csv
nonrtc_tail_probe.csv
```

`rtc_f1_r3.csv` remained the best RTC baseline from the previous analysis.

## Metrics

The step CSV contains:

```text
wall_t
chunk_idx
step_idx
step_dt
global_step
queue_depth
action_source
held_action
blend_alpha
<joint>.target_raw
<joint>.target_sent
<joint>.actual
<joint>.error
```

The action-chunk CSV contains:

```text
request_wall_t
response_wall_t
policy_dt
chunk_idx
step_idx
will_execute
request_global_step
response_global_step
skipped_prefix_steps
inserted_suffix_steps
min_splice_steps
chunk_status
<joint>.target_raw
```

Primary metrics:

- Target step L2: command change between consecutive executed targets.
- Target jerk L2: second difference of executed target deltas.
- Sign-change rate: how often per-joint target direction flips.
- Tracking error: absolute `target_sent - actual`.
- Source pattern: how many steps are `raw`, `stitch_ramp`, `stitch_hold`, or `underrun_hold`.
- Chunk cadence: integrated vs discarded chunks and effective splice interval.

## Initial Async Run: Hold Was Bad

Run:

```text
async_h1_r3.csv
```

Settings:

```bash
--async_queue_hold_steps=1
--async_queue_ramp_steps=3
--async_queue_min_splice_steps=2
```

Source counts:

```text
stitch_ramp: 1485
stitch_hold: 1477
raw:            3
underrun_hold:  0
```

The robot almost never executed raw policy actions. It repeatedly alternated between holding the
last command and partially ramping toward a new chunk.

Timing was not the problem:

```text
step wall_dt mean:  ~0.04266 s
policy_dt mean:    ~0.061 s
queue depth:       ~12-13
underruns:         0
```

Conclusion:

```text
hold_steps=1 creates stop-move-stop behavior and should not be used for this task.
```

## Removing Hold

Runs:

```text
async_h0_r3.csv
async_h0_r5.csv
```

Removing hold helped immediately.

| Run | Target Step Mean | Jerk Mean | Jerk P95 | Max Target Jump | Tracking Error Mean |
|---|---:|---:|---:|---:|---:|
| `async_h1_r3` | 1.965 | 3.881 | 11.152 | 36.576 | 1.260 |
| `async_h0_r3` | 3.758 | 3.252 | 9.042 | 26.458 | 1.814 |
| `async_h0_r5` | 2.670 | 1.784 | 4.851 | 16.513 | 1.441 |
| `rtc_f1_r3` | 3.794 | 1.799 | 4.660 | 23.354 | 1.835 |

Best smoothness from these:

```text
async_h0_r5.csv
```

Settings:

```bash
--async_queue_hold_steps=0
--async_queue_ramp_steps=5
--async_queue_min_splice_steps=2
```

This was about as smooth as the best RTC baseline by jerk mean:

```text
async_h0_r5 jerk mean: 1.784
rtc_f1_r3 jerk mean:   1.799
```

But there is an important caveat: `async_h0_r5` is smooth because it constantly damps the policy.
Almost every executed action is a low-alpha ramp action.

Source counts:

```text
raw:          2
stitch_ramp: 1856
```

So the robot is not really executing coherent raw policy chunks. It is executing a heavily filtered
stream.

## Minimum Splice Interval

The next hypothesis was that replacing the queue every 2 steps was too frequent. A new CLI flag was
added:

```bash
--async_queue_min_splice_steps=<2..8>
```

The idea was to allow the robot to execute more of one predicted trajectory before blending into a
new one.

### Splice 4

Run:

```text
async_h0_r5_s4.csv
```

Settings:

```bash
--async_queue_hold_steps=0
--async_queue_ramp_steps=5
--async_queue_min_splice_steps=4
```

Result:

```text
integrated chunks: 433
discarded chunks:  426
raw steps:           4
stitch_ramp steps: 1727
```

This was worse than no minimum splice interval:

```text
jerk mean: 2.659
jerk p95:  7.854
max jump:  28.187
```

Why:

```text
min_splice_steps=4 with ramp_steps=5 means the ramp usually never finishes cleanly.
```

It still mostly ramps forever, but now with larger per-step jumps.

### Splice 8 With Ramp 5

Run:

```text
async_h0_r5_s8.csv
```

Settings:

```bash
--async_queue_hold_steps=0
--async_queue_ramp_steps=5
--async_queue_min_splice_steps=8
```

Result:

```text
integrated chunks: 166
discarded chunks:  489
raw steps:         500
stitch_ramp steps: 824
```

This achieved the intended structure: more raw policy steps were executed.

However, smoothness got worse:

```text
jerk mean: 2.898
jerk p95:  7.055
max jump:  25.805
```

Interpretation:

```text
Executing more raw policy output exposes that the raw chunk values themselves are not very smooth.
```

### Splice 8 With Ramp 8

Run:

```text
async_h0_r8_s8.csv
```

Settings:

```bash
--async_queue_hold_steps=0
--async_queue_ramp_steps=8
--async_queue_min_splice_steps=8
```

Result:

```text
integrated chunks: 173
discarded chunks:  510
raw steps:           8
stitch_ramp steps: 1368
```

This was better than `r5_s8`, but still worse than `h0_r5` for pure smoothness:

| Run | Jerk Mean | Jerk P95 | Jerk P99 | Max Jump | Tracking Error Mean |
|---|---:|---:|---:|---:|---:|
| `async_h0_r5` | 1.784 | 4.851 | 6.660 | 16.513 | 1.441 |
| `async_h0_r5_s8` | 2.898 | 7.055 | 11.360 | 25.805 | 1.992 |
| `async_h0_r8_s8` | 2.570 | 7.295 | 17.203 | 25.601 | 1.905 |
| `rtc_f1_r3` | 1.799 | 4.660 | 8.089 | 23.354 | 1.835 |

In `r8_s8`, the ramp runs:

```text
alpha = 0.125, 0.250, 0.375, 0.500, 0.625, 0.750, 0.875, 1.000
```

The largest target jumps happened at the end of the ramp, especially alpha `0.875` and `1.000`.

Conclusion:

```text
For min_splice_steps=8, ramp_steps=8 still reaches the full raw policy target exactly at the next
splice boundary. Those final ramp steps can be large.
```

## Overall Comparison

| Run | Main Meaning | Jerk Mean | Jerk P95 | Max Jump | Notes |
|---|---|---:|---:|---:|---|
| `async_h1_r3` | hold + short ramp | 3.881 | 11.152 | 36.576 | stop-move-stop shaking |
| `async_h0_r3` | no hold, short ramp | 3.252 | 9.042 | 26.458 | still too aggressive |
| `async_h0_r5` | no hold, damped continuous ramp | 1.784 | 4.851 | 16.513 | smoothest async run |
| `async_h0_r5_s4` | splice every 4 | 2.659 | 7.854 | 28.187 | ramp never finishes cleanly |
| `async_h0_r5_s8` | splice every 8, ramp 5 | 2.898 | 7.055 | 25.805 | more raw policy, less smooth |
| `async_h0_r8_s8` | splice every 8, ramp 8 | 2.570 | 7.295 | 25.601 | better than r5_s8, still jumpy |
| `rtc_f1_r3` | best RTC baseline | 1.799 | 4.660 | 23.354 | best model-side transition |

## Main Findings

1. Async queueing fixed the inference wait problem.

The robot no longer waits at chunk boundaries in the async logs:

```text
wall_dt mean: ~0.043 s
policy_dt mean: ~0.061 s
underrun_hold count: 0
```

So the original boundary pause is solvable by async orchestration.

2. The naive async queue creates a new problem: too-frequent re-stitching.

With `min_splice_steps=2`, the queue integrates a new chunk about every 2 robot steps.
This is why smoothing dominates the behavior.

3. Hold steps are harmful here.

`hold_steps=1` creates visible stop-start motion because the policy completes about every two
control steps.

4. The smoothest async setting is over-damped.

`async_h0_r5` is numerically smooth, but it is smooth because it almost never executes raw policy
steps. It continuously blends from the last command toward a newly predicted chunk.

5. Executing more raw chunk steps hurts smoothness.

`s8` variants are structurally better because they execute more coherent windows, but their jerk is
higher. That points back to raw policy output quality inside the chunk.

6. RTC remains the most principled boundary smoother.

RTC changes the model graph so the new chunk is inpainted from the previous chunk tail. Async
queueing only post-processes commands after prediction. It can remove waiting, but it cannot make
raw chunk internals better.

## Current Best Settings

For pure smoothness:

```bash
--async_queue_hold_steps=0
--async_queue_ramp_steps=5
--async_queue_min_splice_steps=2
```

This corresponds to:

```text
async_h0_r5.csv
```

For the best structural experiment that executes 8-step windows:

```bash
--async_queue_hold_steps=0
--async_queue_ramp_steps=8
--async_queue_min_splice_steps=8
```

This corresponds to:

```text
async_h0_r8_s8.csv
```

But it is not the smoothest.

## Recommendation

The async queue is useful, but it should not replace RTC as implemented here.

Best next direction:

```text
Combine async tail execution with RTC, instead of ditching RTC.
```

RTC should handle model-side chunk continuity. Async orchestration should remove the wall-clock
wait by executing already-predicted tail actions while the next chunk is computed.

That would address both problems separately:

```text
RTC:   smooth new chunk against old chunk tail
async: avoid waiting for policy response at the boundary
```

The pure non-RTC async queue showed that interpolation alone can smooth commands, but it either:

- over-damps the policy and risks poor task progress, or
- executes more raw policy and becomes jerky again.

