"""
Bimanual SO101 Real-Robot Gr00T Policy Evaluation Script

This script runs closed-loop policy evaluation on a bimanual SO101 setup
using the GR00T Policy API.

It defines a local `bi_so101_follower` robot config/type because current
LeRobot releases include `bi_so100_follower` but not a SO101 equivalent.
"""

from collections import deque
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import asdict, dataclass, field
from functools import cached_property
import logging
from pprint import pformat
import time
from typing import Any, Deque, Dict, List

import draccus
from gr00t.policy.server_client import PolicyClient
from lerobot.cameras import CameraConfig
from lerobot.cameras.opencv.configuration_opencv import OpenCVCameraConfig  # noqa: F401
from lerobot.cameras.utils import make_cameras_from_configs
from lerobot.robots import (  # noqa: F401
    Robot,
    RobotConfig,
    koch_follower,
    so100_follower,
    so101_follower,
)
from lerobot.robots.so101_follower import SO101Follower
from lerobot.robots.so101_follower.config_so101_follower import SO101FollowerConfig
from lerobot.utils.utils import init_logging, log_say
from lerobot.utils.visualization_utils import init_rerun, log_rerun_data
import numpy as np
from step_logger import ActionChunkLogger, StepLogger, read_actual_positions


SO101_JOINT_ORDER = [
    "shoulder_pan.pos",
    "shoulder_lift.pos",
    "elbow_flex.pos",
    "wrist_flex.pos",
    "wrist_roll.pos",
    "gripper.pos",
]


def recursive_add_extra_dim(obs: Dict) -> Dict:
    """Recursively add one leading dimension to arrays/scalars in a nested dict."""
    for key, val in obs.items():
        if isinstance(val, np.ndarray):
            obs[key] = val[np.newaxis, ...]
        elif isinstance(val, dict):
            obs[key] = recursive_add_extra_dim(val)
        else:
            obs[key] = [val]
    return obs


@RobotConfig.register_subclass("bi_so101_follower")
@dataclass
class BiSO101FollowerConfig(RobotConfig):
    left_arm_port: str
    right_arm_port: str

    left_arm_disable_torque_on_disconnect: bool = True
    left_arm_max_relative_target: float | dict[str, float] | None = None
    left_arm_use_degrees: bool = False
    right_arm_disable_torque_on_disconnect: bool = True
    right_arm_max_relative_target: float | dict[str, float] | None = None
    right_arm_use_degrees: bool = False

    # Shared cameras for the bimanual rig.
    cameras: dict[str, CameraConfig] = field(default_factory=dict)


class BiSO101Follower(Robot):
    """Bimanual robot wrapper composed of two SO101 follower arms."""

    config_class = BiSO101FollowerConfig
    name = "bi_so101_follower"

    def __init__(self, config: BiSO101FollowerConfig):
        super().__init__(config)
        self.config = config

        left_arm_config = SO101FollowerConfig(
            id=f"{config.id}_left" if config.id else None,
            calibration_dir=config.calibration_dir,
            port=config.left_arm_port,
            disable_torque_on_disconnect=config.left_arm_disable_torque_on_disconnect,
            max_relative_target=config.left_arm_max_relative_target,
            use_degrees=config.left_arm_use_degrees,
            cameras={},
        )
        right_arm_config = SO101FollowerConfig(
            id=f"{config.id}_right" if config.id else None,
            calibration_dir=config.calibration_dir,
            port=config.right_arm_port,
            disable_torque_on_disconnect=config.right_arm_disable_torque_on_disconnect,
            max_relative_target=config.right_arm_max_relative_target,
            use_degrees=config.right_arm_use_degrees,
            cameras={},
        )

        self.left_arm = SO101Follower(left_arm_config)
        self.right_arm = SO101Follower(right_arm_config)
        self.cameras = make_cameras_from_configs(config.cameras)

    @property
    def _motors_ft(self) -> dict[str, type]:
        return {f"left_{motor}.pos": float for motor in self.left_arm.bus.motors} | {
            f"right_{motor}.pos": float for motor in self.right_arm.bus.motors
        }

    @property
    def _cameras_ft(self) -> dict[str, tuple]:
        return {
            cam: (self.config.cameras[cam].height, self.config.cameras[cam].width, 3)
            for cam in self.cameras
        }

    @cached_property
    def observation_features(self) -> dict[str, type | tuple]:
        return {**self._motors_ft, **self._cameras_ft}

    @cached_property
    def action_features(self) -> dict[str, type]:
        return self._motors_ft

    @property
    def is_connected(self) -> bool:
        return (
            self.left_arm.bus.is_connected
            and self.right_arm.bus.is_connected
            and all(cam.is_connected for cam in self.cameras.values())
        )

    def connect(self, calibrate: bool = True) -> None:
        self.left_arm.connect(calibrate)
        self.right_arm.connect(calibrate)
        for cam in self.cameras.values():
            cam.connect()

    @property
    def is_calibrated(self) -> bool:
        return self.left_arm.is_calibrated and self.right_arm.is_calibrated

    def calibrate(self) -> None:
        self.left_arm.calibrate()
        self.right_arm.calibrate()

    def configure(self) -> None:
        self.left_arm.configure()
        self.right_arm.configure()

    def setup_motors(self) -> None:
        self.left_arm.setup_motors()
        self.right_arm.setup_motors()

    def get_observation(self) -> dict[str, Any]:
        obs_dict = {}

        left_obs = self.left_arm.get_observation()
        obs_dict.update({f"left_{key}": value for key, value in left_obs.items()})

        right_obs = self.right_arm.get_observation()
        obs_dict.update({f"right_{key}": value for key, value in right_obs.items()})

        for cam_key, cam in self.cameras.items():
            obs_dict[cam_key] = cam.async_read()

        return obs_dict

    def send_action(self, action: dict[str, Any]) -> dict[str, Any]:
        left_action = {
            key.removeprefix("left_"): value
            for key, value in action.items()
            if key.startswith("left_")
        }
        right_action = {
            key.removeprefix("right_"): value
            for key, value in action.items()
            if key.startswith("right_")
        }

        sent_left = self.left_arm.send_action(left_action)
        sent_right = self.right_arm.send_action(right_action)

        prefixed_left = {f"left_{key}": value for key, value in sent_left.items()}
        prefixed_right = {f"right_{key}": value for key, value in sent_right.items()}
        return {**prefixed_left, **prefixed_right}

    def disconnect(self) -> None:
        self.left_arm.disconnect()
        self.right_arm.disconnect()
        for cam in self.cameras.values():
            cam.disconnect()


class BiSO101Adapter:
    """Convert bimanual SO101 observations/actions to and from GR00T policy format."""

    def __init__(
        self,
        policy_client: PolicyClient,
        camera_keys: List[str],
        left_arm_key: str,
        left_gripper_key: str,
        right_arm_key: str,
        right_gripper_key: str,
        radians: bool = True,
        rtc_options: dict[str, Any] | None = None,
    ):
        self.policy = policy_client
        self.rtc_options = rtc_options
        self.camera_keys = list(camera_keys)
        # The full-garment checkpoint expresses state/action in radians, while the
        # LeRobot SO101 follower reports/accepts arm joints in degrees (when run
        # with use_degrees=True) and the gripper in [0,100] (~degrees). Convert at
        # the boundary: degrees -> radians for state, radians -> degrees for action.
        self.radians = radians

        self.left_arm_key = left_arm_key
        self.left_gripper_key = left_gripper_key
        self.right_arm_key = right_arm_key
        self.right_gripper_key = right_gripper_key

        self.single_arm_joint_order = list(SO101_JOINT_ORDER)

        self.left_joint_keys = [f"left_{joint}" for joint in self.single_arm_joint_order]
        self.right_joint_keys = [f"right_{joint}" for joint in self.single_arm_joint_order]

    def _resolve_camera_keys(self, obs: Dict[str, Any]) -> List[str]:
        if self.camera_keys:
            return self.camera_keys

        inferred = sorted(
            [k for k, v in obs.items() if isinstance(v, np.ndarray) and v.ndim >= 2],
        )
        if not inferred:
            raise ValueError(
                "No camera keys found in observation. Pass camera names with "
                "--camera_keys, e.g. --camera_keys front left_wrist right_wrist.",
            )
        self.camera_keys = inferred
        logging.info("Inferred camera keys for policy input: %s", self.camera_keys)
        return self.camera_keys

    def obs_to_policy_inputs(self, obs: Dict[str, Any]) -> Dict:
        model_obs: Dict[str, Any] = {}

        camera_keys = self._resolve_camera_keys(obs)
        missing_cameras = [key for key in camera_keys if key not in obs]
        if missing_cameras:
            raise KeyError(f"Missing camera observations for keys: {missing_cameras}")
        model_obs["video"] = {key: obs[key] for key in camera_keys}
        logging.info("Video keys sent to policy: %s", list(model_obs["video"].keys()))

        left_state = np.array([obs[key] for key in self.left_joint_keys], dtype=np.float32)
        right_state = np.array([obs[key] for key in self.right_joint_keys], dtype=np.float32)
        if self.radians:
            left_state = np.deg2rad(left_state)
            right_state = np.deg2rad(right_state)
        model_obs["state"] = {
            self.left_arm_key: left_state[:5],
            self.left_gripper_key: left_state[5:6],
            self.right_arm_key: right_state[:5],
            self.right_gripper_key: right_state[5:6],
        }

        model_obs["language"] = {"annotation.human.task_description": obs["lang"]}

        model_obs = recursive_add_extra_dim(model_obs)
        model_obs = recursive_add_extra_dim(model_obs)
        return model_obs

    def decode_action_chunk(self, chunk: Dict[str, np.ndarray], t: int) -> Dict[str, float]:
        required_keys = [
            self.left_arm_key,
            self.left_gripper_key,
            self.right_arm_key,
            self.right_gripper_key,
        ]
        missing = [k for k in required_keys if k not in chunk]
        if missing:
            raise KeyError(
                f"Missing action keys from policy output: {missing}. "
                f"Available keys: {sorted(chunk.keys())}",
            )

        left_arm = np.asarray(chunk[self.left_arm_key][0][t], dtype=np.float32)
        left_gripper = np.asarray(chunk[self.left_gripper_key][0][t], dtype=np.float32)
        right_arm = np.asarray(chunk[self.right_arm_key][0][t], dtype=np.float32)
        right_gripper = np.asarray(chunk[self.right_gripper_key][0][t], dtype=np.float32)

        left_full = np.concatenate([left_arm, left_gripper], axis=0)
        right_full = np.concatenate([right_arm, right_gripper], axis=0)
        if self.radians:
            left_full = np.rad2deg(left_full)
            right_full = np.rad2deg(right_full)

        if left_full.shape[0] != 6 or right_full.shape[0] != 6:
            raise ValueError(
                "Expected 6 joints per arm (5 arm + 1 gripper). "
                f"Got left={left_full.shape[0]} right={right_full.shape[0]}.",
            )

        action: Dict[str, float] = {}
        for i, joint_name in enumerate(self.single_arm_joint_order):
            action[f"left_{joint_name}"] = float(left_full[i])
            action[f"right_{joint_name}"] = float(right_full[i])
        return action

    def get_action(self, obs: Dict[str, Any]) -> List[Dict[str, float]]:
        model_input = self.obs_to_policy_inputs(obs)
        action_chunk, _ = self.policy.get_action(model_input, self.rtc_options)

        any_key = next(iter(action_chunk.keys()))
        horizon = action_chunk[any_key].shape[1]
        return [self.decode_action_chunk(action_chunk, t) for t in range(horizon)]


@dataclass
class EvalConfig:
    """Command-line configuration for bimanual SO101 policy evaluation."""

    robot: RobotConfig
    policy_host: str = "localhost"
    policy_port: int = 5555
    action_horizon: int = 8
    # Control-loop rate (Hz): each executed action step is held ~1/control_hz s
    # before the next command is sent. Lower = more dwell per command (can reduce
    # shaking) but slower task execution.
    control_hz: float = 25.0
    lang_instruction: str = "Use both arms to pick and place."
    play_sounds: bool = False
    timeout: int = 0  # 0 means run until interrupted
    display_data: bool = False  # Stream cameras/state/action to a rerun viewer

    # If set, buffer per-step target/actual telemetry in RAM and write a single
    # CSV here at the end of the run. Enables one extra Present_Position read per
    # arm per executed step (the +1 read/step), which slightly slows the loop.
    # Name the file by the knob config (e.g. ah16_p12.csv) to compare runs.
    log_csv: str = ""

    # If left empty, camera keys are inferred from observation arrays.
    camera_keys: List[str] = field(default_factory=list)

    # State/action modality keys expected by the policy.
    left_arm_key: str = "left_arm"
    left_gripper_key: str = "left_gripper"
    right_arm_key: str = "right_arm"
    right_gripper_key: str = "right_gripper"

    # The full-garment checkpoint uses radians for state/action. Keep True and run
    # the robot with --robot.{left,right}_arm_use_degrees=true so the deg<->rad
    # conversion at the script boundary is valid.
    radians: bool = True

    rtc_overlap_steps: int = 0
    """Enable Real-Time Chunking with this many overlapped steps. 0 disables RTC."""

    rtc_frozen_steps: int = 0
    """Number of overlapped RTC steps to keep fixed from the previous chunk."""

    rtc_ramp_rate: float = 3.0
    """Exponential ramp rate used to blend unfrozen overlapped RTC steps."""

    rtc_action_horizon: int | None = None
    """Previous chunk horizon used for RTC slicing. Defaults to the model output horizon."""

    async_queue_hold_steps: int = 1
    """Number of splice steps that resend the last executed target before ramping."""

    async_queue_ramp_steps: int = 3
    """Number of splice steps blended from last executed target into the new chunk."""

    async_queue_min_splice_steps: int = 2
    """Minimum executed steps between integrating completed async predictions. Range: 2..8."""


@dataclass
class PredictionResult:
    chunk_idx: int
    request_global_step: int
    request_wall_t: float
    response_wall_t: float
    actions: List[Dict[str, float]]


@dataclass
class QueuedAction:
    action: Dict[str, float]
    chunk_idx: int
    step_idx: int
    action_source: str = "raw"
    held_action: bool = False
    blend_alpha: float | None = 1.0


class AsyncPolicyWorker:
    """Run blocking PolicyClient calls on one background thread."""

    def __init__(self, cfg: EvalConfig, camera_keys: List[str]):
        self.cfg = cfg
        self.camera_keys = list(camera_keys)
        self.executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="policy-queue")
        self.policy: BiSO101Adapter | None = None

    def _get_policy(self) -> BiSO101Adapter:
        if self.policy is None:
            policy_client = PolicyClient(host=self.cfg.policy_host, port=self.cfg.policy_port)
            self.policy = BiSO101Adapter(
                policy_client,
                camera_keys=self.camera_keys,
                left_arm_key=self.cfg.left_arm_key,
                left_gripper_key=self.cfg.left_gripper_key,
                right_arm_key=self.cfg.right_arm_key,
                right_gripper_key=self.cfg.right_gripper_key,
                radians=self.cfg.radians,
                rtc_options=None,
            )
        return self.policy

    def submit(
        self,
        obs: Dict[str, Any],
        chunk_idx: int,
        request_global_step: int,
    ) -> Future[PredictionResult]:
        return self.executor.submit(self._predict, obs, chunk_idx, request_global_step)

    def _predict(
        self,
        obs: Dict[str, Any],
        chunk_idx: int,
        request_global_step: int,
    ) -> PredictionResult:
        request_wall_t = time.time()
        actions = self._get_policy().get_action(obs)
        response_wall_t = time.time()
        return PredictionResult(
            chunk_idx=chunk_idx,
            request_global_step=request_global_step,
            request_wall_t=request_wall_t,
            response_wall_t=response_wall_t,
            actions=actions,
        )

    def shutdown(self) -> None:
        self.executor.shutdown(wait=False, cancel_futures=True)


def blend_actions(
    previous_action: Dict[str, float],
    next_action: Dict[str, float],
    alpha: float,
) -> Dict[str, float]:
    blended: Dict[str, float] = {}
    for key, next_value in next_action.items():
        previous_value = previous_action.get(key, next_value)
        blended[key] = (1.0 - alpha) * previous_value + alpha * next_value
    return blended


def build_queued_suffix(
    result: PredictionResult,
    skip_steps: int,
    last_executed_action: Dict[str, float] | None,
    hold_steps: int,
    ramp_steps: int,
) -> List[QueuedAction]:
    suffix: List[QueuedAction] = []
    for suffix_idx, raw_action in enumerate(result.actions[skip_steps:]):
        step_idx = skip_steps + suffix_idx
        if last_executed_action is None:
            suffix.append(QueuedAction(raw_action, result.chunk_idx, step_idx))
            continue

        if suffix_idx < hold_steps:
            suffix.append(
                QueuedAction(
                    dict(last_executed_action),
                    result.chunk_idx,
                    step_idx,
                    action_source="stitch_hold",
                    held_action=True,
                    blend_alpha=0.0,
                )
            )
            continue

        ramp_idx = suffix_idx - hold_steps
        if ramp_steps > 0 and ramp_idx < ramp_steps:
            alpha = (ramp_idx + 1) / ramp_steps
            suffix.append(
                QueuedAction(
                    blend_actions(last_executed_action, raw_action, alpha),
                    result.chunk_idx,
                    step_idx,
                    action_source="stitch_ramp",
                    blend_alpha=alpha,
                )
            )
            continue

        suffix.append(QueuedAction(raw_action, result.chunk_idx, step_idx))
    return suffix


@draccus.wrap()
def eval(cfg: EvalConfig):
    init_logging()
    logging.info(pformat(asdict(cfg)))

    if not isinstance(cfg.robot, BiSO101FollowerConfig):
        raise ValueError(
            "This script is for bimanual SO101 only. Use "
            "--robot.type=bi_so101_follower with --robot.left_arm_port and --robot.right_arm_port.",
        )
    robot = BiSO101Follower(cfg.robot)

    if cfg.display_data:
        init_rerun(session_name="bi_so101_inference")

    robot.connect()
    log_say("Initializing bimanual SO101 robot", cfg.play_sounds, blocking=True)

    if cfg.control_hz <= 0:
        raise ValueError(f"--control_hz must be positive; got {cfg.control_hz}.")
    if cfg.async_queue_hold_steps < 0:
        raise ValueError(
            f"--async_queue_hold_steps must be non-negative; got {cfg.async_queue_hold_steps}."
        )
    if cfg.async_queue_ramp_steps < 0:
        raise ValueError(
            f"--async_queue_ramp_steps must be non-negative; got {cfg.async_queue_ramp_steps}."
        )
    if not 2 <= cfg.async_queue_min_splice_steps <= 8:
        raise ValueError(
            "--async_queue_min_splice_steps must be between 2 and 8; "
            f"got {cfg.async_queue_min_splice_steps}."
        )
    if cfg.rtc_overlap_steps > 0:
        raise ValueError(
            "This async queue experiment disables eval-side RTC. Run with "
            "--rtc_overlap_steps=0 and start the policy server without RTC flags."
        )

    # Prefer the robot's configured camera names (deterministic) over inferring
    # them from observation arrays — a cold first frame can otherwise drop a
    # camera (e.g. 'top') from the inferred set and cache that for the whole run.
    camera_keys = cfg.camera_keys or list(cfg.robot.cameras.keys())
    joint_keys = [f"left_{joint}" for joint in SO101_JOINT_ORDER] + [
        f"right_{joint}" for joint in SO101_JOINT_ORDER
    ]
    logging.info("Using camera keys: %s", camera_keys)
    logging.info(
        "Async inference queue enabled: hold_steps=%d, ramp_steps=%d, min_splice_steps=%d. "
        "Server-side RTC must also be disabled for this experiment.",
        cfg.async_queue_hold_steps,
        cfg.async_queue_ramp_steps,
        cfg.async_queue_min_splice_steps,
    )
    if cfg.action_horizon:
        logging.info(
            "--action_horizon=%s is accepted for CLI compatibility but ignored by the async "
            "queue; the full predicted model horizon is queued.",
            cfg.action_horizon,
        )

    policy_worker = AsyncPolicyWorker(cfg, camera_keys)
    log_say(
        f'Policy ready with instruction: "{cfg.lang_instruction}"',
        cfg.play_sounds,
        blocking=True,
    )

    step_logger = StepLogger(cfg.log_csv, joint_keys=joint_keys)
    chunk_logger = ActionChunkLogger(cfg.log_csv, joint_keys=joint_keys)
    if step_logger.enabled:
        logging.info("Logging per-step target/actual telemetry to %s", cfg.log_csv)
        logging.info("Logging full predicted action chunks to %s", chunk_logger.path)

    start_t = time.time()
    global_step = 0
    next_chunk_idx = 0
    step_period = 1.0 / cfg.control_hz
    pending_future: Future[PredictionResult] | None = None
    completed_result: PredictionResult | None = None
    action_queue: Deque[QueuedAction] = deque()
    last_executed_action: Dict[str, float] | None = None
    last_policy_obs: Dict[str, Any] | None = None
    last_splice_global_step: int | None = None
    underrun_steps = 0
    underrun_warning_period = max(1, int(cfg.control_hz))

    def capture_policy_observation() -> Dict[str, Any]:
        obs = robot.get_observation()
        obs["lang"] = cfg.lang_instruction
        return obs

    def submit_prediction() -> None:
        nonlocal last_policy_obs, next_chunk_idx, pending_future
        if pending_future is not None:
            raise RuntimeError("Cannot submit a new prediction while one is already pending.")

        obs = capture_policy_observation()
        last_policy_obs = obs
        pending_future = policy_worker.submit(obs, next_chunk_idx, global_step)
        logging.info(
            "Submitted policy chunk %d at global_step=%d queue_depth=%d",
            next_chunk_idx,
            global_step,
            len(action_queue),
        )
        next_chunk_idx += 1

    def can_integrate_prediction(result: PredictionResult) -> bool:
        if last_splice_global_step is None:
            return True
        if len(action_queue) == 0:
            return True
        return (global_step - last_splice_global_step) >= cfg.async_queue_min_splice_steps

    def integrate_prediction(result: PredictionResult) -> None:
        nonlocal action_queue, last_splice_global_step
        skipped_prefix_steps = min(
            max(global_step - result.request_global_step, 0),
            len(result.actions),
        )
        queued_suffix = build_queued_suffix(
            result=result,
            skip_steps=skipped_prefix_steps,
            last_executed_action=last_executed_action,
            hold_steps=cfg.async_queue_hold_steps,
            ramp_steps=cfg.async_queue_ramp_steps,
        )
        old_queue_depth = len(action_queue)
        action_queue.clear()
        action_queue.extend(queued_suffix)
        chunk_logger.log_chunk(
            request_wall_t=result.request_wall_t,
            response_wall_t=result.response_wall_t,
            chunk_idx=result.chunk_idx,
            actions=result.actions,
            execute_horizon=None,
            request_global_step=result.request_global_step,
            response_global_step=global_step,
            skipped_prefix_steps=skipped_prefix_steps,
            inserted_suffix_steps=len(queued_suffix),
            min_splice_steps=cfg.async_queue_min_splice_steps,
            chunk_status="integrated",
        )
        last_splice_global_step = global_step
        logging.info(
            "Integrated chunk %d: policy_dt=%.1fms request_step=%d response_step=%d "
            "skipped=%d inserted=%d queue_depth=%d->%d min_splice_steps=%d",
            result.chunk_idx,
            1e3 * (result.response_wall_t - result.request_wall_t),
            result.request_global_step,
            global_step,
            skipped_prefix_steps,
            len(queued_suffix),
            old_queue_depth,
            len(action_queue),
            cfg.async_queue_min_splice_steps,
        )

    def log_discarded_prediction(result: PredictionResult) -> None:
        skipped_prefix_steps = min(
            max(global_step - result.request_global_step, 0),
            len(result.actions),
        )
        chunk_logger.log_chunk(
            request_wall_t=result.request_wall_t,
            response_wall_t=result.response_wall_t,
            chunk_idx=result.chunk_idx,
            actions=result.actions,
            execute_horizon=None,
            request_global_step=result.request_global_step,
            response_global_step=global_step,
            skipped_prefix_steps=skipped_prefix_steps,
            inserted_suffix_steps=0,
            min_splice_steps=cfg.async_queue_min_splice_steps,
            chunk_status="discarded",
        )

    logging.info("Control loop rate: %.1f Hz (%.1f ms/step)", cfg.control_hz, 1e3 * step_period)
    try:
        submit_prediction()
        logging.info("Waiting for initial policy chunk before starting robot motion.")
        first_result = pending_future.result()
        pending_future = None
        integrate_prediction(first_result)
        submit_prediction()

        while True:
            if cfg.timeout > 0 and (time.time() - start_t) >= cfg.timeout:
                logging.info("Timeout reached (%ss). Exiting eval loop.", cfg.timeout)
                break

            tic = time.time()
            if pending_future is not None and pending_future.done():
                result = pending_future.result()
                pending_future = None
                if completed_result is not None:
                    log_discarded_prediction(completed_result)
                completed_result = result

            if completed_result is not None and can_integrate_prediction(completed_result):
                integrate_prediction(completed_result)
                completed_result = None

            if pending_future is None:
                submit_prediction()

            if action_queue:
                queued_action = action_queue.popleft()
            elif last_executed_action is not None:
                underrun_steps += 1
                if underrun_steps == 1 or underrun_steps % underrun_warning_period == 0:
                    logging.warning(
                        "Async action queue underrun at global_step=%d; holding last action.",
                        global_step,
                    )
                queued_action = QueuedAction(
                    dict(last_executed_action),
                    chunk_idx=-1,
                    step_idx=-1,
                    action_source="underrun_hold",
                    held_action=True,
                    blend_alpha=0.0,
                )
            else:
                logging.warning("Action queue empty before first action; waiting for policy.")
                if pending_future is None:
                    submit_prediction()
                result = pending_future.result()
                pending_future = None
                integrate_prediction(result)
                continue

            if cfg.display_data and last_policy_obs is not None:
                log_rerun_data(observation=last_policy_obs, action=queued_action.action)

            # send_action returns the goal actually sent (post max_relative_target clip).
            sent = robot.send_action(queued_action.action)
            toc = time.time()
            if toc - tic < step_period:
                time.sleep(step_period - (toc - tic))

            # +1 read/step (per arm): sample where the joints actually got to
            # after the command's dwell, so target vs actual is captured at step rate.
            if step_logger.enabled:
                actual = read_actual_positions(robot.left_arm.bus, prefix="left_")
                actual.update(read_actual_positions(robot.right_arm.bus, prefix="right_"))
                step_logger.log_step(
                    wall_t=time.time(),
                    chunk_idx=queued_action.chunk_idx,
                    step_idx=queued_action.step_idx,
                    step_dt=time.time() - tic,
                    target_raw=queued_action.action,
                    target_sent=sent,
                    actual=actual,
                    global_step=global_step,
                    queue_depth=len(action_queue),
                    action_source=queued_action.action_source,
                    held_action=queued_action.held_action,
                    blend_alpha=queued_action.blend_alpha,
                )

            last_executed_action = dict(queued_action.action)
            global_step += 1
    except KeyboardInterrupt:
        logging.info("Interrupted by user.")
    finally:
        policy_worker.shutdown()
        step_logger.write()
        chunk_logger.write()
        robot.disconnect()
        logging.info("Robot disconnected.")


if __name__ == "__main__":
    eval()
