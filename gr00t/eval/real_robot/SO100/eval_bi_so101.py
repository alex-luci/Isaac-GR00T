"""
Bimanual SO101 Real-Robot Gr00T Policy Evaluation Script

This script runs closed-loop policy evaluation on a bimanual SO101 setup
using the GR00T Policy API.

It defines a local `bi_so101_follower` robot config/type because current
LeRobot releases include `bi_so100_follower` but not a SO101 equivalent.
"""

from dataclasses import asdict, dataclass, field
from functools import cached_property
import logging
from pprint import pformat
import time
from typing import Any, Dict, List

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

        self.single_arm_joint_order = [
            "shoulder_pan.pos",
            "shoulder_lift.pos",
            "elbow_flex.pos",
            "wrist_flex.pos",
            "wrist_roll.pos",
            "gripper.pos",
        ]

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

    policy_client = PolicyClient(host=cfg.policy_host, port=cfg.policy_port)
    # Prefer the robot's configured camera names (deterministic) over inferring
    # them from observation arrays — a cold first frame can otherwise drop a
    # camera (e.g. 'top') from the inferred set and cache that for the whole run.
    camera_keys = cfg.camera_keys or list(cfg.robot.cameras.keys())
    rtc_options = None
    if cfg.rtc_overlap_steps > 0:
        rtc_options = {
            "rtc_overlap_steps": cfg.rtc_overlap_steps,
            "rtc_frozen_steps": cfg.rtc_frozen_steps,
            "rtc_ramp_rate": cfg.rtc_ramp_rate,
        }
        if cfg.rtc_action_horizon is not None:
            rtc_options["action_horizon"] = cfg.rtc_action_horizon
        logging.info("RTC options: %s", rtc_options)
    policy = BiSO101Adapter(
        policy_client,
        camera_keys=camera_keys,
        left_arm_key=cfg.left_arm_key,
        left_gripper_key=cfg.left_gripper_key,
        right_arm_key=cfg.right_arm_key,
        right_gripper_key=cfg.right_gripper_key,
        radians=cfg.radians,
        rtc_options=rtc_options,
    )
    log_say(
        f'Policy ready with instruction: "{cfg.lang_instruction}"',
        cfg.play_sounds,
        blocking=True,
    )

    step_logger = StepLogger(
        cfg.log_csv, joint_keys=policy.left_joint_keys + policy.right_joint_keys
    )
    chunk_logger = ActionChunkLogger(
        cfg.log_csv, joint_keys=policy.left_joint_keys + policy.right_joint_keys
    )
    if step_logger.enabled:
        logging.info("Logging per-step target/actual telemetry to %s", cfg.log_csv)
        logging.info("Logging full predicted action chunks to %s", chunk_logger.path)

    start_t = time.time()
    chunk_idx = 0
    step_period = 1.0 / cfg.control_hz
    logging.info("Control loop rate: %.1f Hz (%.1f ms/step)", cfg.control_hz, 1e3 * step_period)
    try:
        while True:
            if cfg.timeout > 0 and (time.time() - start_t) >= cfg.timeout:
                logging.info("Timeout reached (%ss). Exiting eval loop.", cfg.timeout)
                break

            obs = robot.get_observation()
            obs["lang"] = cfg.lang_instruction

            policy_tic = time.time()
            actions = policy.get_action(obs)
            policy_toc = time.time()
            chunk_logger.log_chunk(
                request_wall_t=policy_tic,
                response_wall_t=policy_toc,
                chunk_idx=chunk_idx,
                actions=actions,
                execute_horizon=cfg.action_horizon,
            )
            for i, action_dict in enumerate(actions[: cfg.action_horizon]):
                tic = time.time()
                if cfg.display_data:
                    log_rerun_data(observation=obs, action=action_dict)
                # send_action returns the goal actually sent (post max_relative_target clip).
                sent = robot.send_action(action_dict)
                toc = time.time()
                if toc - tic < step_period:
                    time.sleep(step_period - (toc - tic))

                # +1 read/step (per arm): sample where the joints actually got to
                # after the command's dwell, so target vs actual is captured at
                # step rate.
                if step_logger.enabled:
                    actual = read_actual_positions(robot.left_arm.bus, prefix="left_")
                    actual.update(read_actual_positions(robot.right_arm.bus, prefix="right_"))
                    step_logger.log_step(
                        wall_t=time.time(),
                        chunk_idx=chunk_idx,
                        step_idx=i,
                        step_dt=time.time() - tic,
                        target_raw=action_dict,
                        target_sent=sent,
                        actual=actual,
                    )

            chunk_idx += 1
    except KeyboardInterrupt:
        logging.info("Interrupted by user.")
    finally:
        step_logger.write()
        chunk_logger.write()
        robot.disconnect()
        logging.info("Robot disconnected.")


if __name__ == "__main__":
    eval()
