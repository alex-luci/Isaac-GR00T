# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""
SO100 Real-Robot Gr00T Policy Evaluation Script

This script runs closed-loop policy evaluation on the SO100 / SO101 robots
using the GR00T Policy API.

Major responsibilities:
    • Initialize robot hardware from a RobotConfig (LeRobot)
    • Convert robot observations into GR00T VLA inputs
    • Query the GR00T policy server (PolicyClient)
    • Decode multi-step (temporal) model actions back into robot motor commands
    • Stream actions to the real robot in real time

This file is meant to be a simple, readable reference
for real-world policy debugging and demos.
"""

# =============================================================================
# Imports
# =============================================================================

from dataclasses import asdict, dataclass, field
import logging
from pprint import pformat
import time
from typing import Any, Dict, List

import draccus
from gr00t.policy.server_client import PolicyClient

# Importing various robot configs ensures CLI autocompletion works
from lerobot.cameras.opencv.configuration_opencv import OpenCVCameraConfig  # noqa: F401
from lerobot.robots import (  # noqa: F401
    Robot,
    RobotConfig,
    koch_follower,
    make_robot_from_config,
    so100_follower,
    so101_follower,
)
from lerobot.utils.utils import init_logging, log_say
import numpy as np
from step_logger import ActionChunkLogger, StepLogger, read_actual_positions


def recursive_add_extra_dim(obs: Dict) -> Dict:
    """
    Recursively add an extra dim to arrays or scalars.

    GR00T Policy Server expects:
        obs: (batch=1, time=1, ...)
    Calling this function twice achieves that.
    """
    for key, val in obs.items():
        if isinstance(val, np.ndarray):
            obs[key] = val[np.newaxis, ...]
        elif isinstance(val, dict):
            obs[key] = recursive_add_extra_dim(val)
        else:
            obs[key] = [val]  # scalar → [scalar]
    return obs


class So100Adapter:
    """
    Adapter between:
        • Raw robot observation dictionary
        • GR00T VLA input format
        • GR00T action chunk → robot joint commands

    Responsible for:
        • Packaging camera frames as obs["video"]
        • Building obs["state"] for arm + gripper
        • Adding language instruction
        • Adding batch/time dimensions
        • Decoding model action chunks into real robot actions
    """

    def __init__(
        self,
        policy_client: PolicyClient,
        camera_keys: List[str],
        wrist_roll_offset: float = 0.0,
        rtc_options: dict[str, Any] | None = None,
    ):
        self.policy = policy_client
        self.rtc_options = rtc_options

        # SO100 joint ordering used for BOTH training + robot execution
        self.robot_state_keys = [
            "shoulder_pan.pos",
            "shoulder_lift.pos",
            "elbow_flex.pos",
            "wrist_flex.pos",
            "wrist_roll.pos",
            "gripper.pos",
        ]

        # Video keys sent to the policy. These MUST match the names the model was
        # trained on (e.g. "top", "wrist") AND the keys in --robot.cameras.
        self.camera_keys = list(camera_keys)

        # wrist_roll is the only joint calibrated to the full 0-4095 range, so its
        # zero is set purely by homing. If the robot's wrist_roll homing differs
        # from data-collection time, the value the policy sees is shifted by a
        # constant Δ (in normalized [-100,100] units; ~50 == 90deg), which makes
        # the policy drive wrist_roll to an extreme. We cancel it symmetrically:
        # add Δ to the observed state, subtract Δ from the commanded action.
        self.wrist_roll_offset = wrist_roll_offset
        self.wrist_roll_idx = self.robot_state_keys.index("wrist_roll.pos")

    # -------------------------------------------------------------------------
    # Observation → Model Input
    # -------------------------------------------------------------------------
    def obs_to_policy_inputs(self, obs: Dict[str, Any]) -> Dict:
        """
        Convert raw robot observation dict into the structured GR00T VLA input.
        """
        model_obs = {}

        # (1) Cameras
        missing = [k for k in self.camera_keys if k not in obs]
        if missing:
            raise KeyError(
                f"Missing camera observations for keys: {missing}. "
                f"Available observation keys: {sorted(obs.keys())}. "
                "Make sure --robot.cameras uses these names and they match the "
                "video keys the model was trained on."
            )
        model_obs["video"] = {k: obs[k] for k in self.camera_keys}
        logging.info("Video keys sent to policy: %s", list(model_obs["video"].keys()))

        # (2) Arm + gripper state
        state = np.array([obs[k] for k in self.robot_state_keys], dtype=np.float32)
        # DEBUG: raw observed (normalized) state per joint, before offset.
        logging.info(
            "Observed state (raw): %s",
            {k: round(float(v), 2) for k, v in zip(self.robot_state_keys, state)},
        )
        # Shift wrist_roll into the training frame before the policy sees it.
        state[self.wrist_roll_idx] += self.wrist_roll_offset

        model_obs["state"] = {
            "single_arm": state[:5],  # (5,)
            "gripper": state[5:6],  # (1,)
        }

        # (3) Language
        model_obs["language"] = {"annotation.human.task_description": obs["lang"]}

        # (4) Add (B=1, T=1) dims
        model_obs = recursive_add_extra_dim(model_obs)
        model_obs = recursive_add_extra_dim(model_obs)
        return model_obs

    # -------------------------------------------------------------------------
    # Model Action Chunk → Robot Motor Commands
    # -------------------------------------------------------------------------
    def decode_action_chunk(self, chunk: Dict, t: int) -> Dict[str, float]:
        """
        chunk["single_arm"]: (B, T, 5)
        chunk["gripper"]:    (B, T, 1)

        Convert to:
            {
                "shoulder_pan.pos": val,
                ...
            }
        for timestep t.
        """
        single_arm = chunk["single_arm"][0][t]  # (5,)
        gripper = chunk["gripper"][0][t]  # (1,)

        full = np.concatenate([single_arm, gripper], axis=0).astype(np.float32)  # (6,)
        # Convert the policy's wrist_roll target back into the robot frame.
        full[self.wrist_roll_idx] -= self.wrist_roll_offset

        return {joint_name: float(full[i]) for i, joint_name in enumerate(self.robot_state_keys)}

    def get_action(self, obs: Dict) -> List[Dict[str, float]]:
        """
        Returns a list of robot motor commands (one per model timestep).
        """
        model_input = self.obs_to_policy_inputs(obs)
        action_chunk, info = self.policy.get_action(model_input, self.rtc_options)

        # Determine horizon
        any_key = next(iter(action_chunk.keys()))
        horizon = action_chunk[any_key].shape[1]  # (B, T, D) → T

        return [self.decode_action_chunk(action_chunk, t) for t in range(horizon)]


# =============================================================================
# Evaluation Config
# =============================================================================


@dataclass
class EvalConfig:
    """
    Command-line configuration for real-robot policy evaluation.
    """

    robot: RobotConfig
    policy_host: str = "localhost"
    policy_port: int = 5555
    action_horizon: int = 8
    lang_instruction: str = "Grab markers and place into pen holder."
    play_sounds: bool = False
    timeout: int = 60

    # Video keys sent to the policy. If empty, the robot's configured camera
    # names (--robot.cameras keys) are used. These must match the model's
    # trained video keys (e.g. "top wrist").
    camera_keys: List[str] = field(default_factory=list)

    # Constant offset (normalized [-100,100] units; ~50 == 90deg) added to the
    # observed wrist_roll before the policy and subtracted from its action, to
    # correct a wrist_roll homing mismatch vs data-collection. 0 disables it.
    wrist_roll_offset: float = 0.0

    # If set, buffer per-step target/actual telemetry in RAM and write a single
    # CSV here at the end of the run. Enables one extra Present_Position read per
    # executed step (the +1 read/step), which slightly slows the loop. Name the
    # file by the knob config (e.g. ah16_p12.csv) to compare runs offline.
    log_csv: str = ""

    rtc_overlap_steps: int = 0
    """Enable Real-Time Chunking with this many overlapped steps. 0 disables RTC."""

    rtc_frozen_steps: int = 0
    """Number of overlapped RTC steps to keep fixed from the previous chunk."""

    rtc_ramp_rate: float = 3.0
    """Exponential ramp rate used to blend unfrozen overlapped RTC steps."""

    rtc_action_horizon: int | None = None
    """Previous chunk horizon used for RTC slicing. Defaults to the model output horizon."""


# =============================================================================
# Main Eval Loop
# =============================================================================


@draccus.wrap()
def eval(cfg: EvalConfig):
    """
    Main entry point for real-robot policy evaluation.
    """
    init_logging()
    logging.info(pformat(asdict(cfg)))

    # -------------------------------------------------------------------------
    # 1. Initialize Robot Hardware
    # -------------------------------------------------------------------------
    robot = make_robot_from_config(cfg.robot)
    robot.connect()

    log_say("Initializing robot", cfg.play_sounds, blocking=True)

    # -------------------------------------------------------------------------
    # 2. Initialize Policy Wrapper + Client
    # -------------------------------------------------------------------------
    policy_client = PolicyClient(host=cfg.policy_host, port=cfg.policy_port)
    # Prefer the robot's configured camera names (deterministic) over inferring
    # them, so a cold first frame can't silently drop a camera from the set.
    camera_keys = cfg.camera_keys or list(cfg.robot.cameras.keys())
    logging.info("Using camera keys: %s", camera_keys)
    logging.info("wrist_roll_offset: %s", cfg.wrist_roll_offset)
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
    policy = So100Adapter(
        policy_client,
        camera_keys=camera_keys,
        wrist_roll_offset=cfg.wrist_roll_offset,
        rtc_options=rtc_options,
    )

    log_say(
        f'Policy ready with instruction: "{cfg.lang_instruction}"',
        cfg.play_sounds,
        blocking=True,
    )

    step_logger = StepLogger(cfg.log_csv, joint_keys=policy.robot_state_keys)
    chunk_logger = ActionChunkLogger(cfg.log_csv, joint_keys=policy.robot_state_keys)
    if step_logger.enabled:
        logging.info("Logging per-step target/actual telemetry to %s", cfg.log_csv)
        logging.info("Logging full predicted action chunks to %s", chunk_logger.path)

    # -------------------------------------------------------------------------
    # 3. Main real-time control loop
    # -------------------------------------------------------------------------
    chunk_idx = 0
    try:
        while True:
            obs = robot.get_observation()
            obs["lang"] = cfg.lang_instruction  # insert language

            # obs = {
            #     "front": np.zeros((480, 640, 3), dtype=np.uint8),
            #     "wrist": np.zeros((480, 640, 3), dtype=np.uint8),
            #     "shoulder_pan.pos": 0.0,
            #     "shoulder_lift.pos": 0.0,
            #     "elbow_flex.pos": 0.0,
            #     "wrist_flex.pos": 0.0,
            #     "wrist_roll.pos": 0.0,
            #     "gripper.pos": 0.0,
            #     "lang": cfg.lang_instruction,
            # }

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
                # action_dict = {
                #     "shoulder_pan.pos":    5.038022994995117,
                #     "shoulder_lift.pos":  17.09104347229004,
                #     "elbow_flex.pos":    -18.519847869873047,
                #     "wrist_flex.pos":     86.86847686767578,
                #     "wrist_roll.pos":      1.0669738054275513,
                #     "gripper.pos":        36.83877944946289,
                # }
                # send_action returns the goal actually sent (post max_relative_target clip).
                sent = robot.send_action(action_dict)
                toc = time.time()
                if toc - tic < 1.0 / 30:
                    time.sleep(1.0 / 30 - (toc - tic))

                # +1 read/step: sample where the joints actually got to after the
                # command's dwell, so target vs actual is captured at step rate.
                if step_logger.enabled:
                    actual = read_actual_positions(robot.bus)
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
