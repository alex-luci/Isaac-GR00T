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
In-RAM loggers for real-robot policy evaluation.

Buffers one row per executed action step in memory and writes a single CSV at
the end of the run (or on interrupt). This keeps all file I/O out of the hot
control loop so it does not perturb loop timing.

For each step it records, per joint:
    - target_raw:  the model's commanded position (before any clipping)
    - target_sent: the position actually sent to the motor (after
                   `max_relative_target` clipping, i.e. send_action's return)
    - actual:      the measured Present_Position sampled after the step's dwell
                   (this is the +1 serial read per step)
    - error:       target_sent - actual

Plus meta columns: wall_t, chunk_idx, step_idx, step_dt.

All values are in the robot bus's native units, so target_sent and actual are
directly comparable.

When step logging is enabled, an additional action-chunk CSV can be written next
to it. The chunk CSV records every predicted action in each model chunk,
including unexecuted tail actions, so chunk overlap behavior can be analyzed
offline.
"""

import csv
import logging
import os
from typing import Any, Dict, List


class StepLogger:
    def __init__(self, path: str, joint_keys: List[str]):
        """
        Args:
            path: Output CSV path. If empty/None, logging is disabled (no-op).
            joint_keys: Ordered joint names (e.g. "shoulder_pan.pos" or
                "left_shoulder_pan.pos") used to build the column schema.
        """
        self.path = path
        self.joint_keys = list(joint_keys)
        self.rows: List[Dict[str, Any]] = []

        self.meta_fields = [
            "wall_t",
            "chunk_idx",
            "step_idx",
            "step_dt",
            "global_step",
            "queue_depth",
            "action_source",
            "held_action",
            "blend_alpha",
        ]
        self.fieldnames: List[str] = list(self.meta_fields)
        for j in self.joint_keys:
            self.fieldnames += [
                f"{j}.target_raw",
                f"{j}.target_sent",
                f"{j}.actual",
                f"{j}.error",
            ]

    @property
    def enabled(self) -> bool:
        return bool(self.path)

    def log_step(
        self,
        wall_t: float,
        chunk_idx: int,
        step_idx: int,
        step_dt: float,
        target_raw: Dict[str, float],
        target_sent: Dict[str, float],
        actual: Dict[str, float],
        global_step: int | None = None,
        queue_depth: int | None = None,
        action_source: str = "",
        held_action: bool = False,
        blend_alpha: float | None = None,
    ) -> None:
        if not self.enabled:
            return

        row: Dict[str, Any] = {
            "wall_t": wall_t,
            "chunk_idx": chunk_idx,
            "step_idx": step_idx,
            "step_dt": step_dt,
            "global_step": global_step,
            "queue_depth": queue_depth,
            "action_source": action_source,
            "held_action": held_action,
            "blend_alpha": blend_alpha,
        }
        for j in self.joint_keys:
            tr = target_raw.get(j)
            ts = target_sent.get(j)
            ac = actual.get(j)
            row[f"{j}.target_raw"] = tr
            row[f"{j}.target_sent"] = ts
            row[f"{j}.actual"] = ac
            row[f"{j}.error"] = (ts - ac) if (ts is not None and ac is not None) else None
        self.rows.append(row)

    def write(self) -> None:
        if not self.enabled:
            return
        if not self.rows:
            logging.info("StepLogger: no rows buffered, nothing written.")
            return

        out_dir = os.path.dirname(os.path.abspath(self.path))
        os.makedirs(out_dir, exist_ok=True)
        with open(self.path, "w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=self.fieldnames)
            writer.writeheader()
            writer.writerows(self.rows)
        logging.info("StepLogger: wrote %d rows to %s", len(self.rows), self.path)


class ActionChunkLogger:
    """Log every decoded action predicted by the policy, including unexecuted tail steps."""

    def __init__(self, step_log_path: str, joint_keys: List[str]):
        self.path = self._chunk_log_path(step_log_path)
        self.joint_keys = list(joint_keys)
        self.rows: List[Dict[str, Any]] = []

        self.meta_fields = [
            "request_wall_t",
            "response_wall_t",
            "policy_dt",
            "chunk_idx",
            "step_idx",
            "will_execute",
            "request_global_step",
            "response_global_step",
            "skipped_prefix_steps",
            "inserted_suffix_steps",
            "min_splice_steps",
            "chunk_status",
        ]
        self.fieldnames: List[str] = list(self.meta_fields)
        for joint in self.joint_keys:
            self.fieldnames.append(f"{joint}.target_raw")

    @staticmethod
    def _chunk_log_path(step_log_path: str) -> str:
        if not step_log_path:
            return ""
        root, ext = os.path.splitext(step_log_path)
        if not ext:
            ext = ".csv"
        return f"{root}_action_chunks{ext}"

    @property
    def enabled(self) -> bool:
        return bool(self.path)

    def log_chunk(
        self,
        request_wall_t: float,
        response_wall_t: float,
        chunk_idx: int,
        actions: List[Dict[str, float]],
        execute_horizon: int | None = None,
        request_global_step: int | None = None,
        response_global_step: int | None = None,
        skipped_prefix_steps: int = 0,
        inserted_suffix_steps: int | None = None,
        min_splice_steps: int | None = None,
        chunk_status: str = "integrated",
    ) -> None:
        if not self.enabled:
            return

        if inserted_suffix_steps is None:
            inserted_suffix_steps = max(0, len(actions) - skipped_prefix_steps)

        for step_idx, action in enumerate(actions):
            if execute_horizon is None:
                will_execute = (
                    skipped_prefix_steps <= step_idx < skipped_prefix_steps + inserted_suffix_steps
                )
            else:
                will_execute = step_idx < execute_horizon

            row: Dict[str, Any] = {
                "request_wall_t": request_wall_t,
                "response_wall_t": response_wall_t,
                "policy_dt": response_wall_t - request_wall_t,
                "chunk_idx": chunk_idx,
                "step_idx": step_idx,
                "will_execute": will_execute,
                "request_global_step": request_global_step,
                "response_global_step": response_global_step,
                "skipped_prefix_steps": skipped_prefix_steps,
                "inserted_suffix_steps": inserted_suffix_steps,
                "min_splice_steps": min_splice_steps,
                "chunk_status": chunk_status,
            }
            for joint in self.joint_keys:
                row[f"{joint}.target_raw"] = action.get(joint)
            self.rows.append(row)

    def write(self) -> None:
        if not self.enabled:
            return
        if not self.rows:
            logging.info("ActionChunkLogger: no rows buffered, nothing written.")
            return

        out_dir = os.path.dirname(os.path.abspath(self.path))
        os.makedirs(out_dir, exist_ok=True)
        with open(self.path, "w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=self.fieldnames)
            writer.writeheader()
            writer.writerows(self.rows)
        logging.info("ActionChunkLogger: wrote %d rows to %s", len(self.rows), self.path)


def read_actual_positions(bus, prefix: str = "") -> Dict[str, float]:
    """Read Present_Position for every motor on a bus.

    Returns a dict keyed by "{prefix}{motor}.pos" so it matches the action /
    send_action key convention. `prefix` is "" for a single arm and
    "left_"/"right_" for the bimanual arms.
    """
    present = bus.sync_read("Present_Position")
    return {f"{prefix}{motor}.pos": float(val) for motor, val in present.items()}
