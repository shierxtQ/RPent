# Copyright 2026 The RPent Authors.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     https://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""RoboCasa toolkit: common tools + RoboCasa primitives.

Inherits the common file/IO tools from :class:`Toolkit` and registers the
RoboCasa primitives (``move_to``, ``rldx_skill``, ``release``, ...) on top.
"""

from __future__ import annotations

import os
from functools import partial
from pathlib import Path
from typing import TYPE_CHECKING, Any

from robots.robocasa import tools as robocasa_tools
from rpent.dashboard.events import DashboardEventSink
from rpent.session import EnvState
from rpent.tools.toolkit import Toolkit, readonly
from rpent.utils.logging import get_logger, get_output_dir

if TYPE_CHECKING:
    from rpent.memory.manager import MemoryManager

logger = get_logger("robocasa_toolkit")


class RoboCasaToolkit(Toolkit):
    """Toolkit for the RoboCasa robot."""

    # One rldx_skill / rldx_arm call runs RLDX until env success or
    # RLDX_MAX_CHUNKS chunks (Target50: 40 chunks, settle patience 999, about
    # 100s on a Jetson Orin), so the generic 50s cap would stop every skill
    # halfway. The cell's planner timeout bounds the run instead;
    # RPENT_TOOL_TIMEOUT_S still overrides this default.
    default_tool_time_limit_s = 0.0

    def __init__(
        self,
        *,
        runtime_kwargs: dict[str, Any],
        dashboard_events: DashboardEventSink,
        memory: MemoryManager,
        mode: str = "evaluation",
        attempts_per_session: int = 0,
        state_output_dir: Path | str | None = None,
    ) -> None:
        """Create a RoboCasa toolkit, wiring the primitives and tools."""
        if mode not in {"evaluation", "exploration"}:
            raise ValueError(f"unsupported RoboCasa toolkit mode: {mode!r}")
        state = EnvState(Path(state_output_dir or get_output_dir()))
        super().__init__(
            dashboard_events=dashboard_events,
            state=state,
            memory=memory,
        )
        self._mode = mode
        self._attempt = 1
        self._attempts_per_session = max(0, int(attempts_per_session))
        self.init_primitives(
            runtime_kwargs={
                **runtime_kwargs,
                "allow_reset": mode == "exploration",
            }
        )
        self._register_robocasa_tools()

    # ---- registration: one explicit add_tool per RoboCasa tool ----
    def _register_robocasa_tools(self) -> None:
        # Stateless perception tools: bind a state= kwarg via partial.
        state_handlers = {
            "view_env_state": partial(robocasa_tools.view_env_state, state=self._state),
            "back_project_batch": partial(
                robocasa_tools.back_project_batch, state=self._state
            ),
            "query_world_map": partial(
                robocasa_tools.query_world_map, state=self._state
            ),
        }
        for spec in robocasa_tools.TOOLS_SPEC:
            name = spec["name"]
            if name in state_handlers:
                handler = state_handlers[name]
            elif name == "finish":
                handler = robocasa_tools.finish
            else:
                handler = getattr(self._primitives, name, None)
                if handler is None:
                    continue  # spec without a backing primitive method
            self.add_tool(name, spec, handler)
        if self._mode == "exploration":
            reset_spec = next(
                spec for spec in robocasa_tools.TOOLS_SPEC if spec["name"] == "reset"
            )
            self.add_tool("reset", reset_spec, self._reset_episode)
            finish_spec, finish_handler = self._tools["finish"]
            self.add_tool(
                "finish", finish_spec, partial(self._guarded_finish, finish_handler)
            )

    @readonly
    def _guarded_finish(self, inner: Any, **kwargs: Any) -> dict[str, Any]:
        budget = self._attempts_per_session
        if budget and not self.solved() and self._attempt < budget:
            return {
                "error": "finish refused",
                "reason": (
                    f"This session has {budget - self._attempt} of its {budget} "
                    "attempts left. Archive the attempt, reset, and change the plan."
                ),
            }
        return inner(**kwargs)

    def _reset_episode(self) -> dict[str, Any]:
        if self.solved():
            return {
                "error": "reset refused",
                "reason": "The task is already solved; save artifacts and finish.",
            }
        budget = self._attempts_per_session
        if budget and self._attempt >= budget:
            return {
                "error": "reset refused",
                "reason": (
                    f"This session's attempt budget is spent ({budget} attempts). "
                    "Update the handoff notes and finish this session."
                ),
            }
        result = self._primitives.reset()
        if result.get("error"):
            return result
        self._attempt += 1
        return {
            **result,
            "attempt": self._attempt,
            "notice": "Fresh episode started. Re-run perception before acting.",
        }

    def get_env_state(
        self,
        *,
        command: dict[str, Any],
        result: dict[str, Any],
        elapsed_s: float,
    ) -> dict[str, Any]:
        frame_start = self._action_frame_cursor
        self._action_frame_cursor = self._primitives.recorded_frame_count()
        record = robocasa_tools.dump_state(
            self._primitives,
            self._state,
            log={"command": command, "result": result, "elapsed_s": elapsed_s},
        )
        if self._dashboard_events.enabled:
            try:
                frames = self._primitives.frame_slice(frame_start)
                if frames:
                    candidate = f"action_{command['action']}.mp4"
                    self._state.save(
                        candidate,
                        frames,
                        step=record.step_idx,
                        fps=20,
                    )
            except Exception as e:
                logger.warning(
                    "failed to save action clip for step %s: %s",
                    record.step_idx,
                    e,
                )
        out = robocasa_tools.view_env_state(record.step_idx, state=self._state)
        out["agent_elapsed_s"] = elapsed_s
        if result.get("interrupted"):
            out.update(result)
        return out

    def init_primitives(
        self,
        *,
        runtime_kwargs: dict[str, Any],
    ) -> None:
        """Wipe stale run artifacts, build the primitives, dump step 0."""
        self._state.reset()

        from robots.robocasa.primitives import RoboCasaPrimitives

        primitives = RoboCasaPrimitives(
            check_cancelled=self.raise_if_cancelled,
            **runtime_kwargs,
        )
        # RoboCasaPrimitives initializes the environment in its constructor.
        # Keep the legacy evaluation call (where reset is disabled), but avoid
        # sampling and immediately discarding a second episode in exploration.
        if self._mode == "evaluation":
            primitives.reset()
        if self._episode_video_enabled():
            primitives.start_recording()
        else:
            logger.info("episode video recording disabled (RPENT_EPISODE_VIDEO=0)")
        self._action_frame_cursor = primitives.recorded_frame_count()
        record = robocasa_tools.dump_state(primitives, self._state, log=None)
        try:
            self._state.save(
                "success_criteria.md",
                primitives.dump_success_criteria(),
                step=None,
            )
        except Exception as e:
            logger.warning("failed to save success_criteria.md: %s", e)
        self._primitives = primitives
        self._publish_step(record)

    def _episode_video_enabled(self) -> bool:
        """Whether per-step ``agentview`` recording for ``episode.mp4`` is active.

        Always enabled when the dashboard sink is active (action clips require it).
        Otherwise opt-out via ``RPENT_EPISODE_VIDEO=0`` (default enabled).
        """
        if self._dashboard_events.enabled:
            return True
        raw = os.environ.get("RPENT_EPISODE_VIDEO", "1").strip().lower()
        return raw not in ("0", "false", "no", "off")

    def close(self) -> None:
        """Flush the agent-side video buffer through ``EnvState``."""
        try:
            frames = self._primitives.stop_recording()
            if frames:
                self._state.save("episode.mp4", frames, step=None, fps=20)
        except Exception as e:
            logger.warning("failed to save episode video: %s", e)

    def excluded_wait_s(self) -> float:
        """Base: 0.0 (no shared-resource wait is excluded). Measurement switch SYS_VLA_QUEUE_EXCLUDE=1
        (rpent/utils/sys_meas.py): this process's server-reported RLDX queue wait, excluded from the planner
        budget and the tool limit as the LIBERO toolkit excludes its perception queue (robots/libero/toolkit.py:203).
        """
        if os.environ.get("SYS_VLA_QUEUE_EXCLUDE"):
            from rpent.utils import sys_meas

            if sys_meas.queue_exclude_enabled():
                return sys_meas.vla_queue_wait_s()
        return super().excluded_wait_s()

    def resource_timing(self) -> dict[str, Any]:
        """Base: {}. With SYS_VLA_QUEUE_EXCLUDE=1 or SYS_VLA_CLIENT_LOG=1: this process's VLA request totals."""
        if os.environ.get("SYS_VLA_QUEUE_EXCLUDE") or os.environ.get(
            "SYS_VLA_CLIENT_LOG"
        ):
            from rpent.utils import sys_meas

            if sys_meas.client_timing_enabled():
                return {"vla": sys_meas.vla_client_totals()}
        return super().resource_timing()

    def solved(self) -> bool:
        """Return the success value from the final recorded environment state."""
        record = self._state.latest_record()
        return bool(record is not None and record.extras.get("success", False))

    def write_recipe(self, recipe_tag: str) -> str:
        """Write the RoboCasa recipe JSONL from the dumped state trace."""
        return robocasa_tools.write_recipe_from_states(
            self._state,
            recipe_tag,
            output_dir=get_output_dir() if self._mode == "exploration" else None,
        )
