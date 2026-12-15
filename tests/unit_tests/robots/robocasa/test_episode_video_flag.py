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

"""Unit tests for opt-out episode video recording (RPENT_EPISODE_VIDEO=0)."""

from __future__ import annotations

import logging
from types import SimpleNamespace

from robots.robocasa.toolkit import RoboCasaToolkit


class _DummyPrimitives:
    def __init__(self) -> None:
        self.recording = False
        self.start_calls = 0
        self.stop_calls = 0

    def reset(self) -> None:
        pass

    def start_recording(self) -> None:
        self.recording = True
        self.start_calls += 1

    def recorded_frame_count(self) -> int:
        return 0

    def stop_recording(self) -> list:
        self.recording = False
        self.stop_calls += 1
        return []

    def dump_success_criteria(self) -> str:
        return "ok"


class _DummyState:
    def __init__(self) -> None:
        self.saved: list[str] = []

    def reset(self) -> None:
        pass

    def save(self, name: str, *_args, **_kwargs) -> None:
        self.saved.append(name)


def _make_toolkit(*, dashboard_enabled: bool) -> RoboCasaToolkit:
    tk = object.__new__(RoboCasaToolkit)
    tk._mode = "evaluation"
    tk._dashboard_events = SimpleNamespace(enabled=dashboard_enabled)
    tk._state = _DummyState()
    tk._primitives = _DummyPrimitives()
    return tk


def test_episode_video_enabled_flag(monkeypatch):
    monkeypatch.delenv("RPENT_EPISODE_VIDEO", raising=False)
    assert _make_toolkit(dashboard_enabled=False)._episode_video_enabled() is True

    monkeypatch.setenv("RPENT_EPISODE_VIDEO", "0")
    assert _make_toolkit(dashboard_enabled=False)._episode_video_enabled() is False
    # Dashboard always overrides opt-out so action clips remain intact.
    assert _make_toolkit(dashboard_enabled=True)._episode_video_enabled() is True

    monkeypatch.setenv("RPENT_EPISODE_VIDEO", "1")
    assert _make_toolkit(dashboard_enabled=False)._episode_video_enabled() is True


def test_close_without_recording_does_not_write_episode_mp4(monkeypatch):
    monkeypatch.setenv("RPENT_EPISODE_VIDEO", "0")
    tk = _make_toolkit(dashboard_enabled=False)
    tk.close()
    assert tk._primitives.stop_calls == 1
    assert "episode.mp4" not in tk._state.saved


def test_init_primitives_skips_start_recording_when_disabled(monkeypatch, caplog):
    import robots.robocasa.primitives as prim_mod
    import robots.robocasa.tools as tools_mod

    dummy = _DummyPrimitives()
    monkeypatch.setattr(prim_mod, "RoboCasaPrimitives", lambda **_kw: dummy)
    monkeypatch.setattr(
        tools_mod, "dump_state", lambda *_a, **_kw: SimpleNamespace(step_idx=0)
    )

    tk = _make_toolkit(dashboard_enabled=False)
    tk.raise_if_cancelled = lambda: None
    tk._publish_step = lambda _rec: None

    monkeypatch.setenv("RPENT_EPISODE_VIDEO", "0")
    with caplog.at_level(logging.INFO):
        tk.init_primitives(runtime_kwargs={})
    assert dummy.start_calls == 0
    assert dummy.recording is False
    assert any("RPENT_EPISODE_VIDEO=0" in rec.message for rec in caplog.records)

    monkeypatch.delenv("RPENT_EPISODE_VIDEO", raising=False)
    tk.init_primitives(runtime_kwargs={})
    assert dummy.start_calls == 1
    assert dummy.recording is True
