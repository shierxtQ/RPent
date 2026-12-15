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

"""Offline contracts for RoboCasa RLDX lazy rendering and env_server VRAM fix."""

from __future__ import annotations

import builtins
import os
import stat
import subprocess
import sys
from pathlib import Path
from types import ModuleType, SimpleNamespace
from typing import Any

import numpy as np
import pytest

from robots.robocasa import env_server, rldx_skill


class _StepIdEnv:
    """Fake RoboCasa env whose camera frames encode the exact step index."""

    def __init__(self) -> None:
        self.step_count = 0
        self.render_calls: list[tuple[int, str]] = []
        self.eef_pos = np.array([0.1, 0.2, 0.3], dtype=np.float64)
        self.gripper_qpos = np.array([0.04, -0.04], dtype=np.float64)

    @property
    def current_raw_obs(self) -> dict[str, np.ndarray]:
        s = float(self.step_count)
        return {
            "robot0_gripper_qpos": np.array([0.04, -0.04], dtype=np.float32),
            "robot0_base_pos": np.array([s * 0.01, 0.0, 0.0], dtype=np.float32),
            "robot0_base_quat": np.array([0.0, 0.0, 0.0, 1.0], dtype=np.float32),
            "robot0_base_to_eef_pos": np.array(
                [0.1, 0.2, 0.3 + s * 0.001], dtype=np.float32
            ),
            "robot0_base_to_eef_quat": np.array([0.0, 0.0, 0.0, 1.0], dtype=np.float32),
        }

    def render_camera(
        self, camera_name: str, height: int = 256, width: int = 256
    ) -> np.ndarray:
        self.render_calls.append((self.step_count, camera_name))
        cam_id = {
            "robot0_agentview_left": 1,
            "robot0_agentview_right": 2,
            "robot0_eye_in_hand": 3,
        }[camera_name]
        frame = np.zeros((4, 4, 3), dtype=np.uint8)
        frame[..., 0] = self.step_count % 256
        frame[..., 1] = cam_id
        frame[..., 2] = (self.step_count * 7 + cam_id) % 256
        return frame

    def reassemble_env_action(self, action_dict: dict[str, Any]) -> np.ndarray:
        return np.zeros(12, dtype=np.float64)

    def step(self, action: np.ndarray) -> None:
        self.step_count += 1
        self.eef_pos = self.eef_pos + np.array([0.0, 0.0, 0.001], dtype=np.float64)

    def grasp_contact(self) -> tuple[bool, str | None]:
        return (False, None)

    def check_success(self) -> bool:
        return False


class _RecordingVLA:
    """Fake VLA client that records every obs/options pair and returns deterministic chunks."""

    def __init__(self, horizon: int = 16, vdi: list[int] | None = None) -> None:
        self.horizon = horizon
        self.vdi = [-6, -4, -2, 0] if vdi is None else list(vdi)
        self.calls: list[tuple[dict[str, Any], dict[str, Any]]] = []
        self.reset_calls = 0

    def get_modality_config(self) -> dict[str, Any]:
        hist_maxlen = int(max(self.vdi) - min(self.vdi)) + 2
        return {"video_delta_indices": list(self.vdi), "hist_maxlen": hist_maxlen}

    def predict(
        self, obs: dict[str, Any], options: dict[str, Any]
    ) -> dict[str, np.ndarray]:
        copied = {
            k: (v.copy() if isinstance(v, np.ndarray) else list(v))
            for k, v in obs.items()
        }
        self.calls.append((copied, dict(options)))
        h = self.horizon
        return {
            "action.end_effector_position": np.zeros((1, h, 3), dtype=np.float32),
            "action.end_effector_rotation": np.zeros((1, h, 3), dtype=np.float32),
            "action.gripper_close": np.zeros((1, h, 1), dtype=np.float32),
            "action.base_motion": np.zeros((1, h, 4), dtype=np.float32),
            "action.control_mode": np.zeros((1, h, 1), dtype=np.float32),
        }

    def reset_session(self) -> dict[str, bool]:
        self.reset_calls += 1
        return {"ok": True}


def _make_skill(
    env: _StepIdEnv, vla: _RecordingVLA, check_cancelled=None
) -> rldx_skill.RLDXSkill:
    skill = rldx_skill.RLDXSkill(env, vla_client=vla, check_cancelled=check_cancelled)
    skill._unmap = lambda d: d
    return skill


def _assert_obs_equal(a: dict[str, Any], b: dict[str, Any]) -> None:
    assert set(a.keys()) == set(b.keys())
    for k in a:
        if isinstance(a[k], np.ndarray):
            assert np.array_equal(a[k], b[k]), f"Mismatch on key {k}"
        else:
            assert a[k] == b[k], f"Mismatch on key {k}"


def test_lazy_render_matches_eager_observations_bit_for_bit(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Lazy vs eager observations match across multi-chunk runs, same-prompt continuation, and reseed."""
    monkeypatch.delenv("RLDX_VIDEO_DIR", raising=False)
    monkeypatch.setenv("RLDX_ACTION_STEPS_PER_CHUNK", "8")

    # Eager run
    monkeypatch.setenv("RPENT_RLDX_LAZY_RENDER", "0")
    env_e, vla_e = _StepIdEnv(), _RecordingVLA()
    sk_e = _make_skill(env_e, vla_e)
    r_e1 = sk_e.run(
        "Open the drawer.", max_chunks=3, n_action_steps=8, settle_patience=999
    )
    r_e2 = sk_e.run(
        "Open the drawer.", max_chunks=2, n_action_steps=8, settle_patience=999
    )
    r_e3 = sk_e.run(
        "Open the drawer.",
        max_chunks=2,
        n_action_steps=8,
        settle_patience=999,
        force_reset=True,
    )

    # Lazy run
    monkeypatch.setenv("RPENT_RLDX_LAZY_RENDER", "1")
    env_l, vla_l = _StepIdEnv(), _RecordingVLA()
    sk_l = _make_skill(env_l, vla_l)
    r_l1 = sk_l.run(
        "Open the drawer.", max_chunks=3, n_action_steps=8, settle_patience=999
    )
    r_l2 = sk_l.run(
        "Open the drawer.", max_chunks=2, n_action_steps=8, settle_patience=999
    )
    r_l3 = sk_l.run(
        "Open the drawer.",
        max_chunks=2,
        n_action_steps=8,
        settle_patience=999,
        force_reset=True,
    )

    # Tool result dicts (including key set!) must be identical — no extra planner-visible fields.
    assert r_l1 == r_e1
    assert r_l2 == r_e2
    assert r_l3 == r_e3

    # Every single obs & options sent to vla.predict must be bit-identical.
    assert len(vla_l.calls) == len(vla_e.calls) == 7
    for (obs_l, opt_l), (obs_e, opt_e) in zip(vla_l.calls, vla_e.calls):
        assert opt_l == opt_e
        _assert_obs_equal(obs_l, obs_e)

    # Render calls drop from 24/chunk to 12/chunk (+ 3 per _seed_hist).
    # 2 seeds (6 renders) + 7 chunks * 24 = 174 eager vs 6 + 7 * 12 = 90 lazy.
    assert len(env_e.render_calls) == 174
    assert len(env_l.render_calls) == 90


def test_lazy_render_pre_step_guard_blocks_mixed_odd_chunk_before_stepping(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A 5-step chunk after an 8-step lazy chunk fails loudly BEFORE calling env.step."""
    monkeypatch.delenv("RLDX_VIDEO_DIR", raising=False)
    monkeypatch.setenv("RLDX_ACTION_STEPS_PER_CHUNK", "8")
    monkeypatch.setenv("RPENT_RLDX_LAZY_RENDER", "1")

    env, vla = _StepIdEnv(), _RecordingVLA(horizon=16)
    skill = _make_skill(env, vla)
    skill.run("Open the drawer.", max_chunks=1, n_action_steps=8, settle_patience=999)
    assert env.step_count == 8

    # Next call shrinks chunk length to 5 (odd) without reseeding -> would expose a skipped frame.
    with pytest.raises(RuntimeError, match="would expose a skipped frame"):
        skill.run(
            "Open the drawer.", max_chunks=1, n_action_steps=5, settle_patience=999
        )

    # Must fail BEFORE executing any step in the incompatible chunk.
    assert env.step_count == 8


def test_lazy_render_exception_mid_chunk_forces_clean_reseed(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Cancellation or step error mid-chunk forces a clean reseed on the next same-prompt call."""
    monkeypatch.delenv("RLDX_VIDEO_DIR", raising=False)
    monkeypatch.setenv("RLDX_ACTION_STEPS_PER_CHUNK", "8")
    monkeypatch.setenv("RPENT_RLDX_LAZY_RENDER", "1")

    env, vla = _StepIdEnv(), _RecordingVLA()
    cancel_calls = {"n": 0}

    def check_cancelled() -> None:
        cancel_calls["n"] += 1
        # Call 1 is pre-predict; calls 2,3,4 are steps 0,1,2 -> abort at step 2 (after skipped step 0).
        if cancel_calls["n"] == 4:
            raise InterruptedError("cancelled mid-chunk")

    skill = _make_skill(env, vla, check_cancelled=check_cancelled)
    with pytest.raises(InterruptedError, match="cancelled mid-chunk"):
        skill.run(
            "Open the drawer.", max_chunks=1, n_action_steps=8, settle_patience=999
        )

    assert skill._needs_reseed is True
    assert env.step_count == 2  # partial chunk left in _hist

    # Next same-prompt call (force_reset=False) reseeds cleanly and keeps reset_memory=[False].
    skill._check_cancelled = None
    res = skill.run(
        "Open the drawer.", max_chunks=2, n_action_steps=8, settle_patience=999
    )
    assert res["ok"] is True
    assert res["chunks"] == 2
    assert skill._needs_reseed is False
    assert vla.calls[-2][1] == {"reset_memory": [False]}


def test_lazy_render_disabled_when_video_dir_or_unpinned_or_default(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """Lazy render stays OFF by default, when RLDX_VIDEO_DIR is set, or when steps aren't pinned."""
    # Case 1: default (RPENT_RLDX_LAZY_RENDER unset)
    monkeypatch.delenv("RPENT_RLDX_LAZY_RENDER", raising=False)
    monkeypatch.delenv("RLDX_VIDEO_DIR", raising=False)
    monkeypatch.setenv("RLDX_ACTION_STEPS_PER_CHUNK", "8")
    env1, vla1 = _StepIdEnv(), _RecordingVLA()
    sk1 = _make_skill(env1, vla1)
    sk1.run("Open the drawer.", max_chunks=1, n_action_steps=8, settle_patience=999)
    assert sk1._lazy_render is False
    assert len(env1.render_calls) == 27  # 3 seed + 24 chunk

    # Case 2: RLDX_ACTION_STEPS_PER_CHUNK unset
    monkeypatch.setenv("RPENT_RLDX_LAZY_RENDER", "1")
    monkeypatch.delenv("RLDX_ACTION_STEPS_PER_CHUNK", raising=False)
    env2, vla2 = _StepIdEnv(), _RecordingVLA()
    sk2 = _make_skill(env2, vla2)
    sk2.run("Open the drawer.", max_chunks=1, n_action_steps=8, settle_patience=999)
    assert sk2._lazy_render is False
    assert len(env2.render_calls) == 27

    # Case 3: RLDX_VIDEO_DIR set
    monkeypatch.setenv("RLDX_ACTION_STEPS_PER_CHUNK", "8")
    monkeypatch.setenv("RLDX_VIDEO_DIR", str(tmp_path / "vid"))
    monkeypatch.setattr(rldx_skill.imageio, "mimwrite", lambda *a, **kw: None)
    env3, vla3 = _StepIdEnv(), _RecordingVLA()
    sk3 = _make_skill(env3, vla3)
    sk3.run("Open the drawer.", max_chunks=1, n_action_steps=8, settle_patience=999)
    assert sk3._lazy_render is False
    assert len(env3.render_calls) == 27


def test_lazy_render_still_calls_record_frame_every_step(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """External recording callback still fires on every sim step under lazy render."""
    monkeypatch.delenv("RLDX_VIDEO_DIR", raising=False)
    monkeypatch.setenv("RLDX_ACTION_STEPS_PER_CHUNK", "8")
    monkeypatch.setenv("RPENT_RLDX_LAZY_RENDER", "1")

    env, vla = _StepIdEnv(), _RecordingVLA()
    skill = _make_skill(env, vla)
    recorded_steps: list[int] = []
    skill.run(
        "Open the drawer.",
        max_chunks=1,
        n_action_steps=8,
        settle_patience=999,
        recording=True,
        record_frame=lambda: recorded_steps.append(env.step_count),
    )
    assert recorded_steps == [1, 2, 3, 4, 5, 6, 7, 8]
    assert len(env.render_calls) == 15  # 3 seed + 12 lazy chunk


def test_env_server_main_skips_torch_when_cuda_visible_devices_empty(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Empty CUDA_VISIBLE_DEVICES='' keeps the empty env var and never imports torch."""
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "")
    monkeypatch.setattr(
        sys,
        "argv",
        ["env_server.py", "--cuda-device", "1", "--task-name", "OpenDrawer"],
    )

    egl_calls: list[int] = []
    fake_egl = ModuleType("rpent.utils.egl")
    fake_egl.configure_egl_device = lambda dev: egl_calls.append(dev)  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "rpent.utils.egl", fake_egl)

    real_import = builtins.__import__

    def guarded_import(name: str, *args: Any, **kwargs: Any) -> Any:
        if name == "torch" or name.startswith("torch."):
            raise AssertionError(
                "env_server must not import torch when CUDA_VISIBLE_DEVICES=''"
            )
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", guarded_import)

    served: list[dict[str, Any]] = []

    class _FakeFacade:
        def __init__(self, task_name: str, split: str, seed: int) -> None:
            served.append({"task": task_name, "split": split, "seed": seed})

        def serve(self, **kwargs: Any) -> None:
            served.append({"served": kwargs})

    monkeypatch.setattr(env_server, "RoboCasaEnvFacade", _FakeFacade)

    env_server.main()

    assert os.environ.get("CUDA_VISIBLE_DEVICES") == ""
    assert egl_calls == [1]
    assert len(served) == 2


def test_env_server_main_pins_torch_when_cuda_visible_devices_nonempty(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Non-empty CUDA_VISIBLE_DEVICES keeps legacy pop + torch.cuda.set_device behavior."""
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "1")
    monkeypatch.setattr(
        sys,
        "argv",
        ["env_server.py", "--cuda-device", "1", "--task-name", "OpenDrawer"],
    )

    egl_calls: list[int] = []
    fake_egl = ModuleType("rpent.utils.egl")
    fake_egl.configure_egl_device = lambda dev: egl_calls.append(dev)  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "rpent.utils.egl", fake_egl)

    cuda_calls: list[int] = []
    fake_torch = ModuleType("torch")
    fake_torch.cuda = SimpleNamespace(set_device=lambda dev: cuda_calls.append(dev))  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "torch", fake_torch)

    class _FakeFacade:
        def __init__(self, task_name: str, split: str, seed: int) -> None:
            pass

        def serve(self, **kwargs: Any) -> None:
            pass

    monkeypatch.setattr(env_server, "RoboCasaEnvFacade", _FakeFacade)

    env_server.main()

    assert "CUDA_VISIBLE_DEVICES" not in os.environ
    assert egl_calls == [1]
    assert cuda_calls == [1]


def test_hybrid_cell_launcher_lazy_render_contract(tmp_path: Path) -> None:
    """hybrid_cell.sh validates ECC_RC_RLDX_LAZY_RENDER and exports RPENT_RLDX_LAZY_RENDER only when 1."""
    repo = Path(__file__).resolve().parents[4]
    script = repo / "scripts" / "ecc_robocasa" / "hybrid_cell.sh"

    # Syntax check
    syn = subprocess.run(["bash", "-n", str(script)], capture_output=True, text=True)
    assert syn.returncode == 0, syn.stderr

    # Build minimal stub filesystem for launcher contract test
    venv_bin = tmp_path / "venv" / "bin"
    venv_bin.mkdir(parents=True)
    py_stub = venv_bin / "python"
    py_stub.write_text(f"#!/bin/sh\nexec '{sys.executable}' \"$@\"\n")
    py_stub.chmod(0o755)
    rpent_stub = venv_bin / "rpent"
    rpent_stub.write_text(
        "#!/bin/sh\n"
        "printf 'LAZY=%s\\nCVD=%s\\nSTEPS=%s\\n' "
        '"${RPENT_RLDX_LAZY_RENDER:-<unset>}" '
        '"${CUDA_VISIBLE_DEVICES-<unset>}" '
        '"${RLDX_ACTION_STEPS_PER_CHUNK:-<unset>}"\n'
    )
    rpent_stub.chmod(0o755)

    llvmpipe = tmp_path / "llvmpipe.sh"
    llvmpipe.write_text("#!/bin/sh\necho 8\n")
    llvmpipe.chmod(0o755)

    cred = tmp_path / "cred.env"
    cred.write_text("WORKER_KEY=w\nSENIOR_KEY=s\nSENIOR_URL=http://127.0.0.1:1\n")

    mem = tmp_path / "mem"
    (mem / "global").mkdir(parents=True)
    (mem / "task-specific").mkdir(parents=True)
    (mem / "global" / "GLOBAL_MEMORY.md").write_text("# mem\n")
    mem.chmod(0o555)
    (mem / "task-specific").chmod(0o555)

    base_env = {
        "PATH": os.environ["PATH"],
        "ECC_RC_CODE_DIR": str(repo),
        "ECC_RC_VENV": str(tmp_path / "venv"),
        "ECC_RC_CRED_FILE": str(cred),
        "ECC_RC_WORKER_KEY_VAR": "WORKER_KEY",
        "ECC_RC_WORKER_BASE_URL": "http://127.0.0.1:2",
        "ECC_RC_WORKER_MODEL": "qwen",
        "ECC_RC_WORKER_EFFORT": "low",
        "ECC_RC_SENIOR_BASE_URL_VAR": "SENIOR_URL",
        "ECC_RC_SENIOR_KEY_VAR": "SENIOR_KEY",
        "ECC_RC_SENIOR_MODEL": "gpt",
        "ECC_RC_SENIOR_EFFORT": "low",
        "ECC_RC_MAX_SHARE": "0.5",
        "ECC_RC_ALLOWED_GPUS": "0 1 2",
        "ECC_RC_PLAN": "1",
        "ECC_RC_CHECKIN": "12",
        "ECC_RC_ERRORS": "2",
        "ECC_RC_TIMEOUT_S": "600",
        "ECC_RC_MAX_TURNS": "40",
        "ECC_RC_ASSETS": str(tmp_path),
        "ECC_RC_HF_HOME": str(tmp_path),
        "ECC_RC_LLVMPIPE_SCRIPT": str(llvmpipe),
        "ECC_RC_MESA_EGL_VENDOR": "/usr/share/glvnd/egl_vendor.d/50_mesa.json",
        "ECC_RC_CUDA_LIB": "/usr/local/cuda/lib64",
        "ECC_RC_TORCH_LIB": "/tmp",
        "ECC_RC_TORCH_ARCH": "9.0",
        "VLA_ENDPOINT": "http://127.0.0.1:29971",
        "RC_GPU": "0",
        "RC_RENDER": "cpu",
    }

    try:
        out_dir = tmp_path / "out"
        # Invalid value rejected
        bad = subprocess.run(
            ["bash", str(script), "atomic", "OpenDrawer", "1", str(out_dir), str(mem)],
            env={**base_env, "ECC_RC_RLDX_LAZY_RENDER": "2"},
            capture_output=True,
            text=True,
        )
        assert bad.returncode == 2
        assert "ECC_RC_RLDX_LAZY_RENDER must be 0 or 1" in bad.stderr

        # Default (0/unset): RPENT_RLDX_LAZY_RENDER stays unset, CVD=""
        off = subprocess.run(
            [
                "bash",
                str(script),
                "atomic",
                "OpenDrawer",
                "1",
                str(out_dir / "off"),
                str(mem),
            ],
            env={**base_env, "RPENT_RLDX_LAZY_RENDER": "1"},
            capture_output=True,
            text=True,
        )
        assert off.returncode == 0, off.stderr
        assert "LAZY=<unset>" in off.stdout
        assert "CVD=\n" in off.stdout
        assert "STEPS=8" in off.stdout
        assert "lazy_render=1" not in off.stdout

        # Opt-in (1): RPENT_RLDX_LAZY_RENDER=1 and logged in banner
        on = subprocess.run(
            [
                "bash",
                str(script),
                "atomic",
                "OpenDrawer",
                "1",
                str(out_dir / "on"),
                str(mem),
            ],
            env={**base_env, "ECC_RC_RLDX_LAZY_RENDER": "1"},
            capture_output=True,
            text=True,
        )
        assert on.returncode == 0, on.stderr
        assert "LAZY=1" in on.stdout
        assert "CVD=\n" in on.stdout
        assert "STEPS=8" in on.stdout
        assert "lazy_render=1" in on.stdout
    finally:
        mem.chmod(stat.S_IRWXU)
        (mem / "task-specific").chmod(stat.S_IRWXU)
