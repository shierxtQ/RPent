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

"""The lite arms' senior memory: each task's corpus files, verbatim, in one read-only Markdown file."""

from __future__ import annotations

import json
import os

import pytest

from scripts.ecc_robocasa import common as C
from scripts.ecc_robocasa import render_senior_memory as RS


def _corpus(root):
    specific = root / "corpus" / "task-specific"
    specific.mkdir(parents=True)
    (root / "corpus" / "global").mkdir()
    (root / "corpus" / "global" / "GLOBAL_MEMORY.md").write_text("# global lessons\n")
    (root / "corpus" / "README.md").write_text("# layout\n")
    (specific / "OpenDrawer.md").write_text("# note\n\n```text\npull the handle\n```\n")
    for task in ("OpenDrawer", "CloseFridge"):
        (specific / f"{task}_s0.json").write_text(
            json.dumps({"task": task, "success": True})
        )
        (specific / f"{task}_s0_recipe.jsonl").write_text('{"action": "rldx_skill"}\n')
    code = root / "code"
    manifest = code / C.TARGET50_MANIFEST
    manifest.parent.mkdir(parents=True)
    splits = {s: {"tasks": []} for s in C.SPLITS}
    splits[C.SPLITS[0]]["tasks"] = ["OpenDrawer", "CloseFridge"]
    manifest.write_text(json.dumps({"splits": splits}))
    return root / "corpus", code


def test_each_task_gets_its_files_verbatim_and_read_only(tmp_path):
    corpus, code = _corpus(tmp_path)
    tree = C.tree_hash(C.tree_files(corpus))
    out = tmp_path / "senior_memory"
    argv = [
        "--source",
        str(corpus),
        "--expect-tree",
        tree,
        "--out",
        str(out),
        "--code-dir",
        str(code),
    ]
    assert RS.main(argv) == 0
    drawer = (out / "OpenDrawer.md").read_text()
    assert drawer.startswith("# OpenDrawer: task memory\n")
    # The note holds a ``` fence, so its own fence is longer.
    assert "## task-specific/OpenDrawer.md\n\n````markdown\n# note\n" in drawer
    assert (
        '## task-specific/OpenDrawer_s0.json\n\n```json\n{"task": "OpenDrawer"'
        in drawer
    )
    assert "global lessons" not in drawer and "CloseFridge" not in drawer
    fridge = (out / "CloseFridge.md").read_text()
    assert "CloseFridge.md`" not in fridge and "_s0_recipe.jsonl" in fridge
    doc = json.loads((out / "RENDER.json").read_text())
    assert doc["source_tree_sha256"] == tree
    assert doc["tasks"]["CloseFridge"]["missing"] == ["task-specific/CloseFridge.md"]
    assert doc["excluded"] == ["README.md", "global/GLOBAL_MEMORY.md"]
    assert doc["tasks"]["OpenDrawer"]["sha256"] == C.sha256_file(out / "OpenDrawer.md")
    assert not os.access(out, os.W_OK) and not os.access(out / "OpenDrawer.md", os.W_OK)
    with pytest.raises(SystemExit, match="exists"):
        RS.main(argv)


def test_the_source_must_be_the_frozen_corpus_with_every_task(tmp_path):
    corpus, code = _corpus(tmp_path)
    out = str(tmp_path / "out")
    with pytest.raises(SystemExit, match="tree sha256"):
        RS.main(
            [
                "--source",
                str(corpus),
                "--expect-tree",
                "0" * 64,
                "--out",
                out,
                "--code-dir",
                str(code),
            ]
        )
    (corpus / "task-specific" / "CloseFridge_s0.json").unlink()
    tree = C.tree_hash(C.tree_files(corpus))
    with pytest.raises(SystemExit, match="differ from the Target50 tasks"):
        RS.main(
            [
                "--source",
                str(corpus),
                "--expect-tree",
                tree,
                "--out",
                out,
                "--code-dir",
                str(code),
            ]
        )
