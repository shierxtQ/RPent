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

"""The senior's task memory for the lightweight BRACE / HSP-Plan arms: one Markdown file per Target50 task.

    python -I -B render_senior_memory.py --source CORPUS --expect-tree SHA256 --out DIR [--code-dir CODE]

The source is a RoboCasa memory corpus (``task-specific/`` and ``global/``,
e.g. ``GPT_6_astra_high``), whose tree hash (``common.tree_hash`` over
``common.tree_files``, as the final test hashes a corpus) must be
``--expect-tree``. Each task's file holds that task's files from
``task-specific/`` verbatim, in this order and when present: the task note
``<Task>.md``, the seed-0 record ``<Task>_s0.json`` and its recipe
``<Task>_s0_recipe.jsonl``; every Target50 task must have the record and the
recipe. The corpus's ``README.md`` and ``global/`` are not rendered: this is
task-level memory. The final test passes a task's file to the senior through
the cloud-corrections path (``final_test.products.s3_corrections`` = ``DIR``,
``RPENT_CLOUD_CORRECTIONS``), which only the senior's prompts include.

``DIR`` is written once: it must not exist. ``RENDER.json`` records the source,
its tree hash, every source file's and rendered file's sha256 and this script's
sha256; the files and the folder are then made read-only.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import stat
import sys
from datetime import datetime, timezone
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts.ecc_robocasa import common as C  # noqa: E402

#: A task's source files, in the rendered order, with their fence language.
PARTS = (
    ("{task}.md", "markdown", False),
    ("{task}_s0.json", "json", True),
    ("{task}_s0_recipe.jsonl", "jsonl", True),
)
_TICKS = re.compile(r"`+")


def fence(text: str, language: str) -> str:
    """``text`` in a code fence longer than any backtick run inside it."""
    longest = max((len(m.group()) for m in _TICKS.finditer(text)), default=0)
    ticks = "`" * max(3, longest + 1)
    body = text if text.endswith("\n") else text + "\n"
    return f"{ticks}{language}\n{body}{ticks}\n"


def render_task(task: str, files: list[tuple[str, str, str]]) -> str:
    """The task's Markdown: a title line, then each ``(relative path, language, text)`` under its path."""
    names = ", ".join(f"`{rel}`" for rel, _, _ in files)
    out = [
        f"# {task}: task memory\n\nThis task's files from the RoboCasa task memory, verbatim: {names}.\n"
    ]
    for rel, language, text in files:
        out.append(f"\n## {rel}\n\n{fence(text, language)}")
    return "".join(out)


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--source", required=True)
    p.add_argument(
        "--expect-tree", required=True, help="the source corpus's tree sha256"
    )
    p.add_argument("--out", required=True)
    p.add_argument(
        "--code-dir",
        default=str(REPO_ROOT),
        help="the code whose Target50 manifest names the tasks",
    )
    args = p.parse_args(argv)
    source, out = Path(args.source).resolve(), Path(args.out)
    if out.exists():
        raise SystemExit(f"{out} exists: the senior memory is rendered once")
    tree = C.tree_hash(C.tree_files(source))
    if tree != args.expect_tree:
        raise SystemExit(f"{source}: tree sha256 {tree}, expected {args.expect_tree}")
    tasks = [task for _, task in C.load_target50(args.code_dir)]
    specific = source / "task-specific"
    pairs = {p.name.removesuffix("_s0.json") for p in specific.glob("*_s0.json")}
    if pairs != set(tasks):
        raise SystemExit(
            f"the corpus's seed-0 records {sorted(pairs ^ set(tasks))[:6]} differ from the Target50 tasks"
        )
    rendered: dict[str, dict] = {}
    texts: dict[str, str] = {}
    for task in tasks:
        files, sources, missing = [], {}, []
        for pattern, language, required in PARTS:
            path = specific / pattern.format(task=task)
            rel = path.relative_to(source).as_posix()
            if not path.is_file():
                if required:
                    raise SystemExit(f"{task}: {rel} is missing")
                missing.append(rel)
                continue
            raw = path.read_bytes()
            files.append((rel, language, raw.decode("utf-8")))
            sources[rel] = hashlib.sha256(raw).hexdigest()
        texts[task] = render_task(task, files)
        data = texts[task].encode("utf-8")
        rendered[task] = {
            "file": f"{task}.md",
            "sha256": hashlib.sha256(data).hexdigest(),
            "bytes": len(data),
            "chars_stripped": len(texts[task].strip()),
            "sources": sources,
            "missing": missing,
        }
    out.mkdir(parents=True)
    for task, text in texts.items():
        (out / f"{task}.md").write_text(text, encoding="utf-8")
    doc = {
        "rendered_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "source": str(source),
        "source_tree_sha256": tree,
        # every source file no task file holds (README.md, global/, other tasks' files)
        "excluded": sorted(
            set(C.tree_files(source))
            - {rel for r in rendered.values() for rel in r["sources"]}
        ),
        "renderer": {
            "path": str(Path(__file__).resolve()),
            "sha256": C.sha256_file(Path(__file__).resolve()),
        },
        "tasks": rendered,
        "tree_sha256": C.tree_hash(
            {f"{t}.md": r["sha256"] for t, r in rendered.items()}
        ),
    }
    (out / "RENDER.json").write_text(
        json.dumps(doc, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    read_only = stat.S_IRUSR | stat.S_IRGRP | stat.S_IROTH
    for path in out.iterdir():
        os.chmod(path, read_only)
    os.chmod(out, read_only | stat.S_IXUSR | stat.S_IXGRP | stat.S_IXOTH)
    sizes = sorted(r["bytes"] for r in rendered.values())
    print(
        f"{len(rendered)} task files in {out} (bytes min {sizes[0]}, median {sizes[len(sizes) // 2]}, max {sizes[-1]}); "
        f"{sum(1 for r in rendered.values() if r['missing'])} without a task note; tree {doc['tree_sha256']}"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
