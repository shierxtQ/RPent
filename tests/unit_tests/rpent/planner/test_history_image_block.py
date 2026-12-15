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

"""The block window of the history image budget (``RPENT_HISTORY_IMAGE_BLOCK``).

Off by default (the sliding budget is unchanged). When on, the request history
is append-only between two block drops, so a prefix cache keeps hitting.
"""

from __future__ import annotations

import pytest
from pydantic_ai import BinaryContent
from pydantic_ai.messages import ModelRequest, UserPromptPart

from rpent.planner import api_loop

PLACEHOLDER = "[earlier camera image omitted to bound request size]"
KIB = 1024


def _history(n: int, nbytes: int = 100 * KIB) -> list[ModelRequest]:
    return [
        ModelRequest(
            parts=[
                UserPromptPart(
                    content=[
                        f"step {i}",
                        BinaryContent(
                            data=bytes([i % 251]) * nbytes, media_type="image/png"
                        ),
                    ]
                )
            ]
        )
        for i in range(n)
    ]


def _flat(messages) -> list[str]:
    """One comparable string per content item, in request order."""
    out = []
    for m in messages:
        for part in m.parts:
            for item in part.content:
                out.append(
                    item
                    if isinstance(item, str)
                    else f"<image {item.data[0]} {len(item.data)}>"
                )
    return out


def _common_prefix(a: list[str], b: list[str]) -> int:
    n = 0
    for x, y in zip(a, b):
        if x != y:
            break
        n += 1
    return n


@pytest.fixture(autouse=True)
def _env(monkeypatch):
    for name in (
        "RPENT_MAX_HISTORY_IMAGE_MIB",
        "RPENT_MAX_HISTORY_IMAGES",
        "RPENT_HISTORY_IMAGE_BLOCK",
    ):
        monkeypatch.delenv(name, raising=False)


def test_default_is_the_sliding_budget(monkeypatch):
    msgs = _history(60)  # 6,000 KiB of images against the 4 MiB budget
    flat = _flat(api_loop._prune_history_images(msgs))
    assert flat.count(PLACEHOLDER) == 60 - 40  # 40 images of 100 KiB fit in 4,096 KiB
    monkeypatch.setenv("RPENT_HISTORY_IMAGE_BLOCK", "1")  # 1 or less also means "off"
    assert _flat(api_loop._prune_history_images(msgs)) == flat


def test_nothing_changes_below_the_budget(monkeypatch):
    monkeypatch.setenv("RPENT_HISTORY_IMAGE_BLOCK", "16")
    msgs = _history(40)
    assert api_loop._prune_history_images(msgs) is msgs


def test_block_window_respects_budget_and_keeps_recent(monkeypatch):
    monkeypatch.setenv("RPENT_HISTORY_IMAGE_BLOCK", "16")
    for n in range(41, 140):
        out = api_loop._prune_history_images(_history(n))
        flat = _flat(out)
        dropped = flat.count(PLACEHOLDER)
        kept = n - dropped
        assert dropped % 16 == 0 and dropped > 0
        assert kept * 100 * KIB <= 4 * KIB * KIB  # within the byte budget
        assert kept >= 40 - 15  # at most one block below what the budget allows
        # the omitted images are the oldest ones, the kept ones a contiguous newest run
        assert all(x == PLACEHOLDER for x in flat[1 : 2 * dropped : 2])
        assert all(x.startswith("<image") for x in flat[2 * dropped + 1 :: 2])


def test_history_is_append_only_between_block_drops(monkeypatch):
    """The point of the block window: consecutive requests share their whole prefix except once per block."""

    def breaks(block: str | None) -> int:
        if block is None:
            monkeypatch.delenv("RPENT_HISTORY_IMAGE_BLOCK", raising=False)
        else:
            monkeypatch.setenv("RPENT_HISTORY_IMAGE_BLOCK", block)
        count, prev = 0, None
        for n in range(30, 140):
            flat = _flat(api_loop._prune_history_images(_history(n)))
            if prev is not None and _common_prefix(prev, flat) < len(prev):
                count += 1
            prev = flat
        return count

    sliding = breaks(None)
    blocked = breaks("16")
    assert (
        sliding == 139 - 40
    )  # once over the budget, every new image rewrites an old message
    assert (
        blocked == 7
    )  # one rewrite per 16 new images (41..139 -> drops at 41, 57, ..., 137)


def test_block_window_with_the_count_cap(monkeypatch):
    monkeypatch.setenv("RPENT_HISTORY_IMAGE_BLOCK", "8")
    monkeypatch.setenv("RPENT_MAX_HISTORY_IMAGES", "20")
    for n in range(21, 80):
        flat = _flat(api_loop._prune_history_images(_history(n, 10 * KIB)))
        kept = n - flat.count(PLACEHOLDER)
        assert kept <= 20 and kept >= 20 - 7 and (n - kept) % 8 == 0


def test_a_single_huge_image_is_still_shown(monkeypatch):
    monkeypatch.setenv("RPENT_HISTORY_IMAGE_BLOCK", "16")
    msgs = _history(3, 3 * KIB * KIB)  # three 3 MiB images: only the two newest stay
    flat = _flat(api_loop._prune_history_images(msgs))
    assert (
        flat.count(PLACEHOLDER) == 1
        and flat[-1].startswith("<image")
        and flat[-3].startswith("<image")
    )
