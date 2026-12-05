"""What to look for: instruction -> targets (phrases of the objects to find/track), and, separately,
which ground-truth object each target is.

    targets, gt = make_targets(frame)
    # targets: ["alphabet soup", "basket"]                 -> given to the method
    # gt:      {0: "alphabet_soup_1", 1: "basket_1"}      -> used by the metrics only

A target is identified by its index. The same phrase twice means two different objects.
The phrases come from GAM's LIBERO slot table (the phrases GAM prompts WildDet3D with); any other
list of phrases works the same way.
"""
from __future__ import annotations

import json
import re
from functools import lru_cache
from pathlib import Path

from perception_bench.frame import Frame

WS = Path(__file__).resolve().parents[1]
GAM_SLOT_TABLE = WS / "Grounded-Action-Model/benchmarks/libero_pro/assets/lang_slots.json"


def _norm(text: str) -> str:
    return " ".join(text.lower().replace("_", " ").split())


def object_phrase(obj_name: str) -> str:
    """'alphabet_soup_1' -> 'alphabet soup'."""
    return _norm(re.sub(r"_\d+$", "", obj_name))


@lru_cache(maxsize=4)
def _slot_table(path: str) -> dict:
    return {_norm(k): v for k, v in json.loads(Path(path).read_text()).items()}


def gam_targets(instruction: str, table_path=GAM_SLOT_TABLE) -> list[str] | None:
    """The objects of an instruction from GAM's slot table, or None if it is not in the table.

    GAM's table has 4 slots [pick0, place0, pick1, place1]; "put both moka pots on the stove" is
    ['moka pot', 'stove', 'moka pot', 'stove']. Both moka pots are different objects, but both stoves
    are the same one, so a repeated place phrase is dropped: ['moka pot', 'stove', 'moka pot'].
    (This uses GAM's slot order; the methods never see it.)"""
    slots = _slot_table(str(table_path)).get(_norm(instruction))
    if slots is None:
        return None
    targets, places = [], set()
    for k, phrase in enumerate(slots):
        if not phrase:
            continue
        if k % 2 == 1:                  # a place slot
            if phrase in places:
                continue
            places.add(phrase)
        targets.append(phrase)
    return targets


def make_targets(frame: Frame, table_path=GAM_SLOT_TABLE) -> tuple[list[str], dict]:
    targets = gam_targets(frame.instruction, table_path)
    if targets is None:   # not in GAM's table: the task's objects of interest
        targets = [object_phrase(n) for n in frame.objects_of_interest]
    return targets, match_ground_truth(frame, targets)


def match_ground_truth(frame: Frame, targets: list[str]) -> dict:
    """Target index -> ground-truth object name (None if no object matches).

    A phrase matches an object when one name contains the other ("cream cheese box" ~ cream_cheese_1).
    Objects of interest are preferred; each object is used once, so a repeated phrase gets different
    objects."""
    names = sorted(frame.objects, key=lambda n: (n not in frame.objects_of_interest, n))
    gt, used = {}, set()
    for i, phrase in enumerate(targets):
        p = _norm(phrase)
        cands = [n for n in names if (object_phrase(n) in p or p in object_phrase(n)) and n not in used]
        gt[i] = cands[0] if cands else None
        if gt[i]:
            used.add(gt[i])
    return gt
