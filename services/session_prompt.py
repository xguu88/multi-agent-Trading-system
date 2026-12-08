"""Character-budgeted history selection; never slice an individual stored fact."""
from copy import deepcopy
import json


def _encode(turns):
    return json.dumps(turns, ensure_ascii=False, separators=(",", ":"))


def build_session_prompt(turns, max_chars):
    """Return JSON, an observable omission code, and the retained turn count.

    Input is the I-04 validated chronological history. The effective current
    query is carried separately and is NEVER part of this historical budget.
    No compressed text is invented to stand in for an original requirement.
    """
    limit = max(2, min(8000, max_chars))  # At least the complete JSON array [].
    selected = []
    seen = set()
    # Keep the newest occurrence of an identical snapshot, retaining chronology.
    for turn in reversed(turns):
        key = json.dumps(turn, ensure_ascii=False, sort_keys=True)
        if key not in seen:
            selected.append(deepcopy(turn))
            seen.add(key)
    selected.reverse()
    changed = len(selected) != len(turns)

    def result():
        return _encode(selected), "SESSION_PROMPT_TRIMMED" if changed else None, len(selected)

    if len(_encode(selected)) <= limit:
        return result()

    # Low-value recommendation lists go first, oldest first; keep needs intact.
    for turn in selected:
        if "recommendations" in turn:
            del turn["recommendations"]
            changed = True
        if len(_encode(selected)) <= limit:
            return result()

    # Older summaries are lower priority than the latest need and its preferences.
    while len(selected) > 1 and len(_encode(selected)) > limit:
        selected.pop(0)
        changed = True
    if len(_encode(selected)) <= limit:
        return result()

    # Last resort: keep the newest exact need without optional collections.
    selected = [{"need": selected[-1]["need"]}] if selected else []
    changed = True
    if len(_encode(selected)) <= limit:
        return result()
    # Do not substitute an older need or a truncated fragment for the newest one.
    return "[]", "SESSION_PROMPT_OMITTED", 0
