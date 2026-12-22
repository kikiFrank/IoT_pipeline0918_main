"""Summarize actual actor decisions without exporting photos, vectors or track UUIDs."""
import argparse
from collections import Counter, defaultdict
from pathlib import Path


def audit(log):
    claims = Counter()
    revised = Counter()
    lanes = defaultdict(set)
    locked = {}
    conflicts = overwritten = invalid_allocations = 0
    ready = False
    for line in log:
        if line.startswith("[ACTOR_GALLERY]"):
            ready |= "ready=1 reserved=3" in line
        if not line.startswith(("[BOX_ID]", "[BOX_REVOKE]", "[ACTOR_CONFLICT]")):
            continue
        values = dict(item.split("=", 1) for item in line.split() if "=" in item)
        track = values["camera"], values["track"]
        if line.startswith("[ACTOR_CONFLICT]"):
            conflicts += 1
            locked.pop(track, None)
            continue
        if line.startswith("[BOX_REVOKE]"):
            overwritten += int(track in locked)
            continue
        slot = int(values["id"][1:])
        if values["action"] == "face":
            claims[slot] += 1
            lanes[slot].add(values["camera"])
            revised[slot] += int(int(values["previous"]) not in (0, slot))
            locked[track] = slot
        else:
            invalid_allocations += int(values["action"] == "new" and slot <= 3)
            overwritten += int(track in locked)
    print(f"gallery_ready={ready} conflicts={conflicts} body_after_face={overwritten} "
          f"new_in_reserved_range={invalid_allocations}")
    for slot, actor in enumerate("HKT", 1):
        print(f"P{slot} {actor} face_binds={claims[slot]} corrected={revised[slot]} "
              f"cameras={','.join(sorted(lanes[slot]))}")
    return ready and not overwritten and not invalid_allocations


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("cnn_log", type=Path)
    args = parser.parse_args()
    with args.cnn_log.open(encoding="utf-8", errors="replace") as log:
        raise SystemExit(0 if audit(log) else 1)
