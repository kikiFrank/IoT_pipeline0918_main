"""Offline only. Compare confidence cutoffs on saved 1920x1080 best_body crops."""
import argparse
import json
from pathlib import Path


# Hand-checked equipment samples from ReID2. Not used by the detector or tracker.
REFERENCES = {
    "cam-002": (1264, 80, 1302, 159),
    "cam-005": (1538, 659, 1620, 802),
    "cam-009": (684, 200, 727, 292),
}


def overlaps_equipment(box, ref):
    if ref is None:
        return False
    x, y, r, b = box
    left, top, right, bottom = ref
    area = max(0, min(r, right) - max(x, left)) * max(0, min(b, bottom) - max(y, top))
    union = (r - x) * (b - y) + (right - left) * (bottom - top) - area
    return area >= .75 * union


def sweep(path, run):
    groups = ([], [])
    for file in path.rglob("sample.json"):
        data = json.loads(file.read_text(encoding="utf-8"))
        if data.get("box_run_id") != run or data.get("frame_size") != [1920, 1080]:
            continue
        fixed = overlaps_equipment(data["bbox"], REFERENCES.get(data["camera_id"]))
        groups[int(fixed)].append(data["quality"]["detection"])
    if not any(groups):
        raise SystemExit("No matching body samples")
    other, fixed = groups
    print(f"equipment={len(fixed)} other={len(other)}")
    print("cutoff,rejected_equipment,rejected_other")
    for threshold in (.50, .51, .53, .55, .58, .60, .65, .70, .75):
        print(threshold, sum(q < threshold for q in fixed),
              sum(q < threshold for q in other), sep=",")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("best_body", type=Path)
    parser.add_argument("box_run_id")
    args = parser.parse_args()
    sweep(args.best_body, args.box_run_id)
