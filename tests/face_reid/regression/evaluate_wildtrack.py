"""Evaluate BOX_TRACE logs against EPFL WILDTRACK on a common set of visible boxes.

Run with --help for inputs. Requires numpy, scipy and opencv-python. Use only
on the original synchronized 25 fps test replay from the beginning of the
seven source files. Offsets are estimated from boxes, never from assigned IDs.
"""
import argparse
from collections import Counter, defaultdict
from itertools import combinations
import json
from pathlib import Path

import cv2
import numpy as np
from scipy.optimize import linear_sum_assignment


def annotations(root):
    """Move undistorted annotation corners into original sensor coordinates."""
    models = {}
    for camera in range(1, 8):
        name = f"CVLab{camera}" if camera <= 4 else f"IDIAP{camera - 4}"
        file = root / "calibrations/intrinsic_original" / f"intr_{name}.xml"
        fs = cv2.FileStorage(str(file), cv2.FILE_STORAGE_READ)
        models[camera] = fs.getNode("camera_matrix").mat(), fs.getNode("distortion_coefficients").mat()
        fs.release()
    truth = {}
    for tick in range(2, 120):
        people = json.loads((root / "annotations_positions" / f"{5*tick:08}.json").read_text())
        for camera, (matrix, distortion) in models.items():
            boxes, ids = [], []
            for person in people:
                view = person["views"][camera-1]
                if view["xmin"] < 0:
                    continue
                boxes.append([view[key] for key in ("xmin", "ymin", "xmax", "ymax")])
                ids.append(person["personID"])
            if boxes:
                corners = np.asarray(boxes, float).reshape(-1, 1, 2)
                xy = cv2.undistortPoints(corners, matrix, None).reshape(-1, 2)
                rays = np.column_stack((xy, np.ones(len(xy))))
                projected = cv2.projectPoints(rays, np.zeros(3), np.zeros(3), matrix, distortion)[0]
                truth[camera, tick] = projected.reshape(-1, 4), ids
    return truth


def read_trace(path, after_reconnect=False):
    data = defaultdict(lambda: defaultdict(list))
    origins = {}
    timing = {}
    warnings = set()
    with path.open(encoding="utf-8", errors="replace") as log:
        for line in log:
            if after_reconnect and line.startswith("[RTSP_INPUT_ONLINE] "):
                fields = dict(item.split("=", 1) for item in line.split()[1:] if "=" in item)
                cam = int(fields["camera"][-3:])
                data.pop(cam, None)
                origins.pop(cam, None)
                timing.pop(cam, None)
                warnings.discard(cam)
                continue
            if not line.startswith("[BOX_TRACE] "):
                continue
            _, camera, frame, timestamp, x, y, w, h, person, temporary, track = line.split()
            x, y, w, h = map(int, (x, y, w, h))
            cam, frame = int(camera[-3:]), int(frame)
            if after_reconnect:
                frame -= origins.setdefault(cam, frame - 1)
            # These clips run at 25 Hz. Capture clocks are only a diagnostic.
            # A large residual can mean a stall, dropped frames or clock correction.
            if frame <= 1500:
                origin = int(timestamp) - 40 * frame
                if abs(origin - timing.setdefault(cam, origin)) > 250:
                    warnings.add(cam)
            data[cam][frame].append(
                (x, y, x+w, y+h, int(person), int(temporary), track))
    if set(data) != set(range(1, 8)) or any(max(frames) < 1450 for frames in data.values()):
        raise ValueError(f"{path} requires a full seven-camera replay with AIBOX_TRACE_BOXES=1")
    return data, sorted(warnings)


def iou(a, b):
    left = np.maximum(a[:, None, :2], b[None, :, :2])
    right = np.minimum(a[:, None, 2:], b[None, :, 2:])
    inter = np.maximum(right-left, 0).prod(2)
    area_a = (a[:, 2:]-a[:, :2]).prod(1)
    area_b = (b[:, 2:]-b[:, :2]).prod(1)
    return inter / np.maximum(1, area_a[:, None] + area_b[None, :] - inter)


def align(truth, camera, frames, offset):
    for frame, boxes in frames.items():
        seconds = (frame-1) / 25 + offset
        tick = round(seconds * 2)
        if (camera, tick) not in truth:
            continue
        gt, ids = truth[camera, tick]
        matrix = iou(np.array([box[:4] for box in boxes]), gt)
        row, col = linear_sum_assignment(-matrix)
        for i, j in zip(row, col):
            yield matrix[i, j], (tick, camera, ids[j]), (abs(seconds-tick/2), *boxes[i][4:], frame)


def associate(path, truth, after_reconnect=False):
    observed, offsets = {}, {}
    traces, warnings = read_trace(path, after_reconnect)
    for camera, frames in traces.items():
        def score(offset):
            return round(sum(v for v, key, _ in align(truth, camera, frames, offset)
                             if v > .30 and (not after_reconnect or key[0] >= 26)), 1)
        offsets[camera] = max((score(i/10), i/10) for i in range(-2, 121 if after_reconnect else 33))[1]
        if after_reconnect and (offsets[camera] > 10 or max(frames) < 25*(60-offsets[camera])):
            raise ValueError(f"{path}: camera {camera} does not cover the 10–60 s window")
        for v, key, value in align(truth, camera, frames, offsets[camera]):
            if after_reconnect and key[0] < 20:
                continue
            if v >= .50 and (key not in observed or value < observed[key]):
                observed[key] = value
    return observed, offsets, warnings


def metrics(rows, keys):
    by_tick = defaultdict(list)
    by_person = defaultdict(list)
    assigned = defaultdict(set)
    people = defaultdict(set)
    linked_people = set()
    confused_people = set()
    counts = Counter()
    for key in keys:
        tick, camera, truth_id = key
        _, person, temporary, track, _ = rows[key]
        counts["formal" if person else "temporary" if temporary else "missing"] += 1
        by_tick[tick].append((camera, truth_id, person))
        by_person[camera, truth_id].append((tick, person, track))
        if person:
            assigned[track].add(person)
            people[truth_id].add(person)
    for group in by_tick.values():
        for (c, x, p), (d, y, q) in combinations(group, 2):
            if c == d:
                continue
            counts["positive"] += int(x == y)
            counts["both_assigned"] += int(x == y and bool(p and q))
            if p and p == q:
                counts["correct" if x == y else "incorrect"] += 1
                if x == y:
                    linked_people.add(x)
                else:
                    confused_people.add(tuple(sorted((x, y))))
    # Separate late correction of a live binding from fragmentation by the tracker.
    for appearances in by_person.values():
        sequence = sorted(appearances)
        for (i, p, a), (j, q, b) in zip(sequence, sequence[1:]):
            if j - i <= 4 and p and q:
                counts["adjacent_assigned"] += 1
                if p != q:
                    counts["rebound" if a == b else "fragmented"] += 1
    counts["changed_tracks"] = sum(len(ids) > 1 for ids in assigned.values())
    counts["repeated_changes"] = sum(len(ids) > 2 for ids in assigned.values())
    counts["linked_people"] = len(linked_people)
    counts["confused_pairs"] = len(confused_people)
    counts["truth_with_P"] = len(people)
    counts["truth_multiple_P"] = sum(len(ids) > 1 for ids in people.values())
    counts["n"] = len(keys)
    for name, hits, total in (
        ("formal", counts["formal"], len(keys)),
        ("temporary", counts["temporary"], len(keys)),
        ("precision", counts["correct"], counts["correct"] + counts["incorrect"]),
        ("recall", counts["correct"], counts["positive"]),
        ("switch", counts["fragmented"] + counts["rebound"], counts["adjacent_assigned"]),
    ):
        counts[name + "_pct"] = round(100 * hits / total, 2) if total else None
    return dict(counts)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--after-reconnect", action="store_true",
                        help="Score 10–60 s after a synchronized restart. Keep RTSP_INPUT_ONLINE lines.")
    parser.add_argument("dataset", type=Path, help="WILDTRACK root with annotations_positions and calibrations")
    parser.add_argument("logs", type=Path, nargs="+", help="cnn.log or BOX_TRACE-only extracts")
    args = parser.parse_args()
    truth = annotations(args.dataset)
    runs = [associate(log, truth, args.after_reconnect) for log in args.logs]
    common = set.intersection(*(set(rows) for rows, _, _ in runs))
    if not common:
        parser.error("No overlapping annotated observations. Check the replay start and calibration.")
    for path, (rows, offsets, warnings) in zip(args.logs, runs):
        print(json.dumps({"log": str(path), "offset_seconds": offsets, "all": metrics(rows, rows),
                          "check_timing_cameras": warnings,
                          "common": metrics(rows, common)}, ensure_ascii=False))


if __name__ == "__main__":
    main()
