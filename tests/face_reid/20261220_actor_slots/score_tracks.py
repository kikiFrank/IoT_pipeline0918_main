"""Evaluate independent visible intervals, keyed by camera, track and frame.

CSV columns: camera,slot,first,last,tracks. Space-separated UUIDs allow
fragmentation. An empty tracks cell records a missed person. Use H/K/T,
worker (any formal ordinary ID), or ignore. Include each visible interval
only once. Keep ground truth outside the runtime directory.
"""
import argparse
import csv
from collections import Counter, defaultdict


def read_trace(path):
    frames = defaultdict(dict)
    traces = defaultdict(dict)
    allocated = []
    errors = Counter()
    last = {}
    with open(path, errors="replace") as stream:
        for line in stream:
            if line.startswith("[BOX_FRAME] "):
                _, cam, f, t, pts = line.split()
                f, t, pts = int(f), int(t), int(pts)
                if cam in last:
                    prev, _, tick = last[cam]
                    errors["frame_order"] += int(f <= prev)
                    errors["pts_order"] += int(pts <= tick)
                frames[cam][f] = t
                last[cam] = f, t, pts
            elif line.startswith("[BOX_TRACE] "):
                _, cam, f, _, _, _, _, _, person, tmp, track = line.split()
                frame = traces[cam, int(f)]
                p = int(person)
                if p and p <= 3 and p in frame.values():
                    errors["duplicate_slot"] += 1
                frame[track] = p or (-1 if int(tmp) else 0)
            elif line.startswith("[BOX_ID] ") and " action=new " in line:
                row = dict(kv.split("=", 1) for kv in line.split()[1:] if "=" in kv)
                allocated.append((row["camera"], int(row["frame"]), row["id"]))
    return frames, traces, allocated, errors


def measure(frames, traces, rows):
    totals = defaultdict(Counter)
    seen = set()
    for row in rows:
        cam, label = row["camera"], row["slot"]
        if label == "ignore":
            continue
        if label not in ("H", "K", "T", "worker"):
            raise ValueError(label)
        tracks = set(row["tracks"].split())
        first, last = int(row["first"]), int(row["last"])
        if first > last or first not in frames[cam] or last not in frames[cam]:
            raise ValueError((cam, first, last))
        for f in range(first, last + 1):
            key = cam, label, f
            if label != "worker" and key in seen:
                raise ValueError(("overlapping truth", key))
            seen.add(key)
            found = [p for k, p in traces.get((cam, f), {}).items() if k in tracks]
            stat = totals[label]
            stat["visible"] += 1
            if not found:
                stat["miss"] += 1
            elif len(found) != 1:
                stat["multiple"] += 1
            elif found[0] <= 0:
                stat["temporary" if found[0] else "unassigned"] += 1
            elif (found[0] > 3 if label == "worker" else found[0] == "HKT".index(label) + 1):
                stat["correct" if label != "worker" else "ordinary"] += 1
            else:
                stat["wrong"] += 1
    return totals


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("log")
    p.add_argument("truth")
    args = p.parse_args()
    frames, traces, allocated, errors = read_trace(args.log)
    print("cameras", len(frames), "new", len(allocated), "errors", dict(errors))
    with open(args.truth, newline="", encoding="utf-8-sig") as f:
        totals = measure(frames, traces, csv.DictReader(f))
    for name in ("H", "K", "T", "worker"):
        v = totals[name]
        if v["visible"]:
            metric = "ordinary" if name == "worker" else "correct"
            print(name, dict(v), metric, format(v[metric] / v["visible"], ".2%"))
        else:
            print(name, "no labels")


if __name__ == "__main__":
    main()
