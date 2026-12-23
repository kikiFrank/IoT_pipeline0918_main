#!/usr/bin/env python3
"""Summarize idle and running CPU, RSS, and optional sysfs CSV captures."""
import argparse
import csv
import json
import math
import statistics
from pathlib import Path


def read_csv(path):
    with path.open(encoding="utf-8-sig", newline="") as source:
        yield from csv.DictReader(source)


def series(rows, name, skip, divisor=1):
    values = []
    for row in rows:
        raw = row[name].strip()
        if raw.casefold() in {"", "na", "n/a"}:
            continue
        value = float(raw)
        if not math.isfinite(value) or value < 0:
            raise ValueError(f"Invalid {name}: {raw}")
        values.append(value / divisor)
    values = values[skip:]
    if not values:
        return {"samples": 0, "mean": None, "min": None, "max": None}
    return {"samples": len(values), "mean": statistics.mean(values), "min": min(values), "max": max(values)}


def summarize(baseline, process, sysfs, idle_skip, running_skip, interval):
    idle = list(read_csv(baseline))
    running = list(read_csv(process))
    idle_cpu = series(idle, "total_cpu_percent", idle_skip)
    running_cpu = series(running, "total_cpu_percent", running_skip)
    delta = None
    if idle_cpu["mean"] is not None and running_cpu["mean"] is not None:
        delta = running_cpu["mean"] - idle_cpu["mean"]
    result = {
        "sample_interval_seconds": interval,
        "idle_samples_skipped_per_metric": idle_skip,
        "running_samples_skipped_per_metric": running_skip,
        "idle_total_cpu_percent": idle_cpu,
        "running_total_cpu_percent": running_cpu,
        "total_cpu_delta_pp": delta,
        "process_cpu_percent_one_core_equals_100": series(running, "proc_cpu_percent", running_skip),
        "process_rss_mib": series(running, "proc_rss_kb", running_skip, divisor=1024),
    }
    if sysfs:
        groups = {}
        for row in read_csv(sysfs):
            groups.setdefault(row["raw_path"], []).append(row)
        result["sysfs"] = [
            {
                "path": path,
                "node": rows[0]["node"],
                "type": rows[0]["type"],
                "util_percent": series(rows, "util_percent", running_skip),
                "reported_frequency_in_source_units": series(rows, "cur_freq", running_skip),
            }
            for path, rows in groups.items()
        ]
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline", required=True, type=Path)
    parser.add_argument("--process", required=True, type=Path)
    parser.add_argument("--sysfs", type=Path)
    parser.add_argument("--idle-skip", type=int, default=0)
    parser.add_argument("--running-skip", type=int, default=0)
    parser.add_argument("--interval", required=True, type=float, help="Recorded sampling interval in seconds.")
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    try:
        if min(args.idle_skip, args.running_skip) < 0 or not math.isfinite(args.interval) or args.interval <= 0:
            raise ValueError("Expected nonnegative skip counts and positive sample interval")
        metrics = summarize(args.baseline, args.process, args.sysfs, args.idle_skip, args.running_skip, args.interval)
        with args.out.open("x", encoding="utf-8") as destination:
            json.dump(metrics, destination, indent=2, ensure_ascii=False, allow_nan=False)
            destination.write("\n")
    except (KeyError, OSError, ValueError) as error:
        parser.exit(1, f"Resource summary failed: {error}\n")


if __name__ == "__main__":
    main()
