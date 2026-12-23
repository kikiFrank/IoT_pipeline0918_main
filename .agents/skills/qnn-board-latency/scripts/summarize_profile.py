#!/usr/bin/env python3
"""Summarize per-execution QNN or single-graph QTLD profiling events."""
import argparse
import csv
import json
import math
import re
import statistics
from pathlib import Path


DEFAULT_METRICS = (
    "Accelerator (execute excluding wait) time",
    "QNN (execute) time",
)
TO_US = {"ns": 0.001, "us": 1.0, "µs": 1.0, "μs": 1.0, "ms": 1000.0, "s": 1_000_000.0}
CSV_FIELDS = ("message", "time", "unit of measurement", "event level", "event identifier")
TIMING_LINE = re.compile(r"^\s*([^:]+):\s*([+-]?[\d.eE]+)\s*(ns|us|µs|μs|ms|s)\s*$", re.I)
QNN_EXECUTION_BLOCK = re.compile(r"(?m)^\s*Execute Stat ([0-9]+)[ \t]*$")


def qnn_events(path):
    with path.open(encoding="utf-8-sig", newline="") as source:
        rows = csv.reader(source, skipinitialspace=True)
        for row in rows:
            fields = [field.strip().casefold() for field in row]
            if set(CSV_FIELDS).issubset(fields):
                phase, value, unit, level, name = (fields.index(key) for key in CSV_FIELDS)
                break
        else:
            raise ValueError("QNN profile CSV header was not found")

        last_column = max(phase, value, unit, level, name)
        for row in rows:
            if len(row) <= last_column:
                continue
            if row[phase].strip().casefold() in {"execute", "backend"} and row[level].strip().casefold() == "root":
                yield row[name].strip(), row[value].strip(), row[unit].strip()


def qtld_events(path):
    text = path.read_text(encoding="utf-8-sig")
    if re.findall(r"(?im)^\s*Total Graph #:\s*(\d+)\s*$", text) != ["1"]:
        raise ValueError("Expected QTLD viewer output for exactly one graph")
    sections = re.split(r"(?im)^\s*-+Execute Info-+[ 	]*$", text)
    if len(sections) != 2:
        raise ValueError("Expected exactly one QTLD Execute Info section")
    execute = re.split(r"(?im)^\s*-+Summary-+[ 	]*$", sections[1], maxsplit=1)[0]
    for line in execute.splitlines():
        match = TIMING_LINE.fullmatch(line)
        if match:
            yield tuple(part.strip() for part in match.groups())


def qnn_text_events(path, requested, expected):
    text = path.read_text(encoding="utf-8-sig")
    sections = re.split(r"(?m)^\s*Execute Stats:[ \t]*$", text)
    if len(sections) != 2:
        raise ValueError("Expected a single per-execution QNN Execute Stats section; summary-only text cannot supply samples")
    blocks = QNN_EXECUTION_BLOCK.split(sections[1])
    block_ids = [int(value) for value in blocks[1::2]]
    if block_ids != list(range(1, expected + 1)):
        raise ValueError(f"Expected {expected} consecutive QNN Execute Stat blocks starting at 1, found {len(block_ids)}")

    for block_id, block in zip(block_ids, blocks[2::2]):
        seen = set()
        for line in block.splitlines():
            match = TIMING_LINE.fullmatch(line)
            if match:
                name, value, unit = (part.strip() for part in match.groups())
                key = name.casefold()
                if key in requested:
                    if key in seen:
                        raise ValueError(f"Execute Stat {block_id}: duplicate event {name}")
                    seen.add(key)
                    yield name, value, unit


def check_qnn_metadata(path, expected):
    # These are top-level fields in qnn-net-run execution_metadata.yaml.
    source = path.read_text(encoding="utf-8-sig")
    counts = re.findall(r"(?m)^inferences_completed:[ \t]*([0-9]+)[ \t]*$", source)
    if len(counts) != 1 or int(counts[0]) != expected:
        raise ValueError(f"Expected metadata inferences_completed={expected}; found {counts}")
    graphs = re.findall(r"(?m)^[ \t]*-[ \t]+graph_name:[ \t]*([^\r\n]+)$", source)
    if len(graphs) != 1:
        raise ValueError(f"Expected single-graph QNN metadata; found {len(graphs)} graphs")
    return graphs[0].strip()


def summarize(values, batch):
    ordered = sorted(values)
    mean = statistics.mean(values)

    def percentile(p):
        position = p * (len(ordered) - 1)
        low, high = math.floor(position), math.ceil(position)
        return ordered[low] + (ordered[high] - ordered[low]) * (position - low)

    return {
        "samples": len(values),
        "mean_ms": mean / 1000,
        "min_ms": ordered[0] / 1000,
        "max_ms": ordered[-1] / 1000,
        "std_ms": statistics.stdev(values) / 1000 if len(values) > 1 else None,
        **{f"p{p}_ms": percentile(p / 100) / 1000 for p in (50, 90, 95, 99)},
        "mean_ms_per_item_amortized": mean / 1000 / batch,
        "items_per_second_at_mean": batch * 1_000_000 / mean,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("profile", type=Path)
    parser.add_argument("--format", choices=("qnn-csv", "qnn-text", "qtld-text"), required=True)
    parser.add_argument("--warmup", type=int, required=True, help="Warmup events inside this file.")
    parser.add_argument("--runs", type=int, required=True)
    parser.add_argument("--batch", type=int, required=True)
    parser.add_argument("--metric", action="append", help="Exact event name. Repeat for multiple metrics.")
    parser.add_argument("--qnn-metadata", type=Path, help="QNN net-run execution_metadata.yaml from the same invocation.")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.warmup < 0 or args.runs < 1 or args.batch < 1:
        parser.error("warmup must be nonnegative and runs and batch must be positive")
    requested = {name.casefold(): name for name in (args.metric or DEFAULT_METRICS)}
    collected = {key: [] for key in requested}
    expected = args.warmup + args.runs
    try:
        graph = check_qnn_metadata(args.qnn_metadata, expected) if args.qnn_metadata else None
        if args.format == "qnn-text":
            events = qnn_text_events(args.profile, requested, expected)
        elif args.format == "qnn-csv":
            events = qnn_events(args.profile)
        else:
            events = qtld_events(args.profile)
        for event, raw_value, unit in events:
            key = event.casefold()
            if key in collected:
                time_us = float(raw_value) * TO_US[unit.casefold()]
                if not math.isfinite(time_us) or time_us <= 0:
                    raise ValueError(f"{event}: expected finite positive execution time")
                collected[key].append(time_us)

        parsed = {}
        missing = []
        for key, name in requested.items():
            values = collected[key]
            if not values:
                missing.append(name)
            elif len(values) != expected:
                raise ValueError(f"{name}: expected {expected} events, found {len(values)}")
            else:
                parsed[name] = summarize(values[args.warmup:], args.batch)
        if not parsed or (args.metric and missing):
            raise ValueError(f"Requested metrics unavailable: {', '.join(missing)}")
        report = {
            "profile": str(args.profile),
            "format": args.format,
            "warmup_events_dropped": args.warmup,
            "measured_runs": args.runs,
            "batch": args.batch,
            "percentile_method": "linear interpolation",
            "metrics": parsed,
            "missing_metrics": missing,
        }
        if args.qnn_metadata:
            report["qnn_metadata"] = str(args.qnn_metadata)
            report["graph_name"] = graph
        with args.out.open("x", encoding="utf-8") as destination:
            json.dump(report, destination, ensure_ascii=False, indent=2, allow_nan=False)
            destination.write("\n")
    except (KeyError, OSError, ValueError) as error:
        parser.exit(1, f"Profile summary failed: {error}\n")


if __name__ == "__main__":
    main()
