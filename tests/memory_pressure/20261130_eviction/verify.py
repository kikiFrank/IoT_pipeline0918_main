"""Recompute the 2026-11-30 observations from the small, local CSV extracts."""
import csv
from collections import Counter, defaultdict
from pathlib import Path
from statistics import median

FIXTURES = Path(__file__).resolve().parent / "fixtures"


def read(name):
    with (FIXTURES / name).open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


def check(ok, message):
    if not ok:
        raise ValueError(message)


def pipeline_pss():
    # The two boards used different supervisors. Do not count the standalone service.
    expected = {"57": ("20794", 4), "165": ("1069467", 1)}
    samples = defaultdict(list)
    for row in read("pss.csv"):
        samples[row["board"], int(row["ready_s"])].append(row)
    check(set(samples) == {(b, t) for b in expected for t in (30, 45, 60)}, "unexpected sample windows")
    results = {}
    for board, (parent, workers) in expected.items():
        totals = []
        for seconds in (30, 45, 60):
            rows = samples[board, seconds]
            selected = [r for r in rows if r["ppid"] == parent and r["role"] in ("cnn", "scene")]
            check(Counter(r["role"] for r in selected) == {"cnn": 1, "scene": workers},
                  f"{board} +{seconds}s: missing or extra workers")
            check(len({r["pid"] for r in selected}) == len(selected), "duplicate PID")
            totals.append(sum(int(r["pss_kib"]) for r in selected))
        results[board] = median(totals)
        print(f"{board}: {totals} KiB, median {results[board] / 2**20:.4f} GiB")
    check(results == {"57": 4168966, "165": 2354524}, "historical median changed")
    diff = results["57"] - results["165"]
    print(f"Cross-board difference: {diff / 2**20:.4f} GiB ({diff / results['57']:.2%})")


def memory_windows():
    rows = read("pressure.csv")
    by_time = {r["time"]: r for r in rows}
    check(len(by_time) == len(rows), "ambiguous board timestamps")
    for start, end, pid, switch in [
        ("19:53:20", "19:53:29", "3063", False),
        ("20:12:46", "20:13:11", "3100", True),
        ("20:18:01", "20:19:01", "3100", True),
        ("20:21:20", "20:23:34", "3100", False),
        ("20:36:20", "20:36:27", "3100", False),
    ]:
        window = [r for r in rows if start <= r["time"] <= end]
        check(all(r["dm_pid"] == pid for r in window), "Data Manager PID changed")
        if switch:
            paths = [int(r["ai_paths"]) for r in window if r["ai_paths"]]
            check(paths[0] == paths[-1] == 12 and 0 in paths, "incomplete WHEP transition")
        delta = int(by_time[end]["dm_anon_kib"]) - int(by_time[start]["dm_anon_kib"])
        print(f"{start}..{end} Data Manager RssAnon {delta/1024:+.1f} MiB")
    for pid, when in (("3063", "19:53:25"), ("3100", "20:36:27")):
        low = min((r for r in rows if r["dm_pid"] == pid), key=lambda r: int(r["available_kib"]))
        check(low["time"] == when, "unexpected minimum in the extract")
        print(f"{when} sampled MemAvailable {int(low['available_kib'])/1024:.1f} MiB")
    check(by_time["20:36:27"]["oom_kill"] == "0", "check pre-disconnect counter")


if __name__ == "__main__":
    pipeline_pss()
    memory_windows()
