"""Evaluate identity decisions for pairs of short tracks, not Rank-1 retrieval."""
import argparse
from collections import Counter, defaultdict
import csv
import hashlib
import json
from pathlib import Path
import subprocess

import numpy as np


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("dataset", type=Path)
    parser.add_argument("binary", type=Path)
    args = parser.parse_args()
    qnn = args.dataset / "qairt246_w8a16"
    model = qnn / "osnet_w8a16_qcs9075_nhwc.bin"
    assert hashlib.sha256(model.read_bytes()).hexdigest() == "d6620fcf33d4bcbc67b18045fe0b1ecb6e11d31b72da2a056dbd95116d191f8b"
    samples = np.load(qnn / "board_final/bin_embeddings.npy", allow_pickle=False)
    groups = defaultdict(dict)
    with (args.dataset / "test_datasets/manifest.csv").open(encoding="utf-8") as stream:
        for i, row in enumerate(csv.DictReader(stream)):
            assert int(row["index"]) == i
            if row["role"] == "gallery":
                key = tuple(int(row[k]) for k in ("pid", "camera", "sequence"))
                groups[key].setdefault(int(row["frame"]), i)
    assert samples.shape == (i+1, 512) and np.isfinite(samples).all()
    pairs = {k: [v[f] for f in sorted(v)] for k, v in sorted(groups.items()) if len(v) >= 2}
    tests = defaultdict(list)
    keys = list(pairs)
    for index, (key, rows) in enumerate(pairs.items()):
        pid, cam, seq = key
        a = rows[:2]
        tests["same_frames"].append(a + a)
        if len(rows) >= 3:
            tests["same_frames_first_three"].append(rows[:3] + rows[:3])
            tests["same_frames_first_two_control"].append(a + a)
        if len(rows) >= 4:
            tests["same_camera_other_frames"].append(a + rows[-2:])
        cross = next((other for other in keys if other[0] == pid and other[1] != cam), None)
        if cross:
            tests["different_camera_same_pid"].append(a + pairs[cross][:2])
        other = next(k for k in keys[index+1:] + keys[:index] if k[0] != pid and k[1] == cam)
        tests["same_camera_different_pid"].append(a + pairs[other][:2])
    for kind, cases in tests.items():
        data = samples[cases].astype("<f4")
        if data.shape[1] == 4:
            data = np.insert(data, [2, 4], 0., axis=1)  # zero vectors are rejected
        output = subprocess.run([str(args.binary.resolve())], input=data.tobytes(),
                                stdout=subprocess.PIPE, check=True).stdout.decode().splitlines()
        assert len(output) == len(cases)
        print(json.dumps({"case": kind, "total": len(output), **Counter(output)}, sort_keys=True))


if __name__ == "__main__":
    main()
