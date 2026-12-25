"""Fit a three-output ridge model on reviewed OSNet bodies, including negatives.

Input NPZ: x[N,512] normalized embeddings, y[N] 0=other 1=H 2=K 3=T,
camera[N] source camera for held-out checks. No face vectors or IDs from
the online allocator are training labels. Keep calibration data off git.
"""
import argparse
import numpy as np


def fit(x, y, penalty=0.3):
    mean = x.mean(axis=0)
    z = x - mean
    targets = np.eye(4)[y, 1:]
    bias = targets.mean(axis=0)
    w = z.T @ np.linalg.solve(z @ z.T + np.eye(len(z)) * penalty, targets - bias)
    return np.vstack((w, bias - mean @ w)).T


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data")
    parser.add_argument("output")
    args = parser.parse_args()
    with np.load(args.data, allow_pickle=False) as data:
        x, y, camera = data["x"].astype(float), data["y"], data["camera"]
    if (x.shape != (len(y), 512) or camera.shape != y.shape or y.ndim != 1 or
            y.dtype.kind not in "iu" or set(y) != {0, 1, 2, 3} or
            not np.allclose(np.linalg.norm(x, axis=1), 1, atol=.001)):
        raise ValueError("Expected normalized OSNet features and four label classes")
    # Single-image cross-validation only. Evaluate the online temporal policy
    # separately on independently reviewed tracks, including missing detections.
    if len(np.unique(camera)) > 1:
        scores = np.empty((len(y), 3))
        for cam in np.unique(camera):
            test = camera == cam
            w = fit(x[~test], y[~test])
            scores[test] = x[test] @ w[:, :-1].T + w[:, -1]
        top = scores.max(axis=1)
        second = np.maximum(0, np.sort(scores, axis=1)[:, -2])
        pred = np.where((top >= .45) & (top - second >= .15), scores.argmax(axis=1) + 1, 0)
        print("Held-out camera confusion matrix, true rows x predicted columns, other/H/K/T")
        print(np.bincount(4 * y + pred, minlength=16).reshape(4, 4))
    np.savetxt(args.output, fit(x, y), fmt="%.9g")


if __name__ == "__main__":
    main()
