#!/usr/bin/env python3
"""Compare full-set classification or COCO bbox accuracy with configured adapters."""
from __future__ import annotations

import argparse
import contextlib
import io
import json
import math
import sys
from collections import Counter
from decimal import Decimal
from pathlib import Path


def load_json(path):
    with Path(path).open(encoding="utf-8-sig") as source:
        return json.load(source)


def index_rows(rows, label):
    indexed = {}
    for row in rows:
        sample_id = row["id"]
        if type(sample_id) not in (int, str) or sample_id == "" or sample_id in indexed:
            raise ValueError(f"{label}: invalid or duplicate sample ID {sample_id!r}")
        indexed[sample_id] = row
    return indexed


def checked_array(value, spec):
    import numpy as np

    array = np.asarray(value)
    dtype = np.dtype(spec["dtype"])
    shape = tuple(spec["shape"])
    if array.shape != shape or array.dtype != dtype or not np.isfinite(array).all():
        raise ValueError(f"{spec['name']}: expected finite {dtype} {shape}, got {array.dtype} {array.shape}")
    if "encoding" in spec:
        scale = float(spec["encoding"]["scale"])
        zero_point = spec["encoding"]["zero_point"]
        if dtype.kind not in "iu" or not math.isfinite(scale) or scale <= 0:
            raise ValueError(f"{spec['name']}: invalid affine encoding")
        if type(zero_point) is not int or not np.iinfo(dtype).min <= zero_point <= np.iinfo(dtype).max:
            raise ValueError(f"{spec['name']}: invalid zero_point")
        array = (array.astype(np.float64) - zero_point) * scale
        if not np.isfinite(array).all():
            raise ValueError(f"{spec['name']}: nonfinite dequantized values")
    return array


def raw_outputs(stage, directory, sample):
    import numpy as np

    result_index = sample["result_index"]
    if type(result_index) is not int or result_index < 0:
        raise ValueError("Invalid result_index")
    result_dir = directory / f"Result_{result_index}"
    outputs = {}
    for key, spec in stage["outputs"].items():
        raw_name = spec["file"]
        if Path(raw_name).name != raw_name:
            raise ValueError(f"Expected a RAW filename: {raw_name}")
        path = result_dir / raw_name
        dtype = np.dtype(spec["dtype"])
        expected = math.prod(spec["shape"]) * dtype.itemsize
        actual = path.stat().st_size
        if expected != actual:
            raise ValueError(f"{path.name}: expected {expected} bytes, found {actual}")
        outputs[key] = checked_array(np.fromfile(path, dtype=dtype).reshape(spec["shape"]), spec)
    return outputs


def onnx_reader(stage, path, input_root):
    import numpy as np
    import onnxruntime as ort

    try:
        session = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])
    except Exception as error:
        raise RuntimeError(f"ONNX session creation failed: {error}") from error
    actual_inputs = {item.name for item in session.get_inputs()}
    if actual_inputs != set(stage["inputs"]):
        raise ValueError(f"ONNX input names: expected {stage['inputs']}, found {sorted(actual_inputs)}")
    specs = stage["outputs"]
    names = [spec["name"] for spec in specs.values()]
    if set(names) - {item.name for item in session.get_outputs()}:
        raise ValueError("Configured ONNX outputs do not match the model")

    def run(sample):
        paths = sample["onnx_inputs"]
        if set(paths) != actual_inputs:
            raise ValueError("Prepared inputs do not match the ONNX input names")
        feed = {name: np.load(input_root / filename, allow_pickle=False) for name, filename in paths.items()}
        try:
            outputs = session.run(names, feed)
        except Exception as error:
            raise RuntimeError(f"ONNX execution failed: {error}") from error
        return {key: checked_array(array, specs[key]) for key, array in zip(specs, outputs)}

    return run


def nms(boxes, scores, threshold):
    import numpy as np

    order = np.argsort(-scores, kind="stable")
    area = (boxes[:, 2] - boxes[:, 0]) * (boxes[:, 3] - boxes[:, 1])
    while order.size:
        index = order[0]
        yield index
        others = order[1:]
        size = np.maximum(
            np.minimum(boxes[index, 2:], boxes[others, 2:])
            - np.maximum(boxes[index, :2], boxes[others, :2]),
            0,
        )
        intersection = size[:, 0] * size[:, 1]
        iou = intersection / (area[index] + area[others] - intersection)
        order = others[iou <= threshold]


def split_xyxy_scores(sample, outputs, decoder):
    import numpy as np

    boxes = outputs["boxes"].reshape(-1, 4).astype(np.float64)
    category_ids = decoder["category_ids"]
    scores = outputs["scores"]
    if decoder["score_layout"] == "CN":
        scores = scores.reshape(len(category_ids), -1).T
    elif decoder["score_layout"] == "NC":
        scores = scores.reshape(-1, len(category_ids))
    else:
        raise ValueError("score_layout must be CN or NC")
    if len(scores) != len(boxes):
        raise ValueError("Box and score counts do not match")
    min_score = float(decoder["score_threshold"])
    nms_iou = float(decoder["nms_threshold"])
    top_k = int(decoder["nms_top_k"])
    keep = int(decoder["keep_top_k"])
    width, height = int(sample["width"]), int(sample["height"])
    if not 0 <= nms_iou <= 1 or not math.isfinite(min_score) or min(top_k, keep, width, height) <= 0:
        raise ValueError("Invalid NMS configuration or image dimensions")
    valid = (boxes[:, 2:] > boxes[:, :2]).all(axis=1)
    boxes, scores = boxes[valid], scores[valid]
    detections = []
    for class_index, category_id in enumerate(category_ids):
        column = scores[:, class_index].astype(np.float64)
        selected = np.flatnonzero(column >= min_score)
        selected = selected[np.argsort(-column[selected], kind="stable")[:top_k]]
        for local_index in nms(boxes[selected], column[selected], nms_iou):
            index = selected[local_index]
            x1, y1, x2, y2 = np.clip(boxes[index], 0, [width, height, width, height])
            if x2 > x1 and y2 > y1:
                detections.append({
                    "image_id": sample["image_id"], "category_id": category_id,
                    "bbox": [x1, y1, x2 - x1, y2 - y1], "score": column[index],
                })
    return sorted(detections, key=lambda item: -item["score"])[:keep]


def decode(sample, outputs, config):
    decoder = config["decoder"]
    if config["task"] == "classification" and decoder["type"] == "logits":
        scores = outputs["logits"].reshape(-1)
        labels = config["class_labels"]
        if scores.size != len(labels):
            raise ValueError("Logit size does not match class_labels")
        return {"prediction": labels[int(scores.argmax())]}
    if config["task"] == "coco-bbox" and decoder["type"] == "split-xyxy-scores":
        return {"detections": split_xyxy_scores(sample, outputs, decoder)}
    raise ValueError("No built-in decoder for this output contract. Supply validated records.")


def make_records(stage, manifest, config, root):
    source = stage["source"]
    if source == "records":
        return index_rows(load_json(root / stage["path"]), "prediction records")

    path = root / stage["path"]
    if source == "onnx":
        read_outputs = onnx_reader(stage, path, root / stage["input_root"])
    elif source == "qnn-raw":
        indices = {sample["result_index"] for sample in manifest.values()}
        if len(indices) != len(manifest):
            raise ValueError("QNN RAW requires unique result_index values")
        def read_outputs(sample):
            return raw_outputs(stage, path, sample)
    else:
        raise ValueError(f"Unknown source {source}")

    records = {}
    for sample_id, sample in manifest.items():
        try:
            decoded = decode(sample, read_outputs(sample), config)
            records[sample_id] = {"id": sample_id, "status": "ok", **decoded}
        except (KeyError, OSError, RuntimeError, TypeError, ValueError) as error:
            records[sample_id] = {"id": sample_id, "status": "error", "error": str(error)}
    return records


def compute_classification(manifest, records, labels):
    support = Counter()
    correct = Counter()
    for sample_id, item in manifest.items():
        label = item["label"]
        prediction = records[sample_id]["prediction"]
        if label not in labels or prediction not in labels:
            raise ValueError(f"{sample_id!r}: label or prediction outside configured class_labels")
        support[label] += 1
        correct[label] += int(label == prediction)
    return {
        "top1": sum(correct.values()) / len(manifest),
        "balanced_accuracy": sum(correct[label] / count for label, count in support.items()) / len(support),
        "per_class": [
            {"label": label, "support": support[label], "recall": correct[label] / support[label] if support[label] else None}
            for label in labels
        ],
    }


def compute_coco(manifest, records, args):
    from pycocotools.coco import COCO
    from pycocotools.cocoeval import COCOeval

    detections = []
    category_ids = args["category_ids"]
    if not category_ids or any(type(key) is not int for key in category_ids) or len(category_ids) != len(set(category_ids)):
        raise ValueError("COCO category_ids must be nonempty, distinct integers")
    image_ids = {row["image_id"] for row in manifest.values()}
    if len(image_ids) != len(manifest) or any(type(key) is not int for key in image_ids):
        raise ValueError("COCO manifest requires distinct integer image_id values")
    for sample_id, row in manifest.items():
        predictions = records[sample_id]["detections"]
        if not isinstance(predictions, list):
            raise ValueError(f"{sample_id!r}: detections must be a list")
        for detection in predictions:
            if (detection["image_id"] != row["image_id"] or detection["category_id"] not in category_ids
                    or len(detection["bbox"]) != 4 or any(not math.isfinite(x) for x in detection["bbox"])
                    or min(detection["bbox"][2:]) <= 0 or not math.isfinite(detection["score"])):
                raise ValueError(f"{sample_id!r}: invalid COCO detection")
            detections.append(detection)
    with contextlib.redirect_stdout(io.StringIO()):
        gt = COCO(str(args["annotations"]))
        if image_ids - gt.imgs.keys() or set(category_ids) - gt.cats.keys():
            raise ValueError("COCO annotations do not cover selected image or category IDs")
        if detections:
            dt = gt.loadRes(detections)
        else:
            dt = COCO()
            dt.dataset = {"images": list(gt.imgs.values()), "categories": list(gt.cats.values()), "annotations": []}
            dt.createIndex()
        evaluator = COCOeval(gt, dt, "bbox")
        evaluator.params.imgIds = sorted(image_ids)
        evaluator.params.catIds = category_ids
        evaluator.evaluate()
        evaluator.accumulate()
        evaluator.summarize()

    def average(values):
        valid = values[values >= 0]
        return float(valid.mean()) if valid.size else None

    precision = evaluator.eval["precision"]
    return {
        "map50": float(evaluator.stats[1]) if evaluator.stats[1] >= 0 else None,
        "map50_95": float(evaluator.stats[0]) if evaluator.stats[0] >= 0 else None,
        "detections": len(detections),
        "per_class": [
            {"category_id": int(category), "map50": average(precision[0, :, idx, 0, -1]),
             "map50_95": average(precision[:, :, idx, 0, -1])}
            for idx, category in enumerate(evaluator.params.catIds)
        ],
    }


def score_stage(stage, manifest, config, root, records_path):
    records = make_records(stage, manifest, config, root)
    if records_path is not None:
        payload = json.dumps(list(records.values()), ensure_ascii=False, allow_nan=False)
        with records_path.open("x", encoding="utf-8") as destination:
            destination.write(payload + "\n")
    errors = [{"id": key, "error": "unexpected prediction"} for key in records.keys() - manifest.keys()]
    succeeded = 0
    for sample_id in manifest:
        row = records.get(sample_id)
        if row is None or row["status"] != "ok":
            errors.append({"id": sample_id, "error": "missing prediction" if row is None else row.get("error", row["status"])})
        else:
            succeeded += 1
    result = {"expected": len(manifest), "successful_records": succeeded, "errors": errors, "metrics": None}
    if errors:
        return result
    try:
        if config["task"] == "classification":
            labels = config["class_labels"]
            if not labels or len(set(labels)) != len(labels):
                raise ValueError("Expected distinct class_labels")
            result["metrics"] = compute_classification(manifest, records, labels)
        else:
            args = config["coco"].copy()
            args["annotations"] = root / args["annotations"]
            result["metrics"] = compute_coco(manifest, records, args)
    except (KeyError, OSError, TypeError, ValueError) as error:
        result["errors"].append({"error": str(error)})
    return result


def evaluate(config, root, records_dir=None):
    manifest = index_rows(load_json(root / config["manifest"]), "manifest")
    if not manifest:
        raise ValueError("Manifest is empty")
    trigger_metrics = {"classification": ("top1", "balanced_accuracy"), "coco-bbox": ("map50",)}
    keys = trigger_metrics[config["task"]]
    report = {"task": config["task"], "samples": len(manifest)}
    for name in ("baseline", "candidate"):
        try:
            records_path = records_dir / f"{name}.json" if records_dir else None
            report[name] = score_stage(config[name], manifest, config, root, records_path)
        except (KeyError, OSError, RuntimeError, TypeError, ValueError) as error:
            report[name] = {"expected": len(manifest), "successful_records": 0,
                            "errors": [{"error": str(error)}], "metrics": None}
    baseline = report["baseline"]["metrics"]
    candidate = report["candidate"]["metrics"]
    report["status"] = "incomplete"
    report["repair_required"] = None
    if baseline and candidate and all(baseline[key] is not None and candidate[key] is not None for key in keys):
        report["status"] = "scored"
        drops = {key: (Decimal(str(baseline[key])) - Decimal(str(candidate[key]))) * 100 for key in keys}
        report["absolute_drop_pp"] = {key: float(drop) for key, drop in drops.items()}
        report["repair_required"] = any(drop > 20 and not math.isclose(float(drop), 20, rel_tol=0, abs_tol=1e-12)
                                        for drop in drops.values())
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("config", type=Path)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--records-dir", type=Path, help="New directory for per-sample baseline and candidate records.")
    args = parser.parse_args()
    try:
        config = load_json(args.config)
        if args.out.exists():
            raise FileExistsError(args.out)
        if args.records_dir:
            args.records_dir.mkdir(parents=True)
        report = evaluate(config, args.config.resolve().parent, args.records_dir)
        payload = json.dumps(report, indent=2, ensure_ascii=False, allow_nan=False)
        with args.out.open("x", encoding="utf-8") as destination:
            destination.write(payload + "\n")
    except (KeyError, OSError, RuntimeError, TypeError, ValueError, ImportError) as error:
        parser.exit(1, f"Evaluation failed: {error}\n")
    print(f"{report['status']}: {args.out}")
    return 0 if report["status"] == "scored" else 2


if __name__ == "__main__":
    sys.exit(main())
