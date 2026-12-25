#!/usr/bin/env python3
"""Write paired ONNX .npy and QNN float RAW inputs from a verified resize contract."""
import argparse
import json
import math
from pathlib import Path

import cv2
import numpy as np


def prepare(config, samples, image_root, output):
    width, height = config["size_wh"]
    image_name = config["image_input"]
    scale_name = config.get("scale_factor_input")
    names = [image_name] + ([scale_name] if scale_name else [])
    if len(set(names)) != len(names) or any(not name or any(c.isspace() for c in name) or ":=" in name for name in names):
        raise ValueError("Invalid or duplicate input tensor names")
    if width <= 0 or height <= 0 or config["color"] not in {"RGB", "BGR"}:
        raise ValueError("Invalid image size or color order")
    interpolation = {"linear": cv2.INTER_LINEAR, "area": cv2.INTER_AREA,
                     "nearest": cv2.INTER_NEAREST, "cubic": cv2.INTER_CUBIC}[config["interpolation"]]
    mean = np.asarray(config["mean"], dtype=np.float32)
    std = np.asarray(config["std"], dtype=np.float32)
    divisor = np.float32(config["pixel_divisor"])
    if (mean.shape != (3,) or std.shape != (3,) or not np.isfinite(mean).all()
            or not np.isfinite(std).all() or (std <= 0).any() or not math.isfinite(divisor) or divisor <= 0):
        raise ValueError("Invalid mean, standard deviation, or pixel divisor")
    layouts = {config["onnx_layout"], config["qnn_layout"]}
    if layouts - {"NCHW", "NHWC"}:
        raise ValueError("Image layout must be NCHW or NHWC")
    letterbox = config["resize"] == "letterbox"
    if letterbox:
        if config.get("image_disposition") != "centre":
            raise ValueError("Letterbox requires image_disposition=centre")
        pad = config["pad_value"]
        if type(pad) is not int or not 0 <= pad <= 255:
            raise ValueError("Expected an integer pad_value in [0, 255]")
    elif config["resize"] != "stretch":
        raise ValueError("Unsupported resize mode")
    if not samples or len({row["id"] for row in samples}) != len(samples):
        raise ValueError("Expected a nonempty sample list with unique IDs")
    if any(character.isspace() for character in str(output)):
        raise ValueError("Use an output path without whitespace for the QNN input list")
    output.mkdir(parents=True)
    manifest = []
    lines = []
    for index, sample in enumerate(samples):
        path = image_root / sample["file"]
        bgr = cv2.imdecode(np.fromfile(path, dtype=np.uint8), cv2.IMREAD_COLOR)
        if bgr is None:
            raise ValueError(f"Cannot decode {path}")
        original_height, original_width = bgr.shape[:2]
        for key, size in (("width", original_width), ("height", original_height)):
            if key in sample and sample[key] != size:
                raise ValueError(f"{path}: manifest {key} differs from decoded image")
        pixels = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB) if config["color"] == "RGB" else bgr
        rw, rh = width, height
        geometry = {}
        if letterbox:
            ratio = min(width / original_width, height / original_height)
            rw, rh = max(1, round(original_width * ratio)), max(1, round(original_height * ratio))
            left, top = (width - rw) // 2, (height - rh) // 2
            geometry["pad_ltrb"] = [left, top, width - rw - left, height - rh - top]
        image = cv2.resize(pixels, (rw, rh), interpolation=interpolation)
        if letterbox:
            canvas = np.full((height, width, 3), pad, dtype=np.uint8)
            canvas[top:top + rh, left:left + rw] = image
            image = canvas
        image = (image.astype(np.float32) / divisor - mean) / std
        if not np.isfinite(image).all():
            raise ValueError(f"{path}: preprocessing produced nonfinite values")
        batch = {"NCHW": image.transpose(2, 0, 1)[None], "NHWC": image[None]}
        tensors = [(image_name, batch[config["onnx_layout"]], batch[config["qnn_layout"]])]
        scale_yx = [rh / original_height, rw / original_width]
        if scale_name:
            scale = np.array([scale_yx], dtype=np.float32)
            tensors.append((scale_name, scale, scale))
        feeds = {}
        tokens = []
        for slot, (name, onnx_tensor, qnn_tensor) in enumerate(tensors):
            prefix = f"{index:06d}_{slot}"
            np.save(output / f"{prefix}.npy", np.ascontiguousarray(onnx_tensor))
            raw = output / f"{prefix}.raw"
            np.ascontiguousarray(qnn_tensor, dtype="<f4").tofile(raw)
            feeds[name] = f"{prefix}.npy"
            tokens.append(f"{name}:={raw}")
        manifest.append({**sample, "result_index": index, "width": original_width, "height": original_height,
                         **geometry, "scale_yx": scale_yx, "onnx_inputs": feeds})
        lines.append(" ".join(tokens))
    (output / "manifest.json").write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    (output / "input_list.txt").write_text("\n".join(lines) + "\n", encoding="utf-8", newline="\n")


def load(path):
    with path.open(encoding="utf-8-sig") as source:
        return json.load(source)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("config", type=Path)
    parser.add_argument("samples", type=Path)
    parser.add_argument("--images", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    try:
        config = load(args.config)
        prepare(config.get("preprocess", config), load(args.samples), args.images, args.out.resolve())
    except (cv2.error, KeyError, OSError, TypeError, ValueError) as error:
        parser.exit(1, f"Input preparation failed: {error}\n")


if __name__ == "__main__":
    main()
