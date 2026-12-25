"""Compare deployed SigLIP2 preprocessing and embeddings with a QNN reference set."""
import argparse
import array
import json
import math
from pathlib import Path
import struct
import subprocess


SOURCE = Path(__file__).resolve().parents[2]
parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("reference_dataset", type=Path)
parser.add_argument("--build-dir", type=Path, default=SOURCE / "build-review-siglip")
parser.add_argument("--output-dir", type=Path, default=SOURCE / "output/siglip_worker/preprocess_test")
parser.add_argument("--htp-device-id", type=int, choices=(0, 1),
                    default=int(Path("/dev/fastrpc-cdsp1").exists()))
args = parser.parse_args()
DATASET = args.reference_dataset
OUT = args.output_dir
OUT.mkdir(parents=True, exist_ok=True)
PROBE = args.build_dir / "siglip_preprocess_probe"
CONFIG = SOURCE / "config_snapshots/siglip_worker/worker.txt"


def run(command):
    result = subprocess.run(command, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                            timeout=40)
    if result.returncode:
        raise RuntimeError(f"command failed {command}: {result.stderr[-1200:]!r}")
    return result.stdout


def expected_rgb(path):
    values = array.array("f")
    with path.open("rb") as stream:
        values.fromfile(stream, 224 * 224 * 3)
    return bytes(max(0, min(255, round(float(value) * 255))) for value in values)


with (DATASET / "data/manifest.jsonl").open(encoding="utf-8") as manifest:
    rows = [json.loads(line) for _, line in zip(range(5), manifest)]
if len(rows) != 5:
    raise RuntimeError("reference set must contain at least five images")
results = []
for row in rows:
    index = row["index"]
    pixels = OUT / f"{index}.rgb"
    output = OUT / f"{index}.f64"
    tensor = OUT / f"{index}.u16"
    run([str(PROBE), str(DATASET / row["image_path"]), str(pixels),
         str(tensor), str(output), str(CONFIG), str(args.htp_device_id)])
    rgb = pixels.read_bytes()
    reference_rgb = expected_rgb(DATASET / row["image_raw"])
    if len(rgb) != len(reference_rgb):
        raise RuntimeError(f"RGB byte length differs at {index}")
    errors = [abs(a - b) for a, b in zip(rgb, reference_rgb)]
    maximum = max(errors)
    mean = sum(errors) / len(errors)
    if maximum > 1 or mean > 0.02:
        raise RuntimeError(f"preprocess differs at {index}: max={maximum} mean={mean}")
    native = array.array("H")
    native.frombytes(tensor.read_bytes())
    if len(native) < len(rgb):
        raise RuntimeError("native tensor too short")
    # The DMA allocation includes trailing alignment bytes; logical NHWC data is packed.
    quant_error = max(abs(q - pixel * 257) for q, pixel in zip(native, rgb))
    if quant_error > 257:
        raise RuntimeError(f"native U16 quantization mismatch at {index}: {quant_error}")
    embedding = struct.unpack("<768d", output.read_bytes())
    reference_path = DATASET / f"results/board_001/image/Result_{index}/image_embeds.raw"
    reference = struct.unpack("<768f", reference_path.read_bytes())
    norm = math.hypot(*reference) * math.hypot(*embedding)
    if not math.isfinite(norm) or norm == 0:
        raise RuntimeError(f"invalid embedding norm at {index}")
    cosine = math.fsum(a * b for a, b in zip(embedding, reference)) / norm
    if not math.isfinite(cosine) or cosine < 0.995:
        raise RuntimeError(f"embedding cosine below 0.995 at {index}: {cosine}")
    results.append({"index": index, "max_channel_error": maximum,
                    "mean_channel_error": mean, "native_u16_max_error": quant_error,
                    "cosine": cosine})
print(json.dumps({"status": "PASS", "results": results}, indent=2))
