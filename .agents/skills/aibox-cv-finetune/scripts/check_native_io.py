"""Compare a QAIRT unified context report with the planned native tensor interface."""

import argparse
import hashlib
import json
import math
from pathlib import Path


# Only these local decoders have a built-in runtime check. Verify other modules separately.
YOLOX = {
    "yolox-ppe-gesture1121": (8400, 9),
    "yolox-ppe-head1210": (8400, 10),
    "yolox-light1121": (8400, 9),
    "yolox-s-tracker-mot17": (13566, 6),
}


def check_plan(contract):
    prep = contract["preprocess"]
    if prep["resize"] == "letterbox" and prep.get("image_disposition") != "centre":
        raise ValueError("Letterbox requires centre alignment")
    post = contract["postprocess"]
    module = post["module"]
    if module not in YOLOX:
        raise ValueError(f"{module}: review Caps and Process manually, no built-in runtime check")
    rows, columns = YOLOX[module]
    allowed = {"FLOAT32"} if rows == 13566 else {"FLOAT32", "UINT16"}
    if len(contract["labels"]) != columns - 5:
        raise ValueError("Label count incompatible with decoder")
    (output,) = post["runtime_outputs"]
    (native,) = contract["native_outputs"]
    (onnx,) = contract["onnx"]["outputs"]
    shape = [1, rows, columns]
    if any(t["name"] != "output" for t in (output, native, onnx)) or any(
        dims != shape for dims in (onnx["shape"], native["dimensions"], output["dimensions"])
    ):
        raise ValueError("Expected a single output named output with dimensions " + str(shape))
    if not output["accepted_types"] or not set(output["accepted_types"]) <= allowed:
        raise ValueError(f"{module}: invalid runtime dtype list")
    if onnx["dtype"] != "float32" or native["dataType"] not in {
        "QNN_DATATYPE_FLOAT_32", "QNN_DATATYPE_UFIXED_POINT_16"
    }:
        raise ValueError("Unsupported ONNX or native output dtype for this workflow")
    if native["dataType"] == "QNN_DATATYPE_FLOAT_32" and "FLOAT32" not in output["accepted_types"]:
        raise ValueError("Native FLOAT32 cannot feed the selected runtime types")
    if native["dataType"] != "QNN_DATATYPE_FLOAT_32" and "UINT16" not in output["accepted_types"]:
        print("Requires verified qtimlqnn dequantization to FLOAT32.")


def check_runtime(contract, graph, observation):
    post = contract["postprocess"]
    if observation["module"] != post["module"]:
        raise ValueError("Unexpected running module")
    (tensor,) = observation["outputs"]
    (expected,) = post["runtime_outputs"]
    dtype = tensor["dtype"]
    if dtype not in expected["accepted_types"] or tensor["dimensions"] != expected["dimensions"]:
        raise ValueError("Runtime dtype or shape incompatible with decoder")
    if tensor["name"] != "output" and not (tensor["name"] == "unknown" and dtype == "FLOAT32"):
        raise ValueError("Unexpected runtime tensor name")
    if tensor["nbytes"] != math.prod(tensor["dimensions"]) * {"FLOAT32": 4, "UINT16": 2}[dtype]:
        raise ValueError("Unexpected packed tensor byte count")
    if dtype == "UINT16":
        native = graph["graphOutputs"][0]
        if native["dataType"] != "QNN_DATATYPE_UFIXED_POINT_16":
            raise ValueError("Unexpected conversion to UINT16")
        enc = native["quantizeParams"]["scaleOffset"]
        if tensor["qoffset"] != enc["offset"] or not math.isclose(tensor["qscale"], enc["scale"], rel_tol=1e-6):
            raise ValueError("Runtime quantization metadata differs from BIN")


def check_tensor(expected, actual, label):
    for key in ("name", "dimensions", "dataType"):
        if actual[key] != expected[key]:
            raise ValueError(f"{label}.{key}: expected {expected[key]}, got {actual[key]}")

    target = expected.get("scaleOffset")
    if "FIXED_POINT" not in actual["dataType"] and target is None:
        return
    params = actual["quantizeParams"]
    if params["quantizationEncoding"] != "QNN_QUANTIZATION_ENCODING_SCALE_OFFSET":
        raise ValueError(f"{label}: only per-tensor scale/offset is supported, review encoding")
    observed = params["scaleOffset"]
    scale = observed["scale"]
    if not math.isfinite(scale) or scale <= 0 or not isinstance(observed["offset"], int):
        raise ValueError(f"{label}: invalid scale/offset {observed}")
    if target is not None:
        if observed["offset"] != target["offset"] or not math.isclose(
            scale, target["scale"], rel_tol=1e-6
        ):
            raise ValueError(f"{label}: expected {target}, got {observed}")
    print(f"{label} {actual['name']}: {observed}")


def check(contract, report):
    graphs = [g for g in report["graphs"] if g["graphName"] == contract["graph"]]
    if len(graphs) != 1:
        raise ValueError(f"Expected exactly one graph named {contract['graph']}")
    for key, field in (("native_inputs", "graphInputs"), ("native_outputs", "graphOutputs")):
        expected = contract[key]
        actual = graphs[0][field]
        if not expected or len(actual) != len(expected):
            raise ValueError(f"{field}: expected {len(expected)} tensors, got {len(actual)}")
        for index, (target, tensor) in enumerate(zip(expected, actual)):
            check_tensor(target, tensor, f"{field}[{index}]")
    return graphs[0]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("contract", type=Path)
    parser.add_argument("context_info", type=Path, nargs="?")
    parser.add_argument("--plan-only", action="store_true", help="Check planned YOLOX interface before training")
    parser.add_argument("--runtime", type=Path, help="Observed YOLOX decoder input JSON")
    parser.add_argument("--bin", type=Path, help="Also compare the BIN with contract.bin_sha256")
    args = parser.parse_args()
    if args.plan_only and (args.context_info or args.runtime or args.bin):
        parser.error("--plan-only accepts only the contract")
    if not args.plan_only and not args.context_info:
        parser.error("Provide context_info or --plan-only")
    try:
        contract = json.loads(args.contract.read_text(encoding="utf-8-sig"))
        if args.plan_only or args.runtime or contract.get("postprocess", {}).get("module") in YOLOX:
            check_plan(contract)
        if args.plan_only:
            print("YOLOX interface plan matched. Actual BIN and runtime still pending.")
            return
        report = json.loads(args.context_info.read_text(encoding="utf-8-sig"))
        if args.bin:
            digest = hashlib.sha256()
            with args.bin.open("rb") as stream:
                for block in iter(lambda: stream.read(1024 * 1024), b""):
                    digest.update(block)
            if digest.hexdigest() != contract["bin_sha256"].lower():
                raise ValueError("BIN SHA-256 mismatch")
        graph = check(contract, report)
        if args.runtime:
            check_runtime(contract, graph, json.loads(args.runtime.read_text(encoding="utf-8-sig")))
            print("Native and reported decoder fields matched. Verify values, geometry and DMA sharing separately.")
            return
    except (OSError, ValueError, KeyError, TypeError, AttributeError) as error:
        parser.exit(1, f"I/O check failed: {error}\n")
    print("Native I/O fields matched. Runtime caps, accuracy and DMA sharing require separate checks.")


if __name__ == "__main__":
    main()
