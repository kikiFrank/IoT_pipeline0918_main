#!/usr/bin/env python3
"""Report ONNX graph evidence and validate explicit conversion shapes."""
import argparse
import json
from collections import Counter
from pathlib import Path

import onnx
from onnx.external_data_helper import ExternalDataInfo, uses_external_data


def tensor_record(value):
    if not value.type.HasField("tensor_type"):
        return {"name": value.name, "onnx_type": value.type.WhichOneof("value")}
    info = value.type.tensor_type
    dims = []
    if info.HasField("shape"):
        for dim in info.shape.dim:
            field = dim.WhichOneof("value")
            dims.append(getattr(dim, field) if field else None)
    return {
        "name": value.name,
        "dtype": onnx.TensorProto.DataType.Name(info.elem_type),
        "shape": dims if info.HasField("shape") else None,
        "denotations": [dim.denotation or None for dim in info.shape.dim],
    }


def graph_tensors(message):
    if isinstance(message, onnx.TensorProto):
        yield message
        return
    for field, value in message.ListFields():
        if field.type == field.TYPE_MESSAGE:
            for child in value if field.label == field.LABEL_REPEATED else (value,):
                yield from graph_tensors(child)


def inspect(path, shape_overrides):
    model = onnx.load(path, load_external_data=False)
    onnx.checker.check_model(str(path))
    initializers = {value.name for value in model.graph.initializer}
    initializers.update(value.values.name for value in model.graph.sparse_initializer)
    inputs = [tensor_record(value) for value in model.graph.input if value.name not in initializers]
    unknown = shape_overrides.keys() - {value["name"] for value in inputs}
    if unknown:
        raise ValueError(f"Overrides name unknown inputs: {sorted(unknown)}")
    for item in inputs:
        name = item["name"]
        if name in shape_overrides:
            shape = item.get("shape")
            sizes = shape_overrides[name]
            if shape is None or len(shape) != len(sizes) or any(
                type(size) is int and size != fixed for size, fixed in zip(shape, sizes)
            ):
                raise ValueError(f"{name}: override {sizes} conflicts with graph shape {shape}")
            item["conversion_shape"] = sizes
        item["direct_consumers"] = [
            {"name": node.name, "op": node.op_type, "input_slots": [i for i, value in enumerate(node.input) if value == name],
             **{attr.name: list(attr.ints) for attr in node.attribute if attr.name == "perm"}}
            for node in model.graph.node if name in node.input
        ]
    operators = Counter(f"{node.domain or 'ai.onnx'}::{node.op_type}" for node in model.graph.node)
    return {
        "model": str(path),
        "checker": "passed",
        "inputs": inputs,
        "outputs": [tensor_record(value) for value in model.graph.output],
        "opsets": {item.domain or "ai.onnx": item.version for item in model.opset_import},
        "operators_top_level": dict(sorted(operators.items())),
        "metadata": {item.key: item.value for item in model.metadata_props},
        "external_files": sorted({ExternalDataInfo(tensor).location for tensor in graph_tensors(model)
                                  if uses_external_data(tensor)}),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", type=Path)
    parser.add_argument("--input-shape", action="append", default=[], metavar="NAME=DIM,DIM")
    args = parser.parse_args()
    try:
        overrides = {}
        for value in args.input_shape:
            name, _, dims = value.partition("=")
            sizes = [int(size) for size in dims.split(",")]
            if not name or name in overrides or min(sizes) <= 0:
                raise ValueError(f"Invalid input-shape: {value}")
            overrides[name] = sizes
        print(json.dumps(inspect(args.model.resolve(), overrides), indent=2, ensure_ascii=False))
    except (OSError, ValueError, onnx.checker.ValidationError) as error:
        parser.exit(1, f"ONNX inspection failed: {error}\n")


if __name__ == "__main__":
    main()
