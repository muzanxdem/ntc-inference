"""
Build a tiny placeholder ONNX model matching the feature_config schema.

Not a trained detector. Just a stub so you can bring up the whole pipeline
and verify Zeek -> watchdog -> preprocessing -> ONNX before dropping in
your real model.

Usage:
    python build_placeholder_model.py
    -> writes model.onnx alongside this script
"""

import json
import os
from pathlib import Path

import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper


HERE = Path(__file__).parent
CFG_PATH = HERE / "feature_config.json"
OUT_PATH = HERE / "model.onnx"


def main():
    cfg = json.loads(CFG_PATH.read_text())
    n_feat = len(cfg["feature_order"])
    n_class = len(cfg["labels"])

    rng = np.random.default_rng(42)
    W = rng.standard_normal((n_feat, n_class)).astype(np.float32) * 0.1
    b = np.zeros((n_class,), dtype=np.float32)

    X = helper.make_tensor_value_info("input", TensorProto.FLOAT, [None, n_feat])
    Y = helper.make_tensor_value_info("probs", TensorProto.FLOAT, [None, n_class])

    W_init = numpy_helper.from_array(W, name="W")
    b_init = numpy_helper.from_array(b, name="b")

    matmul = helper.make_node("MatMul", ["input", "W"], ["logits"])
    add = helper.make_node("Add", ["logits", "b"], ["logits_b"])
    softmax = helper.make_node("Softmax", ["logits_b"], ["probs"], axis=1)

    graph = helper.make_graph(
        [matmul, add, softmax],
        "ntc_placeholder",
        [X],
        [Y],
        initializer=[W_init, b_init],
    )
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 17)])
    model.ir_version = 9
    onnx.checker.check_model(model)
    onnx.save(model, OUT_PATH)
    print(f"wrote {OUT_PATH} with input=({n_feat},) output=({n_class},)")


if __name__ == "__main__":
    main()
