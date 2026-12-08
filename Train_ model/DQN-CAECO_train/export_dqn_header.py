# export_dqn_header.py - xuat trong so DQN (ONNX) ra file C header cho ESP32-S3
import onnx, numpy as np
from onnx import numpy_helper
m = onnx.load("models/dqn_caeco_V7.onnx")
W = {i.name: numpy_helper.to_array(i).astype(np.float32) for i in m.graph.initializer}
def arr(name, a):
    flat = ", ".join(f"{v:.8e}f" for v in a.flatten())
    return f"const float {name}[{a.size}] = {{{flat}}};\n"
with open("dqn_weights.h", "w") as f:
    f.write("// Tu dong sinh tu dqn_caeco_V7.onnx: 7 -> 128 -> 128 -> 4 (ReLU)\n#pragma once\n")
    f.write(arr("DQN_W1", W["q_net.0.weight"])); f.write(arr("DQN_B1", W["q_net.0.bias"]))
    f.write(arr("DQN_W2", W["q_net.2.weight"])); f.write(arr("DQN_B2", W["q_net.2.bias"]))
    f.write(arr("DQN_W3", W["q_net.4.weight"])); f.write(arr("DQN_B3", W["q_net.4.bias"]))
# kiem tra: tinh tay bang numpy (giong code C) so voi onnxruntime
import onnxruntime as ort
s = ort.InferenceSession("models/dqn_caeco_V7.onnx", providers=["CPUExecutionProvider"]); n = s.get_inputs()[0].name
rng = np.random.default_rng(0); X = rng.random((5000, 7)).astype(np.float32)
def fwd(x):
    h = np.maximum(W["q_net.0.weight"] @ x + W["q_net.0.bias"], 0)
    h = np.maximum(W["q_net.2.weight"] @ h + W["q_net.2.bias"], 0)
    return W["q_net.4.weight"] @ h + W["q_net.4.bias"]
same = sum(int(np.argmax(fwd(x))) == int(np.argmax(s.run(None, {n: x[None]})[0])) for x in X)
print(f"Hanh dong trung voi ONNX: {same}/5000")
