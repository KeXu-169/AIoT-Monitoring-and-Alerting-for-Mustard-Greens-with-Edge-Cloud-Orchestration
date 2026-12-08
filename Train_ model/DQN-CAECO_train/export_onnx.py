# export_onnx.py
import torch
import numpy as np
from stable_baselines3 import DQN

MODEL_PATH = "models/best_model"
ONNX_PATH  = "models/dqn_caeco_V7.onnx"

model = DQN.load(MODEL_PATH, device="cpu")  # ← load về CPU
model.policy.set_training_mode(False)

obs = torch.zeros((1, 7), dtype=torch.float32)  # CPU tensor

torch.onnx.export(
    model.policy.q_net,
    obs,
    ONNX_PATH,
    input_names   = ["state"],
    output_names  = ["q_values"],
    opset_version = 11,
    verbose       = False,
)
print(f"Exported: {ONNX_PATH}")

# verify
import onnxruntime as rt
sess     = rt.InferenceSession(ONNX_PATH)
q_values = sess.run(["q_values"], {"state": obs.numpy()})[0]
action   = int(np.argmax(q_values))
ACTION_NAMES = {0:"P0_AUTONOMOUS", 1:"P1_FORECAST",
                2:"P2_DECISION",   3:"P3_EMERGENCY"}
print(f"Test inference OK — action: {ACTION_NAMES[action]}")
print(f"Q-values: {q_values[0].round(3)}")
