from env import CAECOEnv   # đổi import
import numpy as np
# TEST 2: assert obs.shape == (7,)

# TEST 5: state 7 chiều
# [risk, severity, network, cpu, ram, cooldown, consecutive]
test_states = [
    # Normal, severity thấp, mạng tốt, cooldown cao
    np.array([0.0, 0.1, 0.0, 0.3, 0.3, 0.8, 0.0], dtype=np.float32),
    # Danger, severity cao, mạng tốt, cooldown cao
    np.array([1.0, 0.9, 0.0, 0.4, 0.4, 0.9, 0.5], dtype=np.float32),
    # Warning kéo dài, mạng kém, cooldown cao
    np.array([0.5, 0.5, 1.0, 0.5, 0.5, 0.8, 0.4], dtype=np.float32),
]
labels = ["normal_binh_thuong", "danger_can_p3", "warning_keo_dai_mang_kem"]