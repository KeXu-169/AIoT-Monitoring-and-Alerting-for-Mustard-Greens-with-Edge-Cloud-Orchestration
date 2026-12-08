# baseline.py
import numpy as np
from env import CAECOEnv

def rule_based_policy(state: np.ndarray) -> int:
    """
    Rule-based không học — baseline để so sánh.
    Logic cứng: nhìn risk_level + consecutive.
    """
    risk_norm = state[0]
    consec    = state[6]

    risk = round(risk_norm * 2)   # 0/1/2

    if risk == 2:      return 3   # Danger → P3
    if risk == 1:
        if consec > 0.15: return 2  # Warning kéo dài → P2
        return 1                    # Warning mới → P1
    return 0                        # Normal → P0

def evaluate_rule_based(n_episodes=200, seed=42):
    env = CAECOEnv()
    rewards = []
    for ep in range(n_episodes):
        state, _ = env.reset(seed=seed + ep)
        ep_r, done = 0.0, False
        while not done:
            action = rule_based_policy(state)
            state, r, terminated, truncated, _ = env.step(action)
            ep_r += r
            done = terminated or truncated
        rewards.append(ep_r)
    env.close()
    mean_r = float(np.mean(rewards))
    print(f"\n📊 RULE-BASED BASELINE")
    print(f"  mean reward : {mean_r:.4f} ± {np.std(rewards):.4f}")
    return mean_r

if __name__ == "__main__":
    evaluate_rule_based()