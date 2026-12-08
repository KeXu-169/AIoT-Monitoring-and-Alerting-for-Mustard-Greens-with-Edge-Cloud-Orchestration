# demo.py
import numpy as np
from stable_baselines3 import DQN
from env import CAECOEnv

ACTION_NAMES  = {
    0: "P0_AUTONOMOUS",
    1: "P1_FORECAST",
    2: "P2_DECISION",
    3: "P3_EMERGENCY",
}
ACTION_VI = {
    0: "Edge tự xử lý, không gọi Cloud",
    1: "Gọi LSTM Forecast",
    2: "Gọi Forecast + AI Agent",
    3: "Gọi Forecast + Agent + Cảnh báo",
}
ACTION_EMOJI = {0:"🟢", 1:"🔵", 2:"🟡", 3:"🔴"}
RISK_LABEL   = {0:"NORMAL ", 1:"WARNING", 2:"DANGER "}
RISK_EMOJI   = {0:"✅", 1:"⚠️ ", 2:"🚨"}
NET_LABEL    = {0:"GOOD  ", 1:"NORMAL", 2:"POOR  "}

def simulate_scenario(step: int, scenario: str) -> dict:
    """Giả lập GRU + Severity + Network theo kịch bản."""
    np.random.seed(step * 7)
    rng = np.random

    if scenario == "normal":
        return dict(risk=0, severity=rng.uniform(0.0,0.25),
                    net=0, cpu=rng.uniform(0.2,0.4),
                    ram=rng.uniform(0.2,0.4))

    elif scenario == "rising_warning":
        risk = 0 if step < 3 else 1
        return dict(risk=risk, severity=min(0.1*step, 0.7),
                    net=0, cpu=rng.uniform(0.3,0.5),
                    ram=rng.uniform(0.3,0.5))

    elif scenario == "sudden_danger":
        risk = 2 if step == 5 else (1 if step > 5 else 0)
        sev  = 0.9 if step == 5 else (0.5 if step > 5 else 0.1)
        return dict(risk=risk, severity=sev,
                    net=0, cpu=rng.uniform(0.3,0.5),
                    ram=rng.uniform(0.3,0.5))

    elif scenario == "persistent_danger":
        return dict(risk=2, severity=rng.uniform(0.75,0.95),
                    net=rng.choice([0,1]),
                    cpu=rng.uniform(0.5,0.7),
                    ram=rng.uniform(0.5,0.7))

    elif scenario == "poor_network_warning":
        return dict(risk=1, severity=rng.uniform(0.4,0.7),
                    net=2, cpu=rng.uniform(0.3,0.5),
                    ram=rng.uniform(0.3,0.5))

def run_episode(model, scenario: str, title: str,
                n_steps: int = 12, seed: int = 42):
    np.random.seed(seed)

    print(f"\n{'█'*62}")
    print(f"  KỊCH BẢN: {title}")
    print(f"{'█'*62}")
    print(f"  {'B':>3}  {'Risk':>8}  {'Sev':>5}  {'Net':>7}  "
          f"{'CPU':>5}  {'RAM':>5}  {'Cool':>6}  {'Con':>4}  Quyết định")
    print(f"  {'-'*88}")

    consecutive = 0
    cooldown    = 60.0
    action_log  = []

    for step in range(1, n_steps + 1):
        raw = simulate_scenario(step, scenario)

        # build state
        state = np.array([
            raw["risk"]     / 2.0,
            raw["severity"],
            raw["net"]      / 2.0,
            raw["cpu"],
            raw["ram"],
            min(cooldown, 120.0) / 120.0,
            min(consecutive, 20) / 20.0,
        ], dtype=np.float32)

        action, _ = model.predict(state, deterministic=True)
        action    = int(action)
        action_log.append(action)

        # cập nhật cooldown + consecutive
        if action in [1, 2, 3]:
            cooldown = 0.0
        else:
            cooldown = min(cooldown + 0.5, 120.0)

        if raw["risk"] > 0:
            consecutive += 1
        else:
            consecutive = 0

        print(
            f"  {step:>3}  "
            f"  {RISK_EMOJI[raw['risk']]} {RISK_LABEL[raw['risk']]}  "
            f"  {raw['severity']:.2f}  "
            f"  {NET_LABEL[raw['net']]}  "
            f"  {raw['cpu']*100:>3.0f}%  "
            f"  {raw['ram']*100:>3.0f}%  "
            f"  {cooldown:>5.1f}m  "
            f"  {consecutive:>3}  "
            f"  {ACTION_EMOJI[action]} {ACTION_NAMES[action]}"
        )

    print(f"\n  📊 Tổng kết:")
    total = len(action_log)
    for idx, name in ACTION_NAMES.items():
        cnt = action_log.count(idx)
        print(f"    {ACTION_EMOJI[idx]} {name:20s}: "
              f"{cnt:2d} ({cnt/total*100:.0f}%)")

if __name__ == "__main__":
    model = DQN.load("models/best_model")

    print("\n" + "█"*62)
    print("  DEMO — DQN-CAECO")
    print("  State: 7D | Action: 4 | AI Collaboration Orchestration")
    print("  Đề tài: Giám sát cây cải bẹ xanh — NLU")
    print("█"*62)

    run_episode(model, "normal",
        "Ngày bình thường — cây khỏe, không cần Cloud",
        n_steps=12, seed=1)

    run_episode(model, "rising_warning",
        "Warning tăng dần — cần Forecast sớm",
        n_steps=12, seed=2)

    run_episode(model, "sudden_danger",
        "Danger đột ngột — cần Emergency ngay",
        n_steps=12, seed=3)

    run_episode(model, "persistent_danger",
        "Danger kéo dài — tránh gọi Cloud lặp",
        n_steps=12, seed=4)

    run_episode(model, "poor_network_warning",
        "Warning + mạng kém — cân nhắc gọi Cloud",
        n_steps=12, seed=5)