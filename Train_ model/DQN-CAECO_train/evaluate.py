# evaluate.py
import numpy as np
from stable_baselines3 import DQN
from env import CAECOEnv
from baseline import rule_based_policy
import matplotlib.pyplot as plt
import numpy as np

ACTION_NAMES = {
    0: "P0_AUTONOMOUS",
    1: "P1_FORECAST",
    2: "P2_DECISION",
    3: "P3_EMERGENCY",
}

def evaluate_agent(model=None, n_episodes=200, seed=99, label="DQN-CAECO"):
    env = CAECOEnv()

    total_rewards    = []
    danger_missed    = 0
    redundant_calls  = 0
    correct_calls    = 0
    duplicate_alerts = 0
    total_steps      = 0
    action_counts    = {i: 0 for i in range(4)}

    for ep in range(n_episodes):
        state, _ = env.reset(seed=seed + ep)
        ep_reward, done = 0.0, False

        while not done:
            if model is not None:
                action, _ = model.predict(state, deterministic=True)
                action = int(action)
            else:
                action = rule_based_policy(state)

            risk_norm = state[0]
            risk      = round(risk_norm * 2)
            cooldown  = state[5]

            # tracking metrics
            if risk == 2 and action == 0:
                danger_missed += 1
            if action in [1,2,3] and risk == 0:
                redundant_calls += 1
            if action in [1,2,3] and risk > 0 and cooldown > 0.125:
                correct_calls += 1
            if action in [1,2,3] and cooldown < 0.125:
                duplicate_alerts += 1

            state, reward, terminated, truncated, info = env.step(action)
            ep_reward += reward
            action_counts[action] += 1
            total_steps += 1
            done = terminated or truncated

        total_rewards.append(ep_reward)

    env.close()
    mean_r = float(np.mean(total_rewards))

    print(f"\n{'='*52}")
    print(f"  {label}")
    print(f"{'='*52}")
    print(f"  Mean reward        : {mean_r:.4f} ± {np.std(total_rewards):.4f}")
    print(f"\n Metric thực tế:")
    print(f"  Danger missed      : {danger_missed:5d} ({danger_missed/total_steps*100:.1f}%)")
    print(f"  Correct AI calls   : {correct_calls:5d} ({correct_calls/total_steps*100:.1f}%)")
    print(f"  Redundant calls    : {redundant_calls:5d} ({redundant_calls/total_steps*100:.1f}%)")
    print(f"  Duplicate alerts   : {duplicate_alerts:5d} ({duplicate_alerts/total_steps*100:.1f}%)")
    print(f"\n  Action distribution:")
    for idx, cnt in action_counts.items():
        print(f"    {ACTION_NAMES[idx]:20s}: {cnt:5d} ({cnt/total_steps*100:.1f}%)")

    return dict(
        mean_reward     = mean_r,
        danger_missed   = danger_missed,
        correct_calls   = correct_calls,
        redundant_calls = redundant_calls,
        duplicate_alerts= duplicate_alerts,
        std             = float(np.std(total_rewards)),
        all_rewards     = total_rewards,
        action_counts=action_counts,
    )

def compare(dqn: dict, base: dict):
    print(f"\n{'='*52}")
    print(f"  SO SÁNH DQN-CAECO vs RULE-BASED")
    print(f"{'='*52}")

    rows = [
        ("Mean reward",      "mean_reward",      True),
        ("Danger missed",    "danger_missed",     False),
        ("Correct calls",    "correct_calls",     True),
        ("Redundant calls",  "redundant_calls",   False),
        ("Duplicate alerts", "duplicate_alerts",  False),
    ]

    all_pass = True
    for label, key, higher_better in rows:
        d, b = dqn[key], base[key]
        if higher_better:
            imp = (d - b) / max(abs(b), 1) * 100
        else:
            imp = (b - d) / max(abs(b), 1) * 100
        ok   = imp >= 0
        if not ok: all_pass = False
        sign = "↑" if imp >= 0 else "↓"
        print(f"  {label:20s}: DQN={d:.1f}  BASE={b:.1f}  "
              f"{sign}{abs(imp):.1f}%  {'✅' if ok else '❌'}")

    imp = (dqn['mean_reward']-base['mean_reward'])/max(abs(base['mean_reward']),1)*100
    print(f"\n Improvement: {imp:.1f}%  (target ≥25%)")
    print(f"  {'PASS' if imp >= 25 else 'FAIL'}")

def plot_all(dqn: dict, base: dict, log_path="logs/evaluations.npz"):

    fig_w, fig_h = 14, 10
    fig, axes = plt.subplots(2, 2, figsize=(fig_w, fig_h))
    fig.suptitle("DQN-CAECO — Evaluation Results", fontsize=14, fontweight="bold")

    # ── 1. Learning curve ────────────────────────────────────────────
    ax = axes[0, 0]
    try:
        data      = np.load(log_path)
        timesteps = data["timesteps"]
        results   = data["results"]
        mean_r    = results.mean(axis=1)
        std_r     = results.std(axis=1)
        ax.plot(timesteps, mean_r, color="steelblue", label="DQN-CAECO")
        ax.fill_between(timesteps, mean_r-std_r, mean_r+std_r,
                        alpha=0.2, color="steelblue")
        ax.axhline(base["mean_reward"], color="red",
                   linestyle="--", label=f"Rule-based ({base['mean_reward']:.0f})")
        ax.set_title("Learning Curve")
        ax.set_xlabel("Timesteps")
        ax.set_ylabel("Mean Episode Reward")
        ax.legend()
        ax.grid(alpha=0.3)
    except Exception as e:
        ax.text(0.5, 0.5, f"No log: {e}", ha="center", va="center",
                transform=ax.transAxes)

    # ── 2. Action distribution ───────────────────────────────────────
    ax     = axes[0, 1]
    labels = ["P0\nAUTONOMOUS", "P1\nFORECAST",
              "P2\nDECISION",   "P3\nEMERGENCY"]
    colors = ["#2ecc71", "#3498db", "#f39c12", "#e74c3c"]
    x      = np.arange(len(labels))
    w      = 0.35

    dqn_actions  = [dqn["action_counts"][i]  for i in range(4)]
    base_actions = [base["action_counts"][i] for i in range(4)]
    dqn_total    = sum(dqn_actions)
    base_total   = sum(base_actions)
    dqn_pct      = [v/dqn_total*100  for v in dqn_actions]
    base_pct     = [v/base_total*100 for v in base_actions]

    ax.bar(x-w/2, dqn_pct,  w, label="DQN-CAECO",  color=colors, alpha=0.85)
    ax.bar(x+w/2, base_pct, w, label="Rule-based",
           color=colors, alpha=0.4, hatch="//")
    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.set_ylabel("Tỉ lệ (%)")
    ax.set_title("Action Distribution")
    ax.legend()
    ax.grid(axis="y", alpha=0.3)

    # ── 3. Reward distribution ───────────────────────────────────────
    ax = axes[1, 0]
    ax.hist(dqn["all_rewards"],  bins=30, alpha=0.7,
            color="steelblue",
            label=f"DQN-CAECO ({dqn['mean_reward']:.0f})")
    ax.hist(base["all_rewards"], bins=30, alpha=0.5,
            color="tomato",
            label=f"Rule-based ({base['mean_reward']:.0f})")
    ax.axvline(dqn["mean_reward"],  color="steelblue", linestyle="--")
    ax.axvline(base["mean_reward"], color="tomato",    linestyle="--")
    ax.set_xlabel("Episode Reward")
    ax.set_ylabel("Frequency")
    ax.set_title("Reward Distribution")
    ax.legend()
    ax.grid(alpha=0.3)

    # ── 4. Metric comparison bar chart ───────────────────────────────
    ax = axes[1, 1]
    metrics = {
        "Danger\nmissed"   : (dqn["danger_missed"],    base["danger_missed"],    False),
        "Correct\ncalls"   : (dqn["correct_calls"],    base["correct_calls"],    True),
        "Redundant\ncalls" : (dqn["redundant_calls"],  base["redundant_calls"],  False),
        "Duplicate\nalerts": (dqn["duplicate_alerts"], base["duplicate_alerts"], False),
    }
    m_labels  = list(metrics.keys())
    dqn_vals  = [v[0] for v in metrics.values()]
    base_vals = [v[1] for v in metrics.values()]
    higher    = [v[2] for v in metrics.values()]

    x = np.arange(len(m_labels))
    b1 = ax.bar(x-w/2, dqn_vals,  w, label="DQN-CAECO",
                color="steelblue", alpha=0.85)
    b2 = ax.bar(x+w/2, base_vals, w, label="Rule-based",
                color="tomato",    alpha=0.7)

    # đánh dấu win/lose
    for i, (d, b, hi) in enumerate(zip(dqn_vals, base_vals, higher)):
        win = d > b if hi else d < b
        ax.text(i-w/2, d + max(dqn_vals+base_vals)*0.02,
                "✓" if win else "✗",
                ha="center", fontsize=12,
                color="green" if win else "red")

    ax.set_xticks(x)
    ax.set_xticklabels(m_labels)
    ax.set_title("Metric Comparison")
    ax.legend()
    ax.grid(axis="y", alpha=0.3)

    plt.tight_layout()
    plt.savefig("caeco_evaluation.png", dpi=120)
    print("\nSaved: caeco_evaluation.png")
    plt.show()

if __name__ == "__main__":
    model   = DQN.load("models/best_model")
    dqn     = evaluate_agent(model, label="DQN-CAECO")
    baseline= evaluate_agent(None,  label="RULE-BASED")
    compare(dqn, baseline)
    plot_all(dqn, baseline)