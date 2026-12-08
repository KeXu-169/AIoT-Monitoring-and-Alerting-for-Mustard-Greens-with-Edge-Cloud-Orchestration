"""Ve bieu do dashboard tu ket qua category_eval_results.json - chay SAU KHI
da chay xong: python -m chatbot.evaluate_categories"""
import json
from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np

results_path = Path(__file__).parent.parent / "category_eval_results.json"
with open(results_path, encoding="utf-8") as f:
    data = json.load(f)

summary = data["summary"]
categories = list(summary.keys())
scores = [v if v is not None else 0 for v in summary.values()]

short_labels = [c.split(". ", 1)[1] if ". " in c else c for c in categories]

fig, ax = plt.subplots(figsize=(10, 6))
colors = ["#2E7D32" if s >= 0.7 else ("#F9A825" if s >= 0.5 else "#C0392B") for s in scores]
bars = ax.barh(short_labels, scores, color=colors)

for bar, s in zip(bars, scores):
    ax.text(s + 0.02, bar.get_y() + bar.get_height()/2, f"{s:.2f}",
            va="center", fontsize=10, fontweight="bold")

ax.axvline(x=0.7, color="gray", linestyle="--", linewidth=1, label="Nguong chap nhan (0.70)")
ax.set_xlim(0, 1.1)
ax.set_xlabel("Diem trung binh (0-1)")
ax.set_title("DASHBOARD DANH GIA NANG LUC CHATBOT — theo 6 nhom\n(Qwen2.5-7B-Instruct + RAG)",
              fontsize=13, fontweight="bold")
ax.legend(loc="lower right", fontsize=9)
ax.grid(axis="x", alpha=0.3)

plt.tight_layout()
out_path = Path(__file__).parent.parent / "dashboard_nang_luc_chatbot.png"
plt.savefig(out_path, dpi=200, bbox_inches="tight")
print(f"Da luu: {out_path}")
