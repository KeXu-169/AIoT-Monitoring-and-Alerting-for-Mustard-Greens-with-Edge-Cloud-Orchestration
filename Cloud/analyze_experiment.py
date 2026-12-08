"""
Phan tich log thuc nghiem -> bang + bieu do cho Chuong 4.
    python analyze_experiment.py experiment_logs/exp1_cycles.csv [--out analysis_exp1] [--include-http]

Doc <exp>_cycles.csv va <exp>_events.csv (cung thu muc). Mac dinh chi tinh cac chu ky co du lieu THAT
(segment_source = real va cua so mau den tu LoRa); --include-http de tinh ca du lieu bom thu cong tu menu.
Dap an (true_class) la nhan tinh bang cong thuc gan nhan. Chinh sach Rule / Always-Cloud / Edge-only la chinh sach AO
chay tren CUNG trang thai (chi la ham cua nhan GRU va so chu ky canh bao lien tiep, khong dung cooldown/mang).
"""
import argparse
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

POLICIES = {"DQN-CAECO": "dqn_action", "Rule": "rule_action", "Luon-goi-Cloud": "always_cloud_action", "Chi-Edge": "edge_only_action"}
AI = ("P1_FORECAST", "P2_DECISION")
ANY = AI + ("P3_EMERGENCY",)
NUMERIC = ["epoch", "soil_h", "air_t", "air_h", "soil_t", "ph", "st_cooldown", "st_consec", "st_network", "st_cpu", "st_ram", "cloud_latency_s", "cloud_wasted_s",
           "t_gru_s", "t_decision_s", "t_action_s", "cycle_duration_s", "cpu_temp_c", "lora_ok", "lora_crc_err", "lora_rssi_mean", "lora_snr_mean",
           "gru_correct", "cloud_called", "cloud_http_ok", "cloud_body_ok", "buzzer", "p3_pump_cmds", "p3_shade_cmds", "sample_age_s"]


def pct(x):
    return round(100 * x, 1) if pd.notna(x) else np.nan


def policy_table(df: pd.DataFrame, group: str) -> pd.DataFrame:
    rows = []
    n = len(df)
    if n == 0:
        return pd.DataFrame()
    for name, col in POLICIES.items():
        a = df[col]
        dg, wr, nm = df["true_class"] == "Danger", df["true_class"] == "Warning", df["true_class"] == "Normal"
        rows.append({
            "nhom": group, "chinh_sach": name, "so_chu_ky": n,
            "goi_Cloud_AI_(P1+P2)": int(a.isin(AI).sum()),
            "lien_he_Cloud_(P1+P2+P3)": int(a.isin(ANY).sum()),
            "AI_tren_100_chu_ky": round(100 * a.isin(AI).sum() / n, 1),
            "AI_moi_ngay_(144_chu_ky)": round(144 * a.isin(AI).sum() / n, 1),
            "ty_le_xu_ly_tai_Edge_P0_%": pct((a == "P0_AUTONOMOUS").mean()),
            "recall_Danger_%": pct((a[dg] == "P3_EMERGENCY").mean()) if dg.any() else np.nan,
            "Warning_bi_P0_%": pct((a[wr] == "P0_AUTONOMOUS").mean()) if wr.any() else np.nan,
            "Normal_bi_goi_AI_%": pct(a[nm].isin(AI).mean()) if nm.any() else np.nan,
            "bao_dong_P3_sai_%": pct((a[~dg] == "P3_EMERGENCY").mean()) if (~dg).any() else np.nan,
        })
    return pd.DataFrame(rows)


def stats(s: pd.Series) -> dict:
    s = pd.to_numeric(s, errors="coerce").dropna()
    return {"n": len(s), "trung_vi": round(s.median(), 3), "p95": round(s.quantile(0.95), 3), "max": round(s.max(), 3)} if len(s) else {"n": 0}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cycles_csv")
    ap.add_argument("--out", default=None)
    ap.add_argument("--include-http", action="store_true")
    ap.add_argument("--since", default=None, help="chi tinh tu thoi diem nay, gio Pi (vd 2026-11-12T15:00:00): bo cac chu ky chay thu truoc do")
    ap.add_argument("--exclude", nargs="*", default=["A_warmup"], help="cac doan bo qua khi so sanh (mac dinh A_warmup)")
    a = ap.parse_args()
    exp = os.path.basename(a.cycles_csv)[:-len("_cycles.csv")]
    out = a.out or f"analysis_{exp}"
    os.makedirs(out, exist_ok=True)
    df = pd.read_csv(a.cycles_csv)
    for c in NUMERIC:
        if c in df.columns:
            df[c] = pd.to_numeric(df[c], errors="coerce")
    df["t"] = pd.to_datetime(df["time_iso"])
    ev_path = a.cycles_csv.replace("_cycles.csv", "_events.csv")
    ev = pd.read_csv(ev_path) if os.path.exists(ev_path) else pd.DataFrame(columns=["epoch", "event", "detail", "value", "segment"])

    real_mask = (df["segment_source"] == "real") & (df["window_origin"].isin(["lora", "unknown"]) | a.include_http)
    R = df[real_mask & ~df["segment"].isin(a.exclude)].copy()
    if a.since:
        R = R[R["t"] >= pd.to_datetime(a.since)].copy()
    md = [f"# Phan tich thuc nghiem {exp}", "",
          f"- Tong so chu ky: **{len(df)}**; dung de phan tich: **{len(R)}**; loai: {len(df) - len(R)} (bom thu cong, doan injected, doan bo qua {a.exclude}" + (f", truoc {a.since}" if a.since else "") + ").",
          f"- Khoang thoi gian: {df['t'].min()} -> {df['t'].max()} ({(df['epoch'].max() - df['epoch'].min()) / 86400:.2f} ngay)", ""]

    # ---- 1. chinh sach ----
    groups = [("TAT_CA_(that)", R)] + [(f"doan {s}", R[R["segment"] == s]) for s in sorted(R["segment"].unique())]
    t1 = pd.concat([policy_table(g, name) for name, g in groups if len(g)], ignore_index=True)
    t1.to_csv(os.path.join(out, "tab1_chinh_sach.csv"), index=False, encoding="utf-8-sig")
    md += ["## 1. So sanh cac chinh sach tren CUNG luong du lieu", "", t1[t1["nhom"] == "TAT_CA_(that)"].drop(columns="nhom").to_markdown(index=False), ""]
    allr = t1[t1["nhom"] == "TAT_CA_(that)"].set_index("chinh_sach")
    if len(allr):
        d, r_, c_ = allr.loc["DQN-CAECO", "goi_Cloud_AI_(P1+P2)"], allr.loc["Rule", "goi_Cloud_AI_(P1+P2)"], allr.loc["Luon-goi-Cloud", "goi_Cloud_AI_(P1+P2)"]
        md.append(f"- DQN goi Cloud AI **{d}** lan; Rule {r_}; Luon-goi-Cloud {c_}. "
                  f"Giam so voi Rule: {100 * (1 - d / r_):.1f}%" if r_ else "- (Rule khong goi Cloud AI trong du lieu nay)")
        if c_:
            md[-1] += f"; giam so voi Luon-goi-Cloud: {100 * (1 - d / c_):.1f}%"
        md.append("")

    # ---- 2. GRU ----
    g = R["gru_correct"].dropna()
    md += ["## 2. GRU so voi nhan cong thuc", "", f"- {int(g.sum())}/{len(g)} chu ky khop ({pct(g.mean())}%).", ""]
    if len(R):
        cm = pd.crosstab(R["true_class"], R["gru_class"])
        md += [cm.to_markdown(), ""]

    # ---- 3. goi Cloud that cua DQN ----
    C = R[R["cloud_called"] == 1]
    rows = []
    for ep, gp in C.groupby("cloud_endpoint"):
        st = stats(gp["cloud_latency_s"])
        rows.append({"endpoint": ep, "so_lan": len(gp), "HTTP_ok_%": pct(gp["cloud_http_ok"].mean()), "THANH_CONG_THAT_%": pct(gp["cloud_body_ok"].mean()),
                     "do_tre_trung_vi_s": st.get("trung_vi"), "p95_s": st.get("p95"), "mat_o_dia_chi_chet_tong_s": round(gp["cloud_wasted_s"].sum(), 2)})
    t3 = pd.DataFrame(rows)
    t3.to_csv(os.path.join(out, "tab3_cloud_that.csv"), index=False, encoding="utf-8-sig")
    md += ["## 3. Cac cuoc goi Cloud THAT cua DQN (thanh cong that = body ok, khong chi HTTP 200)", "", t3.to_markdown(index=False) if len(t3) else "(chua co cuoc goi Cloud)", ""]

    # ---- 4. thoi gian chu ky + tai nguyen + LoRa ----
    rows = [{"chi_so": k, **stats(R[k])} for k in ["t_gru_s", "t_decision_s", "t_action_s", "cycle_duration_s", "cpu_temp_c", "st_cpu", "st_ram", "sample_age_s"] if k in R]
    t4 = pd.DataFrame(rows)
    t4.to_csv(os.path.join(out, "tab4_thoi_gian_tai_nguyen.csv"), index=False, encoding="utf-8-sig")
    md += ["## 4. Thoi gian xu ly va tai nguyen Pi", "", t4.to_markdown(index=False), ""]
    lo = R["lora_ok"].dropna()
    if len(lo):
        md += [f"- LoRa: trung binh {lo.mean():.1f} goi/chu ky, loi CRC tong {int(R['lora_crc_err'].fillna(0).sum())}; "
               f"RSSI trung binh {R['lora_rssi_mean'].mean():.0f} dBm, SNR {R['lora_snr_mean'].mean():.1f} dB.", ""]

    # ---- 5. Danger ----
    D = R[R["true_class"] == "Danger"]
    if len(D):
        md += ["## 5. Xu ly Danger", "", f"- {len(D)} chu ky Danger: DQN chon P3 {int((D['dqn_action'] == 'P3_EMERGENCY').sum())}, coi kich hoat {int(D['buzzer'].sum())}; "
               f"thoi gian tu luc doc mau den xong hanh dong (t_gru + t_decision + t_action): trung vi "
               f"{(D['t_gru_s'] + D['t_decision_s'] + D['t_action_s']).median():.2f}s.", ""]

    if "auto_irrigation" in R.columns:
        vc = R["auto_irrigation"].fillna("").replace("", "(chu ky P3: P3 tu xu ly)").value_counts().to_dict()
        md += ["## 5b. Tuoi bao ve theo do am dat", "", f"- Ket qua moi chu ky: {vc}  (da_tuoi = bom 1 xung; khong_can = dat du am; bi_chan = bi Safety Rules / gioi han bom chan; off = tat)", ""]

    # ---- 6. su kien: Cloud mat, bom ----
    if len(ev):
        ev["epoch"] = pd.to_numeric(ev["epoch"], errors="coerce")
        kinds = ev["event"].value_counts().to_dict()
        off = (df["t"] - pd.to_datetime(df["epoch"], unit="s")).median()          # do lech gio Pi so voi UTC, suy ra tu du lieu
        loc = lambda e: pd.to_datetime(e, unit="s") + off
        md += ["## 6. Su kien (gio Pi)", "", f"- Dem su kien: {kinds}"]
        for ename in ("PUMP_BLOCKED", "SHADE_BLOCKED"):
            sub = ev[ev["event"] == ename]
            if len(sub):
                md.append(f"- {ename} theo ly do: {sub['value'].fillna('').value_counts().to_dict()}")
        boots = ev[ev["event"] == "BOOT"]
        if len(boots) > 1:
            md.append(f"- **{len(boots)} lan BOOT** (Edge khoi dong {len(boots)} lan) luc: " + ", ".join(str(loc(e).strftime('%H:%M:%S')) for e in boots["epoch"]))
        evs = ev.sort_values("epoch")[["epoch", "event"]].values.tolist()
        for i, (ep, name) in enumerate(evs):
            if name != "CLOUD_DOWN":
                continue
            nxt = next(((e2, n2) for e2, n2 in evs[i + 1:] if n2 in ("CLOUD_UP", "CLOUD_DOWN", "BOOT")), None)
            if nxt and nxt[1] == "CLOUD_UP":
                end, note = nxt[0], ""
            else:
                end = nxt[0] if nxt else df["epoch"].max()
                note = " (KHONG co CLOUD_UP tuong ung" + (f"; gap truoc {nxt[1]}" if nxt else "") + ")"
            win = df[(df["epoch"] >= ep) & (df["epoch"] <= end)]
            md.append(f"- Cloud mat luc {loc(ep):%H:%M:%S} trong {end - ep:.0f}s{note}: {len(win)} chu ky, "
                      f"Danger trong luc mat: {int((win['true_class'] == 'Danger').sum())}, coi van keu: {int(win[win['true_class'] == 'Danger']['buzzer'].sum())}.")
        pulses = ev[ev["event"] == "PUMP_PULSE"]
        resp = []
        for _, p in pulses.iterrows():
            before = df[df["epoch"] <= p["epoch"]].tail(1)
            after = df[df["epoch"] > p["epoch"] + 60].head(2)
            if len(before) and len(after):
                resp.append({"gio": loc(p["epoch"]), "nguon": p["detail"], "soil_h_truoc": before["soil_h"].iloc[0],
                             "soil_h_sau_1_chu_ky": after["soil_h"].iloc[0], "thay_doi": round(after["soil_h"].iloc[0] - before["soil_h"].iloc[0], 2)})
        if resp:
            tp = pd.DataFrame(resp); tp.to_csv(os.path.join(out, "tab6_bom_phan_hoi.csv"), index=False, encoding="utf-8-sig")
            md += ["", "Phan hoi cua do am dat sau moi xung bom (vong kin):", "", tp.to_markdown(index=False)]
        md.append("")

    # ---- bieu do ----
    if len(R):
        fig, ax = plt.subplots(figsize=(9, 5)); ref = allr
        names = list(POLICIES); vals = [ref.loc[n, "AI_tren_100_chu_ky"] for n in names]
        bars = ax.bar(names, vals, color=["tab:blue", "tab:orange", "tab:red", "tab:gray"])
        for b, n in zip(bars, names):
            ax.text(b.get_x() + b.get_width() / 2, b.get_height() + 1, f"{b.get_height():.0f}\nrecall Danger {ref.loc[n, 'recall_Danger_%']}%", ha="center", fontsize=8)
        ax.set_ylim(0, max(vals + [1]) * 1.25 + 12); ax.set_ylabel("So lan goi Cloud AI (P1+P2) tren 100 chu ky"); ax.set_title(f"{exp}: so lan goi Cloud AI theo chinh sach (cung luong du lieu that)")
        ax.grid(axis="y", alpha=0.3); fig.tight_layout(); fig.savefig(os.path.join(out, "fig1_goi_cloud.png"), dpi=150); plt.close(fig)

        fig, ax = plt.subplots(figsize=(12, 5))
        ax.plot(df["t"], df["soil_h"], color="tab:blue", lw=1, label="Do am dat (%)"); ax.set_ylabel("Do am dat (%)", color="tab:blue")
        ax2 = ax.twinx(); ax2.plot(df["t"], df["air_t"], color="tab:orange", lw=1, label="Nhiet do khi (C)"); ax2.set_ylabel("Nhiet do khi (C)", color="tab:orange")
        palette = plt.get_cmap("Pastel1")
        for i, (s, gp) in enumerate(df.groupby("segment", sort=False)):
            ax.axvspan(gp["t"].min(), gp["t"].max(), color=palette(i % 9), alpha=0.35, lw=0)
            ax.text(gp["t"].min(), ax.get_ylim()[1] * (0.99 - 0.05 * (i % 3)), s, fontsize=7, va="top")
        for act, mk, col in [("P1_FORECAST", "^", "tab:green"), ("P2_DECISION", "s", "purple"), ("P3_EMERGENCY", "X", "red")]:
            m = df[df["dqn_action"] == act]; ax.scatter(m["t"], m["soil_h"], marker=mk, color=col, s=28, label=f"DQN chon {act[:2]}", zorder=3)
        ax.legend(loc="upper left", fontsize=8); ax.set_title(f"{exp}: dong thoi gian cam bien, doan thuc nghiem va quyet dinh cua DQN")
        fig.tight_layout(); fig.savefig(os.path.join(out, "fig2_dong_thoi_gian.png"), dpi=150); plt.close(fig)

        fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))
        eps = [e for e in C["cloud_endpoint"].unique()]
        if eps:
            axes[0].boxplot([C[C["cloud_endpoint"] == e]["cloud_latency_s"].dropna() for e in eps])
            axes[0].set_xticks(range(1, len(eps) + 1)); axes[0].set_xticklabels(eps); axes[0].set_ylabel("Do tre goi Cloud (s)")
        axes[0].set_title("Do tre goi Cloud theo endpoint")
        by = R.groupby("dqn_action")["cycle_duration_s"].median(); axes[1].bar([k[:2] for k in by.index], by.values, color="tab:blue")
        axes[1].set_ylabel("Thoi gian 1 chu ky (s), trung vi"); axes[1].set_title("Thoi gian chu ky theo hanh dong")
        fig.tight_layout(); fig.savefig(os.path.join(out, "fig3_do_tre.png"), dpi=150); plt.close(fig)

        ct = pd.crosstab(R["true_class"], R["dqn_action"]).reindex(index=["Normal", "Warning", "Danger"], columns=["P0_AUTONOMOUS", "P1_FORECAST", "P2_DECISION", "P3_EMERGENCY"], fill_value=0)
        fig, ax = plt.subplots(figsize=(7, 4)); im = ax.imshow(ct.values, cmap="Blues")
        ax.set_xticks(range(4)); ax.set_xticklabels([c[:2] for c in ct.columns]); ax.set_yticks(range(3)); ax.set_yticklabels(ct.index)
        for i in range(3):
            for j in range(4):
                ax.text(j, i, int(ct.values[i, j]), ha="center", va="center", color="white" if ct.values[i, j] > ct.values.max() / 2 else "black")
        ax.set_xlabel("Hanh dong DQN"); ax.set_ylabel("Nhan cong thuc (dap an)"); ax.set_title("DQN chon gi theo tung nhan"); plt.colorbar(im, ax=ax)
        fig.tight_layout(); fig.savefig(os.path.join(out, "fig4_dqn_theo_nhan.png"), dpi=150); plt.close(fig)

    with open(os.path.join(out, "summary.md"), "w", encoding="utf-8") as f:
        f.write("\n".join(md))
    print("\n".join(md))
    print(f"\nDa ghi: {out}/summary.md, tab*.csv, fig1..fig4.png")


if __name__ == "__main__":
    main()
