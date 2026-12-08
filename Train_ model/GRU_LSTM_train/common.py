"""Chia tap khong ro ri (theo split_dataset.py): train = tong hop 01-30/06, val = that 06-11/07, test = that 12-31/07.
Cua so khong vuot qua ranh gioi tap hoac khoang dut > 5 phut. Scaler chi fit tren train."""
import numpy as np, pandas as pd
MAX_GAP_MIN = 5
def load():
    df = pd.read_csv("data/dataset_labeled.csv", parse_dates=["Timestamp"]).sort_values("Timestamp", kind="stable").reset_index(drop=True)
    gap = df.Timestamp.diff().dt.total_seconds().div(60).fillna(1e9) > MAX_GAP_MIN
    df["segment"] = (gap | (df.Split != df.Split.shift())).cumsum()
    assert set(df.loc[df.Split == "test", "Source"]) == {"real"} and set(df.loc[df.Split == "train", "Source"]) == {"synthetic"}
    return df
def scaler(df, cols):
    tr = df.loc[df.Split == "train", cols]; return tr.mean().values, tr.std(ddof=0).replace(0, 1).values
def windows(df, feats, target, window, horizon, sc, split):
    mu, sd = sc; X, Y = [], []
    for _, g in df[df.Split == split].groupby("segment"):
        a = ((g[feats].values - mu) / sd).astype(np.float32); t = g[target].values
        for i in range(len(g) - window - horizon + 1):
            X.append(a[i:i + window]); Y.append(t[i + window - 1 + horizon])
    return np.array(X, np.float32), np.array(Y)

def load_pool(block=315, val_frac=0.15, seed=42):
    """Cach chia giu dung thiet ke luan van (huan luyen tren du lieu tong hop + du lieu that co san), chi sua phan ro ri:
    pool = tong hop 01-30/06 + that 06-11/07, chia khoi lien tiep 315 mau, 15% khoi lam val (seed 42); test = that 12-31/07 tach theo thoi gian."""
    df = load(); df["Split0"] = df.Split
    pool = df.index[df.Split != "test"].values; nb = len(pool) // block + 1
    rng = np.random.RandomState(seed); ids = np.arange(nb); rng.shuffle(ids); vb = set(ids[:int(nb * val_frac)])
    blk = np.full(len(df), -1); blk[pool] = np.arange(len(pool)) // block
    df.loc[pool, "Split"] = np.where(np.isin(blk[pool], list(vb)), "val", "train")
    gap = df.Timestamp.diff().dt.total_seconds().div(60).fillna(1e9) > MAX_GAP_MIN
    df["segment"] = (gap | (df.Split != df.Split.shift())).cumsum()
    return df
