"""
Leakage-free split + windowing for GRU / LSTM on data_thang_6_7_merged.csv.

    train = synthetic 01-30/06   (block shuffle allowed ONLY here)
    val   = real 06-11/07        (model selection / early stopping)
    test  = real 12-31/07        (touched once, final report)

Rules enforced:
  - windows never cross a Split boundary or a logging gap (> MAX_GAP_MIN)
  - scaler is fit on train only
  - label thresholds (e.g. HealthScore 6.5 / 7.5) must be chosen on train (+val), never on test
"""
import numpy as np
import pandas as pd

MAX_GAP_MIN = 5

def load(path):
    df = pd.read_csv(path)
    df['Timestamp'] = pd.to_datetime(df['Timestamp'], format='%m/%d/%Y %H:%M')
    df = df.sort_values('Timestamp', kind='stable').reset_index(drop=True)
    gap = df.Timestamp.diff().dt.total_seconds().div(60).fillna(1e9) > MAX_GAP_MIN
    df['segment'] = (gap | (df.Split != df.Split.shift())).cumsum()
    assert set(df.loc[df.Split == 'test', 'Source']) == {'real'}
    assert set(df.loc[df.Split == 'train', 'Source']) == {'synthetic'}
    return df

def fit_scaler(df, features):
    tr = df.loc[df.Split == 'train', features]
    return tr.mean(), tr.std().replace(0, 1)

def make_windows(df, features, target, window=15, horizon=0, scaler=None):
    """target: column name. horizon=0 -> label at window end (classifier);
    horizon=k -> value k samples after window end (forecaster)."""
    mu, sd = scaler
    out = {}
    for split in ['train', 'val', 'test']:
        X, y = [], []
        for _, g in df[df.Split == split].groupby('segment'):
            a = ((g[features] - mu) / sd).to_numpy(np.float32); t = g[target].to_numpy()
            for i in range(len(g) - window - horizon + 1):
                X.append(a[i:i + window]); y.append(t[i + window - 1 + horizon])
        out[split] = (np.stack(X) if X else np.empty((0, window, len(features)), np.float32), np.array(y))
    return out

def block_shuffle_train(X, y, block=500, seed=42):
    idx = np.arange(len(X)); blocks = [idx[i:i + block] for i in range(0, len(idx), block)]
    np.random.default_rng(seed).shuffle(blocks)
    idx = np.concatenate(blocks); return X[idx], y[idx]

if __name__ == '__main__':
    df = load('data_thang_6_7_merged.csv')
    F = ['AirTemp(C)', 'AirHumidity(%)', 'SoilTemp(C)', 'SoilHumidity(%)', 'Light(lux)',
         'pH', 'N(mg/kg)', 'P(mg/kg)', 'K(mg/kg)', 'EC(uS/cm)']
    sc = fit_scaler(df, F)
    w = make_windows(df, F, 'SoilHumidity(%)', window=15, horizon=84, scaler=sc)   # ~60 min ahead
    for k, (X, y) in w.items():
        print(k, X.shape, y.shape)
