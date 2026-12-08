"""Fidelity check: synthetic June vs REAL calibration window (06-11/07 valid days).
The test set (12-31/07) is never used here."""
import sys, warnings; warnings.filterwarnings('ignore')
import pandas as pd, numpy as np, matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt
from sdmetrics.reports.single_table import QualityReport
out = sys.argv[1]
m = pd.read_csv(f'{out}/data_thang_6_7_merged.csv')
m['Timestamp'] = pd.to_datetime(m.Timestamp, format='%m/%d/%Y %H:%M'); m['Hour'] = m.Timestamp.dt.hour
C = list(m.columns[1:12])
r = m[(m.Split == 'val') & ~m.Timestamp.dt.day.isin([7, 8])]
s = m[m.Split == 'train']
assert not (m.Split == 'test').any() or (r.Timestamp < '2026-07-12').all()
q = QualityReport(); q.generate(r[C + ['Hour']].reset_index(drop=True), s[C + ['Hour']].reset_index(drop=True),
                               {'columns': {c: {'sdtype': 'numerical'} for c in C + ['Hour']}}, verbose=False)
print('Reference: real 06-11/07 (valid days), rows =', len(r))
print('SDMetrics overall:', round(q.get_score() * 100, 1)); print(q.get_properties().round(3).to_string())
cs = q.get_details('Column Shapes').round(3); print(cs.to_string())
cs.to_csv(f'{out}/sdmetrics_column_shapes.csv', index=False)
q.get_details('Column Pair Trends').round(3).to_csv(f'{out}/sdmetrics_pair_trends.csv', index=False)
ph = pd.concat([r.pH.round(1).value_counts(normalize=True).rename('real_06-11/07'),
                s.pH.round(1).value_counts(normalize=True).rename('synthetic_06')], axis=1).fillna(0).sort_index().round(4)
print('\npH distribution:\n', ph.to_string()); ph.to_csv(f'{out}/ph_distribution.csv')
print('distinct pH  real:', r.pH.nunique(), ' synthetic:', s.pH.nunique())
B, O, INK, MUTED = '#257de0', '#f47230', '#1f1f1f', '#8a8a8a'
plt.rcParams.update({'font.size': 9, 'axes.edgecolor': '#cfcfcf', 'xtick.color': MUTED, 'ytick.color': MUTED,
                     'axes.spines.top': False, 'axes.spines.right': False})
fig, ax = plt.subplots(3, 4, figsize=(13, 8)); ax = ax.ravel()
for i, c in enumerate(C):
    for d, col, lab in [(r, B, 'Thật 06–11/07 (vùng hiệu chỉnh)'), (s, O, 'Tổng hợp 01–30/06')]:
        g = d.groupby('Hour')[c]; mu = g.mean()
        ax[i].fill_between(mu.index, g.quantile(.1), g.quantile(.9), color=col, alpha=.12, lw=0)
        ax[i].plot(mu.index, mu, color=col, lw=2, label=lab)
    ax[i].set_title(c, color=INK, loc='left'); ax[i].set_xticks([0, 6, 12, 18, 23]); ax[i].grid(axis='y', color='#eeeeee')
ax[-1].axis('off'); h, l = ax[0].get_legend_handles_labels(); ax[-1].legend(h, l, loc='center', frameon=False, fontsize=10)
fig.suptitle('Chu kỳ ngày: trung bình theo giờ (dải mờ = phân vị 10–90%). Tập test 12–31/07 không dùng.', x=.01, ha='left', color=INK)
fig.tight_layout(); fig.savefig(f'{out}/so_sanh_chu_ky_ngay.png', dpi=140)
fig, ax = plt.subplots(6, 1, figsize=(13, 11), sharex=True)
for a, c in zip(ax, ['Battery(V)', 'Light(lux)', 'AirTemp(C)', 'SoilHumidity(%)', 'pH', 'EC(uS/cm)']):
    a.plot(s.Timestamp, s[c], '.', ms=1, color=O); a.set_ylabel(c); a.grid(axis='y', color='#eeeeee')
ax[0].set_title('Tháng 6 tổng hợp — chuỗi thời gian (khoảng trống = node tắt)', loc='left', color=INK)
fig.tight_layout(); fig.savefig(f'{out}/chuoi_thoi_gian_thang_6.png', dpi=130)
