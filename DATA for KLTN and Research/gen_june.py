"""
Physics-informed stochastic generator for synthetic June-2026 sensor data.

Leakage rule: EVERY data-derived parameter is estimated ONLY from real data in the
calibration window 06-11/07/2026 (excluding 07-08/07, RS485 fault days).
Real data 12-31/07 (test set) is never read by the calibration code.

Outputs carry Source (synthetic/real) and Split (train/val/test):
    train = synthetic 01-30/06, val = real 06-11/07, test = real 12-31/07

Usage:
    python -I gen_june.py july_raw.csv out_dir [--meteo open_meteo.csv] [--seed 2026]
"""
import argparse, json, os
import numpy as np
import pandas as pd

LAT, LON, TZ = 10.874173, 106.787961, 7
COLS = ['Battery(V)', 'Light(lux)', 'AirTemp(C)', 'AirHumidity(%)', 'SoilTemp(C)',
        'SoilHumidity(%)', 'pH', 'N(mg/kg)', 'P(mg/kg)', 'K(mg/kg)', 'EC(uS/cm)']
TARGET_TOTAL = 53179
CALIB_END = pd.Timestamp('2026-07-12 00:00')          # test set starts here
FAULT_DAYS = ['2026-07-07', '2026-07-08']             # RS485 moisture ingress

# --------------------------------------------------------------------------- utils
def ema(x, tau, x0=None):
    a = 1.0 - np.exp(-1.0 / tau)
    y = np.empty(len(x)); y[0] = x[0] if x0 is None else x0
    for i in range(1, len(x)):
        y[i] = y[i - 1] + a * (x[i] - y[i - 1])
    return y

def ar1(n, phi, sd, rng):
    e = rng.normal(0, sd * np.sqrt(1 - phi ** 2), n)
    y = np.empty(n); y[0] = rng.normal(0, sd)
    for i in range(1, n):
        y[i] = phi * y[i - 1] + e[i]
    return y

def hysteresis_quantize(x, step, thr):
    out = np.empty(len(x)); cur = np.round(x[0] / step) * step
    for i, v in enumerate(x):
        if abs(v - cur) > thr * step:
            cur = np.round(v / step) * step
        out[i] = cur
    return out

def solar_sin_elev(t):
    doy = t.dayofyear.values
    mod = (t.hour * 60 + t.minute).values
    decl = np.radians(23.44) * np.sin(2 * np.pi * (284 + doy) / 365)
    B = 2 * np.pi * (doy - 81) / 364
    eot = 9.87 * np.sin(2 * B) - 7.53 * np.cos(B) - 1.5 * np.sin(B)
    ha = np.radians(((mod + 4 * (LON - 15 * TZ) + eot) / 60 - 12) * 15)
    lat = np.radians(LAT)
    return np.sin(lat) * np.sin(decl) + np.cos(lat) * np.cos(decl) * np.cos(ha)

def ocv_cell(soc):
    s = np.array([0, 5, 10, 20, 30, 40, 50, 60, 70, 80, 90, 100]) / 100
    v = np.array([3.00, 3.30, 3.45, 3.55, 3.62, 3.68, 3.73, 3.80, 3.88, 3.96, 4.06, 4.18])
    return np.interp(soc, s, v)

def fmt(x):
    s = f'{x:.2f}'.rstrip('0').rstrip('.')
    return '0' if s in ('-0', '') else s

def segments(df, gap_min=30):
    return (df.Timestamp.diff().dt.total_seconds() > gap_min * 60).cumsum()

# --------------------------------------------------------------------- calibration
def load_july(path):
    df = pd.read_csv(path)
    df['Timestamp'] = pd.to_datetime(df['Timestamp'], format='%m/%d/%Y %H:%M')
    bad = (df[COLS] < 0).any(axis=1)
    return df[~bad].reset_index(drop=True), int(bad.sum())

def calibrate(july):
    """Uses ONLY 06-11/07 valid days. Returns parameters + provenance."""
    w = july[july.Timestamp < CALIB_END]
    v = w[~w.Timestamp.dt.date.astype(str).isin(FAULT_DAYS)].reset_index(drop=True)
    seg = segments(v)
    cal = {'calib_rows': len(v), 'calib_days': sorted(v.Timestamp.dt.date.astype(str).unique().tolist()),
           'calib_last_timestamp': str(v.Timestamp.max())}
    assert v.Timestamp.max() < CALIB_END

    # logging interval: P(two samples in same minute) = 1 - dt/60
    d = v.Timestamp.diff().dt.total_seconds()[seg == seg.shift()]
    cal['sample_dt_s'] = float(60 * (1 - (d == 0).mean()))

    # light scale and enclosure heating  AirTemp ~ diurnal harmonics + c * EMA(lux, tau)
    cal['lux_p995'] = float(v['Light(lux)'].quantile(.995))
    h = (v.Timestamp.dt.hour + v.Timestamp.dt.minute / 60).values
    best = None
    for tau_min in [10, 20, 30, 45, 60]:
        e = np.concatenate([ema(g['Light(lux)'].values, tau_min * 60 / cal['sample_dt_s'])
                            for _, g in v.groupby(seg)])
        X = np.c_[np.ones(len(v)), e, np.cos(2 * np.pi * h / 24), np.sin(2 * np.pi * h / 24),
                  np.cos(4 * np.pi * h / 24), np.sin(4 * np.pi * h / 24)]
        coef, res, *_ = np.linalg.lstsq(X, v['AirTemp(C)'].values, rcond=None)
        r2 = 1 - np.var(v['AirTemp(C)'].values - X @ coef) / np.var(v['AirTemp(C)'].values)
        if best is None or r2 > best[2]: best = (tau_min, coef[1], r2)
    cal['heat_tau_min'], cal['heat_c_per_lux'], cal['heat_r2'] = best

    cal['rh_poly'] = np.polyfit(v['AirTemp(C)'], v['AirHumidity(%)'], 2).tolist()
    res = v['AirHumidity(%)'] - np.polyval(cal['rh_poly'], v['AirTemp(C)'])
    cal['rh_res_sd'] = float(res[v['AirHumidity(%)'] < 99].std())

    best = None
    for tau in [60, 90, 120, 150, 180, 240]:
        xs, ys = [], []
        for _, g in v.groupby(seg):
            if len(g) < 400: continue
            e = ema(g['AirTemp(C)'].values, tau * 60 / cal['sample_dt_s'])
            xs.append(e[200:]); ys.append(g['SoilTemp(C)'].values[200:])
        x, y = np.concatenate(xs), np.concatenate(ys)
        p = np.polyfit(x, y, 1); r2 = 1 - np.var(y - np.polyval(p, x)) / np.var(y)
        if best is None or r2 > best[2]: best = (tau, p.tolist(), r2)
    cal['soilT_tau'], cal['soilT_poly'], cal['soilT_r2'] = best

    # soil-moisture drying: -dθ/dt = (k_n + k_d * lux/lux_p995) * (θ - θr), event-free minutes
    m = v.set_index('Timestamp')[['SoilHumidity(%)', 'Light(lux)']].resample('1min').mean().dropna()
    m['slope'] = m['SoilHumidity(%)'].rolling(30, center=True).mean().diff()
    m = m.dropna(); m = m[m.slope.abs() < 0.03]
    theta_r = 14.0
    X = np.c_[(m['SoilHumidity(%)'] - theta_r), (m['SoilHumidity(%)'] - theta_r) * m['Light(lux)'] / cal['lux_p995']]
    k = np.linalg.lstsq(X, -m.slope.values, rcond=None)[0]
    cal['theta_r'] = theta_r
    cal['k_night_per_min'] = float(np.clip(k[0], 2e-5, 5e-4))
    cal['k_day_per_min'] = float(np.clip(k[1], 1e-4, 2e-3))
    cal['theta_median'] = float(v['SoilHumidity(%)'].median())

    cal['ec_median'] = float(v['EC(uS/cm)'].median())
    for c in ['N(mg/kg)', 'P(mg/kg)']:
        cal[c] = np.polyfit(v['EC(uS/cm)'], v[c], 1).tolist()
    X = np.c_[np.ones(len(v)), v['EC(uS/cm)'], v['SoilHumidity(%)']]
    cal['K(mg/kg)'] = np.linalg.lstsq(X, v['K(mg/kg)'].values, rcond=None)[0].tolist()

    # pH: baseline = mode, plus upward excursions (events) observed in valid data
    ph = v['pH'].round(1)
    cal['ph_base'] = float(ph.mode()[0])
    above = (ph > cal['ph_base'] + 0.05).astype(int)
    runs = above.groupby((above != above.shift()).cumsum())
    ev = [(g.size, (ph[g.index].max() - cal['ph_base'])) for _, g in runs if g.iloc[0] == 1]
    days = v.Timestamp.dt.date.nunique()
    cal['ph_frac_above_base'] = float(above.mean())
    mean_len_min = np.mean([s_ for s_, _ in ev]) * cal['sample_dt_s'] / 60
    cal['ph_events_per_day'] = cal['ph_frac_above_base'] * 1440 / mean_len_min   # occupancy-matched rate
    cal['ph_event_amps'] = [round(float(a), 2) for _, a in ev]                       # empirical bootstrap pool
    cal['ph_event_lens_min'] = [round(float(s * cal['sample_dt_s'] / 60), 1) for s, _ in ev]
    cal['ph_target_dist'] = ph.value_counts(normalize=True).round(4).to_dict()

    cal['batt_adc_k'] = float(v['Battery(V)'].quantile(.999) / 12.6)
    cal['batt_sag_rate'] = float(((v['Battery(V)'] - v['Battery(V)'].rolling(15, center=True).median()) < -0.4).mean())
    return cal

# ------------------------------------------------------------------ weather driver
def stochastic_weather(days, rng):
    """Daily Markov weather (S/P/O) from HCMC June rainy-season climatology."""
    P = np.array([[0.45, 0.40, 0.15], [0.25, 0.45, 0.30], [0.15, 0.45, 0.40]])
    st = [1]
    for _ in range(days - 1):
        st.append(rng.choice(3, p=P[st[-1]]))
    W = []
    for s in st:
        d = dict(state=int(s))
        d['base'] = [rng.uniform(.82, 1.0), rng.uniform(.55, .82), rng.uniform(.18, .45)][s]
        d['cloud_frac'] = [.08, .35, .7][s]
        d['tmin'] = rng.normal(25.3, 0.6)
        d['tmax'] = rng.normal([33.6, 32.2, 29.8][s], 0.8)
        d['rain'] = []
        if rng.random() < [0.15, 0.55, 0.85][s]:
            for _ in range(1 if rng.random() < 0.75 else 2):
                start = rng.normal(15.8, 2.2) if rng.random() < 0.8 else rng.uniform(0, 6)
                dur = rng.uniform(20, 70) if s == 0 else rng.uniform(30, 150)
                depth = rng.uniform(2, 5) if s == 0 else rng.uniform(5, 15)
                d['rain'].append((float(np.clip(start, 0, 23)), dur, depth))
        W.append(d)
    return W

def meteo_weather(path, t):
    raw = open(path, encoding='utf-8').read().splitlines()
    hdr = next(i for i, l in enumerate(raw) if l.startswith('time'))
    m = pd.read_csv(path, skiprows=hdr); m['time'] = pd.to_datetime(m['time'])
    m = m.set_index('time').reindex(t.floor('h'))
    def col(prefix):
        c = [k for k in m.columns if k.startswith(prefix)]
        return m[c[0]].interpolate().bfill().ffill().values if c else None
    return dict(temp=col('temperature_2m'), precip=col('precipitation'), sw=col('shortwave_radiation'))

# ---------------------------------------------------------------------- simulation
def simulate(cal, rng, meteo=None):
    t = pd.date_range('2026-06-01', '2026-07-01', freq='1min', inclusive='left')
    n, days = len(t), 30
    hod = (t.hour + t.minute / 60).values
    day = ((t - t[0]).days).values
    sel = solar_sin_elev(t)
    W = stochastic_weather(days, rng)

    base = np.array([W[d]['base'] for d in day]); cf = np.array([W[d]['cloud_frac'] for d in day])
    cloud = np.zeros(n, bool); on = False
    for i in range(n):
        p_on = cf[i] / 7.0 / max(1 - cf[i], .05)
        on = (rng.random() > 1 / 7.0) if on else (rng.random() < p_on)
        cloud[i] = on
    depth = ema(rng.uniform(.25, .6, n), 3)
    trans = base * np.where(cloud, depth, 1.0) * np.exp(ar1(n, .9, .07, rng))
    conv = np.array([W[d]['state'] for d in day]) > 0
    trans *= np.where(conv & (hod > 13), 1 - 0.25 * np.clip((hod - 13) / 3, 0, 1), 1)
    rain_rate = np.zeros(n)
    for d, w in enumerate(W):
        for (st, dur, dep) in w['rain']:
            i0 = d * 1440 + int(st * 60); i1 = min(n, i0 + int(dur))
            rain_rate[i0:i1] = dep / max(1, i1 - i0)
    raining = rain_rate > 0
    trans = ema(np.clip(np.where(raining, trans * 0.15, trans), 0.03, 1.05), 2)
    if meteo is not None and meteo['sw'] is not None:
        cs = 1000 * np.clip(sel, 0, None) ** 1.15
        kt = pd.Series(np.where(cs > 50, meteo['sw'] / np.maximum(cs, 1), np.nan)).interpolate().bfill().ffill().clip(.05, 1.05).values
        trans = ema(kt * np.where(cloud, depth, 1) ** .5 * np.exp(ar1(n, .9, .05, rng)), 2)
        if meteo['precip'] is not None:
            rain_rate = meteo['precip'] * 0.9 / 60; raining = rain_rate > 0.002

    lux = np.clip(sel + 0.02, 0, None) ** 1.25 * trans
    lux = np.where(sel < -0.02, 0.0, lux)
    lux *= cal['lux_p995'] / np.quantile(lux, .995)           # scale to calibration window
    lux_ref = cal['lux_p995']

    shape_h = np.array([.10, .07, .04, .02, 0, 0, .05, .2, .4, .58, .73, .85, .94, 1, .98,
                        .9, .77, .6, .45, .35, .27, .21, .17, .13, .10])
    shape = np.interp(hod, np.arange(25), shape_h)
    centers = np.arange(days) * 1440 + 720
    tmin = np.interp(np.arange(n), centers, [w['tmin'] for w in W])
    tmax = np.interp(np.arange(n), centers, [w['tmax'] for w in W])
    tamb = tmin + (tmax - tmin) * shape
    if meteo is not None and meteo['temp'] is not None:
        tamb = ema(meteo['temp'], 30)
    cool = np.zeros(n); c = 0.0; kc = np.exp(-1 / 120)
    for i in range(n):
        c = max(c * kc, 3.0) if raining[i] else c * kc
        cool[i] = c
    tamb = tamb - cool + ar1(n, .997, .6, rng)
    airT = tamb + ema(cal['heat_c_per_lux'] * lux, cal['heat_tau_min'])

    wet = ema(raining.astype(float), 90)
    airRH = np.clip(np.polyval(cal['rh_poly'], airT) + ar1(n, .998, cal['rh_res_sd'] * .8, rng) + 18 * wet, 30, 99.99)

    b, a = cal['soilT_poly']
    soilT = a + b * ema(airT, cal['soilT_tau'], x0=airT[:600].mean()) + ar1(n, .999, .1, rng)

    irr = np.zeros(n); fert_t = []
    irr_p = np.where((np.arange(days) // 7) % 2 == 0, 0.65, 0.25)
    rain_day = [len(w['rain']) > 0 for w in W]
    for d in range(days):
        if not rain_day[d] and rng.random() < irr_p[d]:
            st = rng.uniform(6.5, 8.0) if rng.random() < .5 else rng.uniform(16.5, 18.0)
            i0 = d * 1440 + int(st * 60); dur = int(rng.uniform(15, 30))
            irr[i0:i0 + dur] = rng.uniform(7, 13) / dur
    for d in sorted(rng.choice(np.arange(5, 26), 2, replace=False)):
        i0 = d * 1440 + int(rng.uniform(7, 8) * 60); fert_t.append(i0)
        irr[i0:i0 + 25] = rng.uniform(5, 8) / 25
    theta = np.empty(n); th = cal['theta_median']; fast = 0.0
    for i in range(n):
        inflow = rain_rate[i] + irr[i]
        k = cal['k_night_per_min'] + cal['k_day_per_min'] * lux[i] / lux_ref
        th = min(th + inflow * 0.7 - k * (th - cal['theta_r']), 64)
        fast = fast * np.exp(-1 / 180) + inflow * 0.3
        theta[i] = th + fast
    theta = theta + ar1(n, .99, .08, rng)

    eb = ema(cal['ec_median'] + np.cumsum(rng.normal(0, 12 / np.sqrt(1440), n)), 600)
    fert = np.zeros(n)
    for i0 in fert_t:
        tt = np.arange(n - i0); amp = rng.uniform(80, 150)
        fert[i0:] += amp * (1 - np.exp(-tt / 40)) * np.exp(-tt / (2.5 * 1440))
    ec_lat = eb + 1.3 * (theta - cal['theta_median']) + fert + ar1(n, .999, 1.5, rng)
    ec = hysteresis_quantize(np.clip(ec_lat, 600, 1300), 1, 0.75)
    N = hysteresis_quantize(np.polyval(cal['N(mg/kg)'], ec_lat), 1, 0.7)
    Pp = hysteresis_quantize(np.polyval(cal['P(mg/kg)'], ec_lat), 1, 0.7)
    kk = cal['K(mg/kg)']
    K = hysteresis_quantize(kk[0] + kk[1] * ec_lat + kk[2] * theta + ar1(n, .9995, 1.0, rng), 1, 0.7)

    # pH: baseline + Poisson upward excursions (rate, amplitude, duration from calib window)
    ph_lat = np.full(n, cal['ph_base']) + ar1(n, .9999, .015, rng)
    n_ev = rng.poisson(cal['ph_events_per_day'] * days)
    for i0 in rng.integers(0, n, n_ev):
        j = rng.integers(len(cal['ph_event_amps']))
        amp = cal['ph_event_amps'][j] * rng.uniform(.85, 1.15)
        L = min(n - i0, max(1, int(cal['ph_event_lens_min'][j] * rng.uniform(.7, 1.3))))
        ramp = np.minimum(1, np.arange(L) / max(1, L * .2)) * np.minimum(1, (L - np.arange(L)) / max(1, L * .3))
        ph_lat[i0:i0 + L] += amp * ramp
    ph_max = cal['ph_base'] + max(cal['ph_event_amps']) + 0.04
    ph = hysteresis_quantize(np.clip(ph_lat, cal['ph_base'] - 0.15, ph_max), 0.1, 0.55)

    C_ah, R_int, I_load = 5.2, 0.18, 0.125                  # 3S2P 18650, 10 W panel, LM2596 CC/CV, BMS
    soc = 0.72; V_true = np.empty(n); bms_off = np.zeros(n, bool); off = False
    for i in range(n):
        v_ocv = 3 * ocv_cell(soc)
        i_chg = 10.0 * lux[i] / lux_ref * 0.95 * 0.85 / max(v_ocv, 9)
        if v_ocv > 12.45: i_chg *= max(0.0, (12.6 - v_ocv) / 0.15)
        i_l = 0.0 if off else I_load
        soc = float(np.clip(soc + (i_chg - i_l) / 60 / C_ah, 0, 1))
        off = (soc < 0.03) or (off and soc < 0.12)
        bms_off[i] = off
        V_true[i] = min(12.6, 3 * ocv_cell(soc) + (i_chg - i_l) * R_int)
    batt = cal['batt_adc_k'] * V_true

    return dict(t=t, sel=sel, lux=lux, airT=airT, airRH=airRH, soilT=soilT, theta=theta,
                ec=ec, N=N, P=Pp, K=K, ph=ph, batt=batt, bms_off=bms_off), W

# ------------------------------------------------------------- outages & sampling
def outage_mask(t, rng):
    n = len(t); m = np.zeros(n, bool)
    m[: int(rng.uniform(8.3, 9.3) * 60)] = True
    for d in range(30):
        if rng.random() < 0.42:
            s = d * 1440 + int(rng.uniform(15.8, 21.8) * 60)
            e = (d + 1) * 1440 + int(np.clip(rng.normal(9.0, .55), 7.8, 11.5) * 60)
            m[s:min(e, n)] = True
        if rng.random() < 0.12:
            s = d * 1440 + int(rng.uniform(9, 15) * 60); m[s:s + int(rng.uniform(30, 90))] = True
    d0 = int(rng.integers(12, 18))
    s = d0 * 1440 + int(rng.uniform(15.5, 17.5) * 60)
    m[s:(d0 + int(rng.integers(2, 4))) * 1440 + int(rng.uniform(8.3, 9.5) * 60)] = True
    return m

def build(lat, mask, cal, rng, n_target):
    n_min = len(lat['t'])
    ts = np.cumsum(rng.normal(cal['sample_dt_s'], 1.5, int(n_min * 60 / cal['sample_dt_s']) + 10))
    mi = (ts[ts < n_min * 60] // 60).astype(int)
    mi = mi[~mask[mi] & ~lat['bms_off'][mi]]
    if len(mi) < n_target: return None
    mi = mi[:n_target]
    if lat['t'][mi[-1]] < pd.Timestamp('2026-06-29 08:00'): return None
    m = len(mi)
    out = pd.DataFrame({'Timestamp': lat['t'][mi]})
    out['Light(lux)'] = np.round(lat['lux'][mi] * np.exp(rng.normal(0, .12, m)) * 12) / 12
    b = lat['batt'][mi] + rng.normal(0, .045, m)
    sag = rng.random(m) < cal['batt_sag_rate']
    out['Battery(V)'] = np.round(np.where(sag, b - rng.uniform(.4, 3.2, m), b), 2)
    out['AirTemp(C)'] = np.round(lat['airT'][mi] + rng.normal(0, .06, m), 2)
    out['AirHumidity(%)'] = np.round(np.clip(lat['airRH'][mi] + rng.normal(0, .5, m), 30, 99.99), 2)
    out['SoilTemp(C)'] = np.round(hysteresis_quantize(lat['soilT'][mi], .1, .6), 1)
    out['SoilHumidity(%)'] = np.round(np.clip(lat['theta'][mi] + rng.normal(0, .06, m), 15, 70), 1)
    out['pH'] = np.round(lat['ph'][mi], 1)
    for c, k in [('N(mg/kg)', 'N'), ('P(mg/kg)', 'P'), ('K(mg/kg)', 'K'), ('EC(uS/cm)', 'ec')]:
        out[c] = lat[k][mi].astype(int)
    return out[['Timestamp'] + COLS]

def write_csv(df, path):
    o = pd.DataFrame({'Timestamp': [f'{x.month}/{x.day}/{x.year} {x.hour}:{x.minute:02d}' for x in df.Timestamp]})
    for c in COLS:
        o[c] = [fmt(v) for v in df[c]]
    for c in ['Source', 'Split']:
        if c in df: o[c] = df[c].values
    o.to_csv(path, index=False)

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('july'); ap.add_argument('out')
    ap.add_argument('--meteo'); ap.add_argument('--seed', type=int, default=2026)
    a = ap.parse_args(); os.makedirs(a.out, exist_ok=True)
    july, nbad = load_july(a.july)
    n_target = TARGET_TOTAL - len(july)
    cal = calibrate(july)
    json.dump(cal, open(f'{a.out}/calibration_params.json', 'w'), indent=1, default=float)
    print(f'July clean rows: {len(july)} (removed {nbad}); June target: {n_target}')
    print('calibration days:', cal['calib_days'], '| rows:', cal['calib_rows'])
    rng = np.random.default_rng(a.seed)
    t = pd.date_range('2026-06-01', '2026-07-01', freq='1min', inclusive='left')
    lat, W = simulate(cal, rng, meteo_weather(a.meteo, t) if a.meteo else None)
    for k in range(500):
        june = build(lat, outage_mask(t, np.random.default_rng(a.seed * 1000 + k)), cal, rng, n_target)
        if june is not None: break
    assert june is not None
    june['Source'] = 'synthetic'; june['Split'] = 'train'
    jl = july.copy(); jl['Source'] = 'real'
    jl['Split'] = np.where(jl.Timestamp < CALIB_END, 'val', 'test')
    merged = pd.concat([june, jl], ignore_index=True)
    write_csv(june, f'{a.out}/data_thang_6_synthetic.csv')
    write_csv(merged, f'{a.out}/data_thang_6_7_merged.csv')
    pd.DataFrame([{'date': f'2026-06-{i+1:02d}', 'weather_state': 'SPO'[w['state']],
                   'rain_events': len(w['rain']), 'tmin': round(w['tmin'], 1), 'tmax': round(w['tmax'], 1)}
                  for i, w in enumerate(W)]).to_csv(f'{a.out}/june_weather_driver.csv', index=False)
    print('June rows:', len(june), '| merged:', len(merged), '|', merged.groupby(['Split', 'Source']).size().to_dict())

if __name__ == '__main__':
    main()
