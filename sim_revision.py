# -*- coding: utf-8 -*-
"""Supplementary Code S1, part 3b (revision of 17 December 2026).

  B1. Statistics of the closed-loop Monte Carlo comparison (extended.closed_loop, 400 paired runs):
      mean, SD, median, IQR, min-max, bootstrap 95% CI of the mean, paired differences of S5 against
      S1-S4 with bootstrap 95% CI and Wilcoxon signed-rank tests (ablation study).
  B2. Extended sensitivity: hysteresis band width, number of measurement points per zone.
  B3. Fault injection on synthetic logs with known ground truth: twelve sensor, data, communication,
      controller, configuration and actuator faults; detection by each record-level screen and false
      alarms on fault-free logs; precision, recall and F1 of the combined screens.
  B4. Robustness of record-level verification to the logging interval and to missing records:
      verification coverage and detection rate of seeded implementation faults.
Run:  python sim_revision.py          (needs checks.py and extended.py in the same folder)
"""
import json, sys, time
import numpy as np
from scipy import stats
import checks as K
import extended as E

sys.stdout.reconfigure(encoding='utf-8')
TL, TU = K.TL, K.TU
OUT = {}


# ------------------------------------------------------------------ B1. statistics of Table 9
def boot_ci(x, n=5000, seed=3):
    rng = np.random.default_rng(seed); x = np.asarray(x, float)
    b = rng.choice(x, (n, len(x)), replace=True).mean(1)
    return float(np.percentile(b, 2.5)), float(np.percentile(b, 97.5))


def b1_stats():
    summ, raw = E.closed_loop()
    names = list(raw)
    S5 = raw[names[4]]
    desc = {}
    for n in names:
        desc[n] = {}
        for k, v in raw[n].items():
            v = np.asarray(v, float)
            desc[n][k] = dict(mean=float(v.mean()), sd=float(v.std(ddof=1)), median=float(np.median(v)),
                              q1=float(np.percentile(v, 25)), q3=float(np.percentile(v, 75)),
                              min=float(v.min()), max=float(v.max()), ci=boot_ci(v))
    pair = {}
    for n in names[:4]:
        pair[n] = {}
        for k in S5:
            d = np.asarray(S5[k], float) - np.asarray(raw[n][k], float)
            if np.allclose(d, 0):
                pair[n][k] = dict(mean_diff=0.0, ci=(0.0, 0.0), p=None, n_nonzero=0); continue
            w = stats.wilcoxon(d, zero_method='wilcox')
            pair[n][k] = dict(mean_diff=float(d.mean()), ci=boot_ci(d), p=float(w.pvalue),
                              n_nonzero=int((d != 0).sum()))
    for n in names:
        print('B1', n, {k: round(v['mean'], 3) for k, v in desc[n].items()})
    for n in pair:
        print('B1 S5 -', n, {k: (round(v['mean_diff'], 3), v['p']) for k, v in pair[n].items()})
    return desc, pair, {n: {k: np.asarray(v).tolist() for k, v in raw[n].items()} for n in names}


# ------------------------------------------------------------------ closed-loop core with parameters
def environment(rng, runs, days, steps, dt, npts, sd_off, sd_noise):
    off = rng.normal(0, sd_off, (runs, npts))
    g = rng.uniform(1.55, 10.05, runs)
    dday = rng.uniform(1.05, 3.10, (runs, days))
    dnight = rng.uniform(0.19, 0.34, (runs, days))
    rain = np.zeros((runs, steps), bool); rrate = np.zeros((runs, steps))
    for r in range(runs):
        t = rng.exponential(7 * 24)
        while t < days * 24:
            dur = rng.uniform(1, 3); a = int(t / dt); b = min(steps, int((t + dur) / dt))
            rain[r, a:b] = True; rrate[r, a:b] = rng.uniform(5, 15)
            t += dur + rng.exponential(7 * 24)
    noise = rng.normal(0, sd_noise, (runs, steps, npts))
    return off, g, dday, dnight, rain, rrate, noise


def closed_loop_param(tl=65.0, tu=85.0, npts=4, runs=200, days=30, dt_min=5, sd_off=5.0, sd_noise=1.0, seed=21):
    """Proposed rule S5 (zone mean of npts points, hysteresis [tl, tu], rain override)."""
    rng = np.random.default_rng(seed)
    steps = int(days * 24 * 60 / dt_min); dt = dt_min / 60.0
    off, g, dday, dnight, rain, rrate, noise = environment(rng, runs, days, steps, dt, npts, sd_off, sd_noise)
    th = np.full(runs, 75.0); u = np.zeros(runs, bool)
    starts = np.zeros(runs); on = np.zeros(runs); below = np.zeros(runs); above = np.zeros(runs)
    for k in range(steps):
        hour = (k * dt) % 24; day = int(k * dt // 24)
        x = (th[:, None] + off + noise[:, k, :]).mean(1)
        new = np.where(x < tl, True, np.where(x > tu, False, u)) & ~rain[:, k]
        starts += (new & ~u); u = new; on += u * dt
        decl = np.where((hour >= 8) & (hour < 20), dday[:, day], dnight[:, day])
        th = np.clip(th + dt * (np.where(u, g, -decl) + rrate[:, k]), 0, 100)
        below += (th < TL) * dt; above += (th > TU) * dt
    H = days * 24
    return dict(starts=float((starts / days).mean()), pump_h=float((on / days).mean()),
                below=float((100 * below / H).mean()), above=float((100 * above / H).mean()))


def b2_sensitivity():
    out = {'band': [], 'points': []}
    for w in (0, 5, 10, 15, 20):                       # band width around the cotton midpoint 75 %
        r = closed_loop_param(tl=75 - w / 2, tu=75 + w / 2)
        out['band'].append(dict(width=w, **r)); print('B2 band', w, r)
    for n in (1, 2, 4, 8):
        r = closed_loop_param(npts=n)
        out['points'].append(dict(n=n, **r)); print('B2 points', n, r)
    return out


# ------------------------------------------------------------------ B3/B4. synthetic logs with known faults
def decide(variant, x, R, up, tl, tu):
    if variant == 'M1':   new = np.where(x < tl, True, False)                         # hold branch removed
    elif variant == 'M7': new = np.where(x < tl, True, False)                         # band forced closed
    elif variant == 'M8': new = np.where(x > tu, False, True)                         # band forced open
    elif variant == 'thrL+1': new = np.where(x < tl + 1, True, np.where(x > tu, False, up))
    elif variant == 'thrU-1': new = np.where(x < tl, True, np.where(x > tu - 1, False, up))
    elif variant == 'config': new = np.where(x < 70.0, True, np.where(x > 85.0, False, up))
    else: new = np.where(x < tl, True, np.where(x > tu, False, up))
    if variant != 'M4': new = new & ~R
    return new


def simulate(variant='spec', fault=None, runs=100, days=30, dt_min=5, log_min=15, seed=5, npts=4):
    """Closed loop of one zone with the controller variant; returns per-run logs at log_min minutes.
    Each record: t (h), node readings (npts, NaN if lost), zone mean used, rain now, rain since the
    previous record (latched), logged valve state."""
    rng = np.random.default_rng(seed)
    steps = int(days * 24 * 60 / dt_min); dt = dt_min / 60.0
    off, g, dday, dnight, rain, rrate, noise = environment(rng, runs, days, steps, dt, npts, 5.0, 1.0)
    k0 = (rng.uniform(3 * 24, (days - 8) * 24, runs) / dt).astype(int)    # fault onset step per run
    th = np.full(runs, 75.0); u = np.zeros(runs, bool)
    every = log_min // dt_min
    nlog = steps // every
    L_t = np.zeros(nlog); L_x = np.zeros((runs, nlog, npts)); L_m = np.zeros((runs, nlog))
    L_R = np.zeros((runs, nlog), bool); L_RL = np.zeros((runs, nlog), bool); L_u = np.zeros((runs, nlog), bool)
    latch = np.zeros(runs, bool); stuck = np.full(runs, np.nan); j = 0
    for k in range(steps):
        hour = (k * dt) % 24; day = int(k * dt // 24)
        x = th[:, None] + off + noise[:, k, :]
        act = k >= k0
        if fault == 'stuck':
            stuck = np.where(k == k0, x[:, 0], stuck); x[:, 0] = np.where(act, stuck, x[:, 0])
        elif fault == 'bias':
            x[:, 0] = x[:, 0] + np.where(act, 15.0, 0.0)
        elif fault == 'random':
            hit = rng.random((runs, npts)) < 0.01
            x = np.where(hit, rng.uniform(0, 100, (runs, npts)), x)
        elif fault == 'packetloss':
            x = np.where(rng.random((runs, npts)) < 0.10, np.nan, x)
        x = np.clip(x, 0, 100)                           # the converted reading saturates at 0 and 100 %
        xm = np.nanmean(x, 1)
        R = rain[:, k]
        up = u.copy()
        if fault == 'restart':
            up = np.where(k == k0, False, up)
        new = decide('config' if fault == 'config' else variant, xm, R, up, TL, TU)
        logged = up if variant == 'M22' else new
        u = new
        phys = u & ~act if fault == 'actuator' else u
        latch |= R
        if k % every == every - 1:
            L_t[j] = (k + 1) * dt; L_x[:, j] = x; L_m[:, j] = xm; L_R[:, j] = R; L_RL[:, j] = latch; L_u[:, j] = logged
            latch[:] = False; j += 1
        decl = np.where((hour >= 8) & (hour < 20), dday[:, day], dnight[:, day])
        th = np.clip(th + dt * (np.where(phys, g, -decl) + rrate[:, k]), 0, 100)
    logs = []
    for r in range(runs):
        logs.append(dict(t=L_t.copy(), x=L_x[r], m=L_m[r], R=L_R[r], RL=L_RL[r], u=L_u[r], k0_h=k0[r] * dt))
    return logs


def subsample(log, factor):
    """Coarser logging: keep every factor-th record; the rain latch covers the whole block."""
    n = len(log['t']) // factor * factor
    sel = np.arange(factor - 1, n, factor)
    RL = log['RL'][:n].reshape(-1, factor).any(1)
    return dict(t=log['t'][sel], x=log['x'][sel], m=log['m'][sel], R=log['R'][sel], RL=RL, u=log['u'][sel])


def drop(log, frac, rng):
    keep = np.sort(rng.choice(len(log['t']), int(round(len(log['t']) * (1 - frac))), replace=False))
    out = {k: (v[keep] if isinstance(v, np.ndarray) and v.shape[:1] == log['t'].shape else v) for k, v in log.items()}
    # a lost record also loses its rain latch; the next kept record does not know about it
    return out


def log_faults(log, kind, rng):
    t = log['t'].copy(); idx = np.arange(len(t))
    if kind == 'missing':
        return drop(log, 0.20, rng)
    if kind == 'duplicate':
        d = rng.choice(len(t), max(1, len(t) // 20), replace=False)
        idx = np.sort(np.concatenate([idx, d]))
    elif kind == 'outoforder':
        for a in rng.choice(np.arange(1, len(t) - 2), 3, replace=False): idx[a], idx[a + 1] = idx[a + 1], idx[a]
    elif kind == 'outage':
        a = rng.uniform(3 * 24, 20 * 24); keep = (t < a) | (t > a + 72); idx = idx[keep]
    out = {k: (v[idx] if isinstance(v, np.ndarray) and v.shape[:1] == log['t'].shape else v) for k, v in log.items()}
    if kind == 'timestamp':
        out['t'] = out['t'].copy(); a = int(rng.integers(10, len(t) - 10)); out['t'][a:] -= 2.0
    return out



# ------------------------------------------------------------------ interval-feasibility condition
G_MAX, D_DAY, D_NIGHT = 10.05, 3.10, 0.34        # largest rates observed in the field (Table 5), pp/h
_TG = np.arange(0, 24 * 40 + 1e-9, 0.01)
_RATE = np.where(((_TG % 24) >= 8) & ((_TG % 24) < 20), D_DAY, D_NIGHT)
_CUM = np.concatenate([[0.0], np.cumsum(_RATE[:-1] * 0.01)])   # largest possible cumulative decline


def cum_decl(t): return np.interp(t, _TG, _CUM)


def change_feasible(th0, th1, s, t0, t1, tl, tu, delta):
    """True if the zone mean could have crossed the threshold that changes state s between the two
    records and reached th1 at t1, given the largest rise and decline rates (no rain)."""
    if s == 0:
        need_down = th0 - (tl + delta)
        if need_down <= 0: return True
        target = cum_decl(t0) + need_down
        if target > cum_decl(t1): return False
        tau = float(np.interp(target, _CUM, _TG))
        return G_MAX * (t1 - tau) >= max(0.0, th1 - (tl + delta))
    need_up = (tu - delta) - th0
    if need_up <= 0: return True
    tau = t0 + need_up / G_MAX
    if tau > t1: return False
    return cum_decl(t1) - cum_decl(tau) >= max(0.0, (tu - delta) - th1)

# ------------------------------------------------------------------ record-level screens
def screens(log, dt_nom, tl=TL, tu=TU, delta_b=3.0):
    t, x, m, R, RL, u = log['t'], log['x'], log['m'], log['R'], log['RL'], log['u']
    dts = np.diff(t)
    res = {}
    res['completeness'] = bool((dts > 1.5 * dt_nom).any() or np.isnan(x).any())
    res['validity'] = bool(((x < 0) | (x > 100)).any())
    res['uniqueness'] = bool(len(np.unique(t)) < len(t))
    res['temporal'] = bool((dts <= 0).any())
    # plausibility: change of a node reading faster than the largest physical rate (rain 15 + irrigation
    # 10.05 pp/h) plus 4 sigma of the reading noise
    with np.errstate(invalid='ignore'):
        dx = np.abs(np.diff(x, axis=0))
        lim = 25.05 * np.maximum(dts, 1e-9)[:, None] + 4 * np.sqrt(2) * 1.0
        res['plausibility'] = bool(np.nan_to_num(dx > lim, nan=False).any())
    # cross-sensor consistency: deviation of a node from the median of the others, against its own
    # baseline (first 24 h), persisting for 3 h; or a node reading frozen for 3 h
    nb = max(3, int(round(24 / dt_nom))); npers = max(2, int(round(6 / dt_nom)))
    xs = False
    with np.errstate(invalid='ignore'):
        for i in range(x.shape[1]):
            xx = np.where((x <= 0.1) | (x >= 99.9), np.nan, x)       # saturated readings are uninformative
            others = np.delete(xx, i, 1)
            dev = xx[:, i] - np.nanmedian(others, 1)
            base = np.nanmedian(dev[:nb])
            bad = np.nan_to_num(np.abs(dev - base) > 8.0, nan=False)
            frozen = np.r_[False, np.abs(np.diff(xx[:, i])) < 1e-9]
            for flag in (bad, frozen):
                run = 0
                for b in flag:
                    run = run + 1 if b else 0
                    if run >= npers: xs = True; break
    res['cross_sensor'] = xs
    # decision consistency (Equation (4)); an in-band record is evaluated only if a change of state
    # between the two records is physically infeasible (interval-feasibility condition, Equation (9))
    ev = viol = 0
    for i in range(1, len(t)):
        if not (0 < t[i] - t[i - 1] <= 1.5 * dt_nom): continue
        if R[i]: exp = 0
        elif m[i] < tl: exp = 1
        elif m[i] > tu: exp = 0
        else:
            if RL[i] or R[i - 1]: continue
            s = int(u[i - 1])
            if change_feasible(m[i - 1], m[i], s, t[i - 1], t[i], tl, tu, delta_b): continue
            exp = s
        ev += 1; viol += (u[i] != exp)
    res['decision'] = bool(viol > 0)
    res['_coverage'] = ev / max(1, len(t) - 1)
    # physical-response consistency: a logged irrigation run (>= 3 records, no rain) must raise the mean
    phys = False; i = 0
    while i < len(t):
        if u[i] and not RL[i]:
            j = i
            while j + 1 < len(t) and u[j + 1] and not RL[j + 1] and 0 < t[j + 1] - t[j] <= 1.5 * dt_nom: j += 1
            if j - i + 1 >= 3:
                sl = np.polyfit(t[i:j + 1], m[i:j + 1], 1)[0]
                if sl <= 0: phys = True
            i = j + 1
        else: i += 1
    res['response'] = phys
    return res


SCREENS = ['completeness', 'validity', 'uniqueness', 'temporal', 'plausibility', 'cross_sensor', 'decision', 'response']
FAULTS = [('stuck', 'Sensor stuck', 'sim'), ('bias', 'Sensor bias (+15 pp)', 'sim'),
          ('random', 'Random gross errors (1% of readings)', 'sim'), ('missing', 'Missing records (20%)', 'log'),
          ('duplicate', 'Duplicate records (5%)', 'log'), ('timestamp', 'Timestamp error (clock −2 h)', 'log'),
          ('outoforder', 'Out-of-order records (3 swaps)', 'log'), ('outage', 'Communication failure (72 h)', 'log'),
          ('packetloss', 'Packet loss (10% of readings)', 'sim'), ('restart', 'Controller restart (state reset)', 'sim'),
          ('config', 'Configuration fault (70/85% on cotton)', 'sim'), ('actuator', 'Actuator fault (valve stuck closed)', 'sim')]


def b3_faults(runs=200, log_min=60):
    rng = np.random.default_rng(99); dtn = log_min / 60
    base = simulate(runs=runs, log_min=log_min, seed=101)
    fp = {s: 0 for s in SCREENS}; any_fp = 0
    for lg in base:
        r = screens(lg, dtn)
        for s in SCREENS: fp[s] += r[s]
        any_fp += any(r[s] for s in SCREENS)
    table = []
    tp_any = 0; n_faulty = 0
    for key, name, where in FAULTS:
        logs = simulate(fault=key, runs=runs, log_min=log_min, seed=101) if where == 'sim' else \
            [log_faults(lg, key, rng) for lg in base]
        det = {s: 0 for s in SCREENS}; anyd = 0; restart_eff = 0
        for lg in logs:
            r = screens(lg, dtn)
            for s in SCREENS: det[s] += r[s]
            anyd += any(r[s] for s in SCREENS)
        table.append(dict(key=key, name=name, det={s: det[s] / runs for s in SCREENS}, any=anyd / runs))
        tp_any += anyd; n_faulty += runs
        print('B3 %-40s ' % name + ' '.join('%s=%.2f' % (s[:5], det[s] / runs) for s in SCREENS) + ' any=%.2f' % (anyd / runs))
    fpr = {s: fp[s] / runs for s in SCREENS}
    print('B3 false alarms on fault-free logs:', fpr, 'any', any_fp / runs)
    TP, FN, FP, TN = tp_any, n_faulty - tp_any, any_fp, runs - any_fp
    # precision/recall at the run level, with equal numbers of runs per fault and fault-free runs
    # weighted to the same total as the faulty set
    FPw = FP * len(FAULTS); TNw = TN * len(FAULTS)
    prec = TP / (TP + FPw) if TP + FPw else 0; rec = TP / (TP + FN); f1 = 2 * prec * rec / (prec + rec)
    summ = dict(TP=TP, FN=FN, FP=FP, TN=TN, precision=prec, recall=rec, F1=f1, FPR=FP / runs)
    print('B3 combined:', summ)
    return table, fpr, summ


def b4_robustness(runs=100):
    variants = ['spec', 'M1', 'M4', 'M7', 'thrL+1', 'thrU-1', 'M22']
    labels = {'spec': 'specification', 'M1': 'hold branch removed', 'M4': 'rain override missing',
              'M7': 'band forced closed', 'thrL+1': 'θL shifted +1 pp', 'thrU-1': 'θU shifted −1 pp',
              'M22': 'record written before decision'}
    sims = {v: simulate(variant=v, runs=runs, log_min=15, seed=202) for v in variants}
    extra = {'restart': simulate(fault='restart', runs=runs, log_min=15, seed=202),
             'config': simulate(fault='config', runs=runs, log_min=15, seed=202)}
    rng = np.random.default_rng(303)
    grid = []
    for lm in (15, 30, 60, 120, 240):
        f = lm // 15
        for fr in (0.0, 0.2, 0.4, 0.6):
            cov = []; fpr = 0; det = {}
            for v in variants + list(extra):
                logs = sims[v] if v in sims else extra[v]
                d = 0
                for lg in logs:
                    l2 = subsample(lg, f)
                    if fr > 0: l2 = drop(l2, fr, rng)
                    r = screens(l2, lm / 60)
                    if v == 'spec': cov.append(r['_coverage']); fpr += r['decision']
                    else: d += r['decision']
                if v != 'spec': det[v] = d / runs
            row = dict(log_min=lm, drop=fr, coverage=float(np.mean(cov)), fpr=fpr / runs,
                       det=det, mean_det=float(np.mean(list(det.values()))))
            grid.append(row)
            print('B4 log=%3d min drop=%.1f coverage=%.3f FPR=%.2f mean detection=%.3f %s' %
                  (lm, fr, row['coverage'], row['fpr'], row['mean_det'], {k: round(x, 2) for k, x in det.items()}))
    return grid, labels


def main():
    t0 = time.time()
    OUT['B1_desc'], OUT['B1_pair'], raw = b1_stats()
    json.dump(raw, open('mc_raw.json', 'w'), indent=0)
    OUT['B2'] = b2_sensitivity()
    OUT['B3_table'], OUT['B3_fpr'], OUT['B3_summary'] = b3_faults()
    OUT['B4_grid'], OUT['B4_labels'] = b4_robustness()
    json.dump(OUT, open('results_sim.json', 'w', encoding='utf-8'), ensure_ascii=False, indent=1, default=str)
    print('done in %.0f s' % (time.time() - t0))


if __name__ == '__main__':
    main()
