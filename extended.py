# -*- coding: utf-8 -*-
"""Supplementary Code S1, part 2 (extended analyses, revision of 11 December 2026).

  A. Scaling of model checking to m = 1..6 zones (all three crops).
  B. Systematic mutation analysis: 23 seeded faults in the rule, the pump rule and the
     logging step; detection by model checking of the abstraction (MC, P1-P6), by the
     concrete conformance grid (P7 extended to equivalence with the specification),
     and by the record-level ratio C on the simulated and field logs.
  C. Closed-loop Monte Carlo comparison of five control strategies under field-derived
     soil-moisture rates (Table 5): single sensor vs zone mean, single threshold vs
     hysteresis, with and without rain override.
Run:  python extended.py      (needs checks.py in the same folder)
"""
import json, math, sys, time
import numpy as np
import checks as K

sys.stdout.reconfigure(encoding='utf-8')
TL, TU = K.TL, K.TU


# ------------------------------------------------------------------ A. scaling
def scaling():
    rows = []
    for crop, (tl, tu) in K.CROPS.items():
        for m in range(1, 7):
            t0 = time.time()
            ns, nt, v = K.check_props(K.eq2, K.pump, tl, tu, m)
            rows.append((crop, m, ns, nt, [k for k, x in v.items() if x], round(time.time() - t0, 2)))
            print(f'{crop:10s} m={m}: states={ns:3d} transitions={nt:9d} violations={rows[-1][4]} ({rows[-1][5]} s)')
    return rows


# ------------------------------------------------------------------ B. mutants
def rule_with(tl_m, tu_m):
    return lambda th, R, up, tl, tu: K.eq2(th, R, up, tl_m, tu_m)

def _mk(f): return f

MUT = [  # key, class, description, kind, function
    ('M1', 'branch', 'Hold branch removed (single threshold)', 'rule', K.m_single),
    ('M2', 'operator', 'Lower boundary non-strict (≤ θL opens)', 'rule', K.m_le),
    ('M3', 'operator', 'Upper boundary non-strict (≥ θU closes)', 'rule',
     lambda th, R, up, tl, tu: 0 if R == 1 else (1 if th < tl else (0 if th >= tu else up))),
    ('M4', 'rain', 'Rain override missing', 'rule', K.m_norain),
    ('M5', 'rain', 'Rain checked after the lower threshold', 'rule', K.m_rainlast),
    ('M6', 'rain', 'Rain flag polarity inverted', 'rule', lambda th, R, up, tl, tu: K.eq2(th, 1 - R, up, tl, tu)),
    ('M7', 'branch', 'Band state forced closed (no hold)', 'rule',
     lambda th, R, up, tl, tu: 0 if R == 1 else (1 if th < tl else 0)),
    ('M8', 'branch', 'Band state forced open (no hold)', 'rule',
     lambda th, R, up, tl, tu: 0 if R == 1 else (0 if th > tu else 1)),
    ('M9', 'threshold', 'Thresholds swapped (θL = 85, θU = 65)', 'rule', rule_with(85.0, 65.0)),
    ('M10', 'threshold', 'Vegetable thresholds (70/85) on cotton', 'rule', rule_with(70.0, 85.0)),
    ('M11', 'threshold', 'Orchard thresholds (60/85) on cotton', 'rule', rule_with(60.0, 85.0)),
    ('M12', 'threshold', 'θL shifted −1 pp', 'rule', rule_with(64.0, 85.0)),
    ('M13', 'threshold', 'θL shifted +1 pp', 'rule', rule_with(66.0, 85.0)),
    ('M14', 'threshold', 'θL shifted −0.5 pp', 'rule', rule_with(64.5, 85.0)),
    ('M15', 'threshold', 'θL shifted +0.5 pp', 'rule', rule_with(65.5, 85.0)),
    ('M16', 'threshold', 'θU shifted −1 pp', 'rule', rule_with(65.0, 84.0)),
    ('M17', 'threshold', 'θU shifted +1 pp', 'rule', rule_with(65.0, 86.0)),
    ('M18', 'threshold', 'θU shifted −0.5 pp', 'rule', rule_with(65.0, 84.5)),
    ('M19', 'threshold', 'θU shifted +0.5 pp', 'rule', rule_with(65.0, 85.5)),
    ('M20', 'pump', 'Pump rule AND instead of OR', 'pump', lambda u: min(u)),
    ('M21', 'pump', 'Pump follows zone 1 only', 'pump', lambda u: u[0]),
    ('M22', 'logging', 'Record written before the decision', 'log', None),
    ('M23', 'logging', 'Previous state not restored (u_{k−1} := 0 each cycle)', 'stale', None),
]


def mutant_field(kind, rule):
    """Mutant field log generated from the logged inputs (record 1 kept as logged)."""
    field = [K.FIELD[0][6]]; u_true = K.FIELD[0][6]
    for k in range(1, len(K.FIELD)):
        th, R = K.FIELD[k][4], K.FIELD[k][5]
        if kind == 'log':
            u_new = K.eq2(th, R, u_true, TL, TU); field.append(u_true); u_true = u_new
        elif kind == 'stale':
            field.append(K.eq2(th, R, 0, TL, TU))
        else:
            field.append(rule(th, R, field[-1], TL, TU))
    return field


def mutant_sim(kind, rule):
    if kind in ('log', 'stale', 'pump'): return None
    return [rule(th, R, u, TL, TU) if K.determined(th, R) else u for tr, T, RH, th, R, u in K.SIM]


def mutation():
    rows = []
    for key, cls, name, kind, f in MUT:
        mc = grid = cs = cf = False; mcs = gs = css = cfs = '—'
        if kind in ('rule', 'pump', 'stale'):
            rule = f if kind == 'rule' else K.eq2
            pf = f if kind == 'pump' else K.pump
            if kind == 'stale':
                rule_s = lambda th, R, up, tl, tu: K.eq2(th, R, 0, tl, tu)
                _, _, v = K.check_props(rule_s, pf, TL, TU, 2)
            else:
                _, _, v = K.check_props(rule, pf, TL, TU, 2)
            vv = [k for k, x in v.items() if x]; mc = bool(vv); mcs = ', '.join(vv) if vv else 'none'
            if kind != 'pump':
                rg = rule if kind == 'rule' else (lambda th, R, up, tl, tu: K.eq2(th, R, 0, tl, tu))
                n, bad = K.grid_check(rg, TL, TU); grid = bad > 0; gs = str(bad)
            else:
                gs = 'n/a'
        else:
            mcs = gs = 'not modelled'
        if kind == 'pump':
            css = cfs = 'n/a (1 zone)'
        else:
            sim = mutant_sim(kind, f)
            if sim is not None:
                ok, n = K.compliance_sim(sim); cs = ok < n; css = f'{ok}/{n}'
            else:
                css = 'n/a'
            ok, n = K.compliance_field(mutant_field(kind, f)); cf = ok < n; cfs = f'{ok}/{n}'
        rows.append(dict(key=key, cls=cls, name=name, mc=mc, grid=grid, csim=cs, cfield=cf,
                         mcs=mcs, gs=gs, css=css, cfs=cfs))
        print(f'{key:4s} {name:48s} MC:{mcs:12s} grid:{gs:12s} Csim:{css:12s} Cfield:{cfs}')
    N = len(rows)
    sc = lambda pred: sum(1 for r in rows if pred(r))
    score = {
        'MC (abstraction)': sc(lambda r: r['mc']),
        'MC + grid (static)': sc(lambda r: r['mc'] or r['grid']),
        'C, simulation log': sc(lambda r: r['csim']),
        'C, field log': sc(lambda r: r['cfield']),
        'C, both logs': sc(lambda r: r['csim'] or r['cfield']),
        'Combined (all checks)': sc(lambda r: r['mc'] or r['grid'] or r['csim'] or r['cfield']),
    }
    print('mutation scores (of %d):' % N, score)
    # per class
    classes = sorted(set(r['cls'] for r in rows), key=lambda c: [r['cls'] for r in rows].index(c))
    per = {c: dict(n=sc(lambda r: r['cls'] == c),
                   static=sc(lambda r: r['cls'] == c and (r['mc'] or r['grid'])),
                   log=sc(lambda r: r['cls'] == c and (r['csim'] or r['cfield'])),
                   comb=sc(lambda r: r['cls'] == c and (r['mc'] or r['grid'] or r['csim'] or r['cfield'])))
           for c in classes}
    print('per class:', per)
    return rows, score, per


# ------------------------------------------------------------------ C. closed-loop comparison
STRATS = [  # name, uses zone mean, hysteresis, rain override
    ('S1: single sensor, single threshold', False, False, False),
    ('S2: single sensor, hysteresis + rain', False, True, True),
    ('S3: zone mean, single threshold + rain', True, False, True),
    ('S4: zone mean, hysteresis, no rain override', True, True, False),
    ('S5: proposed (zone mean, hysteresis + rain)', True, True, True),
]


def closed_loop(runs=400, days=30, dt_min=5, sd_off=5.0, sd_noise=1.0, seed=1):
    rng = np.random.default_rng(seed)
    steps = int(days * 24 * 60 / dt_min); dt = dt_min / 60.0
    npts = 4                                            # 3 sensor nodes + cluster-node probe (Eq. (1))
    # environment, shared by all strategies within a run (paired comparison)
    off = rng.normal(0, sd_off, (runs, npts))
    g = rng.uniform(1.55, 10.05, runs)                  # net rise under irrigation, pp/h (Table 5 range)
    dday = rng.uniform(1.05, 3.10, (runs, days))        # daytime decline, pp/h (Table 5)
    dnight = rng.uniform(0.19, 0.34, (runs, days))      # overnight decline, pp/h (Table 5)
    rain = np.zeros((runs, steps), bool); rrate = np.zeros((runs, steps))
    for r in range(runs):
        t = rng.exponential(7 * 24)                     # one rain event per week on average (h)
        while t < days * 24:
            dur = rng.uniform(1, 3); a = int(t / dt); b = min(steps, int((t + dur) / dt))
            rain[r, a:b] = True; rrate[r, a:b] = rng.uniform(5, 15)
            t += dur + rng.exponential(7 * 24)
    noise = rng.normal(0, sd_noise, (runs, steps, npts))
    res = {}
    for name, zmean, hyst, rainov in STRATS:
        th = np.full(runs, 75.0); u = np.zeros(runs, bool)
        starts = np.zeros(runs); on = np.zeros(runs); on_rain = np.zeros(runs)
        below = np.zeros(runs); above = np.zeros(runs)
        for k in range(steps):
            hour = (k * dt) % 24; day = int(k * dt // 24)
            read = th[:, None] + off + noise[:, k, :]
            x = read.mean(1) if zmean else read[:, 0]
            R = rain[:, k]
            if hyst:
                new = np.where(x < TL, True, np.where(x > TU, False, u))
            else:
                new = x < (TL + TU) / 2          # single threshold at the band midpoint
            if rainov: new = new & ~R
            starts += (new & ~u); u = new
            on += u * dt; on_rain += (u & R) * dt
            decl = np.where((hour >= 8) & (hour < 20), dday[:, day], dnight[:, day])
            th = th + dt * (np.where(u, g, -decl) + rrate[:, k])
            th = np.clip(th, 0, 100)
            below += (th < TL) * dt; above += (th > TU) * dt
        res[name] = dict(starts_per_day=starts / days, pump_h_per_day=on / days, pump_h_rain=on_rain,
                         pct_below=100 * below / (days * 24), pct_above=100 * above / (days * 24))
    summ = {}
    for name in res:
        summ[name] = {k: (float(np.mean(v)), float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5)))
                      for k, v in res[name].items()}
    return summ, res


def main():
    out = {}
    print('== A. Scaling of model checking'); out['scaling'] = scaling()
    print('\n== B. Systematic mutation analysis'); rows, score, per = mutation()
    out['mutants'] = rows; out['scores'] = score; out['per_class'] = per
    print('\n== C. Closed-loop comparison (base case: offset SD 5 pp, noise SD 1 pp)')
    summ, raw = closed_loop()
    for n, s in summ.items():
        print(f'{n:46s} ' + '  '.join(f'{k}={v[0]:.3f} [{v[1]:.2f},{v[2]:.2f}]' for k, v in s.items()))
    out['closed_loop_base'] = summ
    # paired reductions of the proposed strategy against each alternative
    P = raw['S5: proposed (zone mean, hysteresis + rain)']
    pair = {}
    for n in raw:
        if n.startswith('S5'): continue
        d = {}
        for k in P:
            a = raw[n][k]; b = P[k]
            d[k] = (float(np.mean(a)), float(np.mean(b)),
                    float(100 * (np.mean(a) - np.mean(b)) / np.mean(a)) if np.mean(a) > 0 else None)
        pair[n] = d
    out['paired'] = pair
    print('\n== C2. Sensitivity (offset SD x noise SD): switch-on events per day, S1 vs S5; % time outside band')
    sens = []
    for so in (0.0, 2.5, 5.0, 10.0):
        for sn in (0.5, 1.0, 2.0):
            s, r = closed_loop(runs=200, sd_off=so, sd_noise=sn, seed=7)
            a = s['S1: single sensor, single threshold']; b = s['S5: proposed (zone mean, hysteresis + rain)']
            row = (so, sn, a['starts_per_day'][0], b['starts_per_day'][0],
                   a['pct_below'][0] + a['pct_above'][0], b['pct_below'][0] + b['pct_above'][0],
                   a['pump_h_rain'][0], b['pump_h_rain'][0])
            sens.append(row)
            print('off=%4.1f noise=%3.1f  starts/day S1=%6.2f S5=%5.2f  outside band S1=%5.1f%% S5=%5.1f%%  pump h in rain S1=%.2f S5=%.2f' % row)
    out['sensitivity'] = sens
    json.dump(out, open('results_extended.json', 'w', encoding='utf-8'), ensure_ascii=False, indent=1, default=str)


if __name__ == '__main__':
    main()
