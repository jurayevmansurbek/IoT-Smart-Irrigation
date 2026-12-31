# -*- coding: utf-8 -*-
"""Supplementary Code S1.

Verification of the irrigation decision rule (Equations (1)-(3)):
  1. explicit-state model checking of the finite abstraction of Equations (2)-(3)
     for m = 1..4 zones and the three crop threshold pairs of Table 1;
  2. exhaustive check of the concrete rule on a 0.1 pp grid (the logging resolution);
  3. mutation analysis: which seeded faults are detected by model checking (MC) and
     by the record-level compliance ratio C (Equation (4)) on the simulated and field logs;
  4. statistics used in Section 4: C, rates r_i (Eq. (5)), crossings t* (Eq. (6)),
     Pearson r (Eq. (7)) with p-values and 95% confidence intervals, sign test.
Run:  python checks.py
"""
import itertools, math, json, sys
from collections import deque
import numpy as np
from scipy import stats

sys.stdout.reconfigure(encoding='utf-8')
CROPS = {'cotton': (65.0, 85.0), 'vegetables': (70.0, 85.0), 'orchard': (60.0, 85.0)}


# ------------------------------------------------------------------ the rule (Eqs. (2)-(3))
def eq2(theta, R, u_prev, tl, tu):
    if R == 1: return 0
    if theta < tl: return 1
    if theta > tu: return 0
    return u_prev


def pump(us): return max(us) if us else 0


# ------------------------------------------------------------------ mutants (seeded faults)
def m_single(theta, R, u_prev, tl, tu):        # M1: hold branch removed (single threshold)
    if R == 1: return 0
    return 1 if theta < tl else 0

def m_le(theta, R, u_prev, tl, tu):            # M2: non-strict lower boundary (<= instead of <)
    if R == 1: return 0
    if theta <= tl: return 1
    if theta > tu: return 0
    return u_prev

def m_norain(theta, R, u_prev, tl, tu):        # M3: rain override missing
    return eq2(theta, 0, u_prev, tl, tu)

def m_rainlast(theta, R, u_prev, tl, tu):      # M4: rain checked after the lower threshold
    if theta < tl: return 1
    if R == 1: return 0
    if theta > tu: return 0
    return u_prev

def m_crop(theta, R, u_prev, tl, tu):          # M5: wrong crop (vegetable thresholds applied)
    return eq2(theta, R, u_prev, 70.0, 85.0)

MUTANTS = {
    'M1': ('Hold branch removed (single threshold)', m_single, 'rule'),
    'M2': ('Lower boundary non-strict (θ̄ ≤ θL opens)', m_le, 'rule'),
    'M3': ('Rain override missing', m_norain, 'rule'),
    'M4': ('Rain checked after lower threshold', m_rainlast, 'rule'),
    'M5': ('Wrong crop thresholds (70/85% for cotton)', m_crop, 'rule'),
    'M6': ('Pump rule as AND instead of OR', eq2, 'pump'),
    'M7': ('State logged before the decision', eq2, 'log'),
}


# ------------------------------------------------------------------ 1. model checking
# Abstraction of the zone mean relative to the thresholds:
# L: θ̄ < θL, EL: θ̄ = θL, B: θL < θ̄ < θU, EU: θ̄ = θU, U: θ̄ > θU
REGIONS = ('L', 'EL', 'B', 'EU', 'U')

def rep(q, tl, tu):
    return {'L': tl - 1, 'EL': tl, 'B': (tl + tu) / 2, 'EU': tu, 'U': tu + 1}[q]


def check_props(rule, pumpf, tl, tu, m):
    """Breadth-first exploration of all states reachable from 'all valves closed'.
    Returns (n_states, n_transitions, {property: first counterexample or None})."""
    init = tuple([0] * m)
    seen = {init: None}; queue = deque([init]); ntr = 0
    viol = {k: None for k in ('P1', 'P2', 'P3', 'P4', 'P5', 'P6', 'P7')}
    inputs = list(itertools.product(itertools.product(REGIONS, repeat=m), (0, 1)))

    def path(s):
        out = []
        while seen[s] is not None:
            s0, inp = seen[s]; out.append(inp); s = s0
        return out[::-1]

    while queue:
        s = queue.popleft()
        for qs, R in inputs:
            ntr += 1
            u = tuple(rule(rep(q, tl, tu), R, s[j], tl, tu) for j, q in enumerate(qs))
            p = pumpf(u)
            ce = lambda: path(s) + [(qs, R)]
            if R == 1 and (any(u) or p) and viol['P1'] is None: viol['P1'] = ce()
            for j, q in enumerate(qs):
                if R == 0 and q == 'L' and u[j] != 1 and viol['P2'] is None: viol['P2'] = ce()
                if R == 0 and q == 'U' and u[j] != 0 and viol['P3'] is None: viol['P3'] = ce()
                if R == 0 and q in ('EL', 'B', 'EU') and u[j] != s[j] and viol['P4'] is None: viol['P4'] = ce()
            if p != max(u) and viol['P5'] is None: viol['P5'] = ce()
            if u not in seen:
                seen[u] = (s, (qs, R)); queue.append(u)
    # P6: every reachable state is reachable from every other (no lock-in): AG EF (u_j = 0) and AG EF (u_j = 1)
    states = list(seen)
    succ = {s: set() for s in states}
    for s in states:
        for qs, R in inputs:
            succ[s].add(tuple(rule(rep(q, tl, tu), R, s[j], tl, tu) for j, q in enumerate(qs)))
    for s in states:
        reach = {s}; st = [s]
        while st:
            x = st.pop()
            for y in succ[x]:
                if y not in reach: reach.add(y); st.append(y)
        for j in range(m):
            if not any(y[j] == 1 for y in reach) or not any(y[j] == 0 for y in reach):
                if viol['P6'] is None: viol['P6'] = [('stuck from', s)]
    # P7: the cases of Eq. (2) are mutually exclusive and exhaustive (checked on the concrete grid below)
    return len(seen), ntr, viol


def grid_check(rule, tl, tu):
    """Exhaustive check of the concrete rule on a 0.1 pp grid plus the exact thresholds:
    every (θ̄, R, u_prev) must match exactly one case of Eq. (2) with the specified value."""
    grid = sorted(set([round(x * 0.1, 1) for x in range(0, 1001)] + [tl, tu]))
    n = bad = 0
    for th in grid:
        for R in (0, 1):
            for up in (0, 1):
                cases = [R == 1, R == 0 and th < tl, R == 0 and th > tu, R == 0 and tl <= th <= tu]
                spec = [0, 1, 0, up]
                n += 1
                if sum(cases) != 1 or rule(th, R, up, tl, tu) != spec[cases.index(True)]: bad += 1
    return n, bad


# ------------------------------------------------------------------ data (Tables 3 and 4)
SIM = [  # trial, T, RH, theta, R, logged valve (1 open)
    (1, 27, 74, 29.8, 1, 0), (2, 30, 77, 65.8, 0, 0), (3, 29, 71, 59.0, 0, 1), (4, 25, 68, 86.0, 0, 0),
    (5, 31, 75, 55.0, 0, 1), (6, 30, 73, 61.0, 0, 1), (7, 31, 71, 64.5, 0, 1), (8, 31, 72, 70.0, 0, 1),
    (9, 28, 69, 81.0, 0, 1), (10, 33, 72, 85.1, 0, 0), (11, 21, 80, 58.0, 1, 0), (12, 19, 78, 63.8, 1, 0)]
FIELD = [  # label, hours since 13 May 00:00, T, RH, theta, R, logged valve
    ('13 May 11:20', 11 + 20 / 60, 30, 32, 78.7, 0, 1), ('13 May 12:30', 12.5, 31, 24, 81.6, 0, 1),
    ('13 May 13:40', 13 + 40 / 60, 32, 18, 85.3, 0, 0), ('14 May 12:00', 36, 30, 31, 78.2, 0, 0),
    ('14 May 14:00', 38, 32, 20, 72.0, 0, 0), ('14 May 16:00', 40, 31, 35, 69.9, 0, 0),
    ('15 May 12:00', 60, 33.5, 32, 63.2, 0, 1), ('15 May 14:00', 62, 34, 19, 83.3, 0, 1),
    ('15 May 16:00', 64, 33, 44, 86.4, 0, 0), ('16 May 12:00', 84, 34, 37, 82.6, 0, 0),
    ('16 May 14:00', 86, 35, 22, 82.1, 0, 0), ('16 May 16:00', 88, 34.5, 46, 81.8, 0, 0),
    ('26 May 16:00', 328, 19, 84, 38.0, 1, 0), ('26 May 18:00', 330, 18, 87, 79.0, 1, 0),
    ('26 May 19:00', 331, 16, 94, 91.0, 1, 0)]
TL, TU = CROPS['cotton']


def expected(theta, R, prev):
    return eq2(theta, R, prev, TL, TU)


def determined(theta, R): return R == 1 or theta < TL or theta > TU


def compliance_sim(logged):
    ok = n = 0
    for (tr, T, RH, th, R, _), u in zip(SIM, logged):
        if determined(th, R):
            n += 1; ok += (u == expected(th, R, None))
    return ok, n


def compliance_field(logged):
    """Record 1 is excluded (its expected state rests on an assumption); in the band the
    expected state is the logged state of the previous record (Section 3.6)."""
    ok = n = 0
    for k in range(1, len(FIELD)):
        th, R = FIELD[k][4], FIELD[k][5]
        n += 1; ok += (logged[k] == expected(th, R, logged[k - 1]))
    return ok, n


def mutant_logs(key):
    name, rule, kind = MUTANTS[key]
    sim = []
    for tr, T, RH, th, R, u in SIM:
        sim.append(rule(th, R, u, TL, TU) if determined(th, R) else u)  # band scenarios not scored
    field = [FIELD[0][6]]
    u_true = FIELD[0][6]
    for k in range(1, len(FIELD)):
        th, R = FIELD[k][4], FIELD[k][5]
        u_new = rule(th, R, field[-1] if kind != 'log' else u_true, TL, TU)
        if kind == 'log':
            field.append(u_true); u_true = u_new          # the record keeps the state before the decision
        else:
            field.append(u_new)
    if kind == 'log': sim = None                          # independent scenarios: no previous step
    return sim, field


# ------------------------------------------------------------------ run
def main():
    out = {}
    print('== 1. Model checking (reachable states / transitions, violated properties)')
    mc = {}
    for crop, (tl, tu) in CROPS.items():
        for m in (1, 2, 3, 4):
            ns, nt, v = check_props(eq2, pump, tl, tu, m)
            mc[(crop, m)] = (ns, nt, [k for k, x in v.items() if x])
            print(f'{crop:10s} m={m}: states={ns:3d} transitions={nt:7d} violations={mc[(crop, m)][2]}')
        n, bad = grid_check(eq2, tl, tu)
        print(f'{crop:10s} grid check: {n} input combinations, mismatches={bad}')
    out['mc_total_transitions'] = sum(v[1] for v in mc.values())

    print('\n== 2. Record-level compliance of the logged data')
    s_ok, s_n = compliance_sim([r[5] for r in SIM]); f_ok, f_n = compliance_field([r[6] for r in FIELD])
    print(f'simulation determined: {s_ok}/{s_n}; field (records 2-15): {f_ok}/{f_n}; total {s_ok + f_ok}/{s_n + f_n}')
    # switching records: evidence on logging order
    sw = [FIELD[k][0] for k in range(1, len(FIELD)) if FIELD[k][6] != FIELD[k - 1][6]]
    print('field records where the logged state changes:', sw)

    print('\n== 3. Mutation analysis')
    rows = []
    for key, (name, rule, kind) in MUTANTS.items():
        # model checking with m = 2 zones (cotton)
        pf = (lambda u: min(u)) if kind == 'pump' else pump
        if kind == 'log':
            mc_res = 'not modelled'           # logging order is outside the rule abstraction
        else:
            _, _, v = check_props(rule, pf, TL, TU, 2)
            vv = [k for k, x in v.items() if x]
            nb = grid_check(rule, TL, TU)[1] if kind == 'rule' else 0
            mc_res = ', '.join(vv) if vv else ('grid: %d mismatches' % nb if nb else 'none')
        if kind == 'pump':
            c_sim = c_field = 'n/a (one zone)'
        else:
            sim, field = mutant_logs(key)
            c_sim = '%d/%d' % compliance_sim(sim) if sim is not None else 'n/a'
            c_field = '%d/%d' % compliance_field(field)
        rows.append((key, name, mc_res, c_sim, c_field))
        print(f'{key} {name:45s} MC: {mc_res:18s} C_sim: {c_sim:14s} C_field: {c_field}')
    out['mutants'] = rows

    print('\n== 4. Rates, crossings, statistics')
    t = np.array([r[1] for r in FIELD]); th = np.array([r[4] for r in FIELD]); u = [r[6] for r in FIELD]
    rates = []
    for k in range(len(FIELD) - 1):
        if FIELD[k + 1][1] - FIELD[k][1] > 100: continue          # 16-26 May gap
        rates.append((FIELD[k][0], FIELD[k + 1][0], (th[k + 1] - th[k]) / (t[k + 1] - t[k]), u[k], FIELD[k][5] or FIELD[k + 1][5]))
    dry = [(a, b, r, s) for a, b, r, s, rain in rates if not rain]
    consistent = sum((r > 0) == (s == 1) for a, b, r, s in dry)
    print('dry intervals: %d, sign consistent with logged state: %d' % (len(dry), consistent))
    print('one-sided sign test p = %.4f (all %d consistent)' % (0.5 ** len(dry), len(dry)))
    print('irrigating intervals only: p = %.4f' % (0.5 ** sum(1 for x in dry if x[3] == 1)))
    for a, b, r, s, rain in rates:
        if rain: print('rain interval %s -> %s: r = %+.2f pp/h' % (a, b, r))
    # plausibility screen: |r| > 10 pp/h flagged
    print('flagged |r| > 10 pp/h:', [(a, b, round(r, 2)) for a, b, r, s, rain in rates if abs(r) > 10])

    def pear(x, y):
        x, y = np.asarray(x, float), np.asarray(y, float); n = len(x)
        r, p = stats.pearsonr(x, y)
        z = np.arctanh(r); se = 1 / math.sqrt(n - 3)
        lo, hi = np.tanh(z - 1.96 * se), np.tanh(z + 1.96 * se)
        return n, r, p, lo, hi
    T = [r[2] for r in FIELD]; RH = [r[3] for r in FIELD]; TH = [r[4] for r in FIELD]
    res = {
        'field T-RH': pear(T, RH), 'field T-theta': pear(T, TH), 'field RH-theta': pear(RH, TH),
        'dry T-RH': pear(T[:12], RH[:12]), 'dry T-theta': pear(T[:12], TH[:12]), 'dry RH-theta': pear(RH[:12], TH[:12]),
        'sim T-RH': pear([r[1] for r in SIM], [r[2] for r in SIM]),
        'sim T-theta': pear([r[1] for r in SIM], [r[3] for r in SIM]),
        'sim RH-theta': pear([r[2] for r in SIM], [r[3] for r in SIM]),
    }
    for k, (n, r, p, lo, hi) in res.items():
        print(f'{k:15s} n={n:2d} r={r:+.2f} p={p:.3g} 95% CI [{lo:+.2f}, {hi:+.2f}]')
    out['pearson'] = {k: [float(x) for x in v] for k, v in res.items()}
    json.dump(out, open('results.json', 'w', encoding='utf-8'), ensure_ascii=False, indent=1, default=str)


if __name__ == '__main__':
    main()
