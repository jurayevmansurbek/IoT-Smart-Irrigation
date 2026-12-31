# -*- coding: utf-8 -*-
"""Supplementary Code S1, part 3a (revision of 17 December 2026).

  A1. Computational cost of the explicit-state checker (checks.check_props): run time and
      peak memory for m = 1..6 zones and the three crops.
  A2. Independent cross-check: a second, independently written CTL model checker that
      evaluates the CTL formulas of P1-P6 by fixpoint iteration over the whole Kripke
      structure (not by breadth-first search), for m = 1..6, on the specification and on
      every rule/pump mutant.  Agreement of the two checkers is reported.
  A3. Export of the same model as NuSMV/nuXmv input files (model_m<k>.smv) so that the
      properties can be re-checked with a third-party symbolic model checker.
  A4. Shortest counterexamples for selected mutants (from the explicit-state checker).
  A5. Verification coverage, bracket condition for the hold branch, record-level data-quality
      indicators and configuration consistency of the real logs (Tables 3 and 4).
Run:  python formal_revision.py        (needs checks.py and extended.py in the same folder)
"""
import itertools, json, sys, time, tracemalloc
import numpy as np
import checks as K
import extended as E

sys.stdout.reconfigure(encoding='utf-8')
OUT = {}
REG = K.REGIONS                     # ('L', 'EL', 'B', 'EU', 'U')


# ------------------------------------------------------------------ A1. cost of the explicit-state checker
def a1_cost():
    rows = []
    for crop, (tl, tu) in K.CROPS.items():
        for m in range(1, 7):
            t0 = time.perf_counter()
            ns, nt, v = K.check_props(K.eq2, K.pump, tl, tu, m)
            dt = time.perf_counter() - t0
            peak = float('nan')
            if crop == 'cotton':
                tracemalloc.start()
                K.check_props(K.eq2, K.pump, tl, tu, m)
                peak = tracemalloc.get_traced_memory()[1] / 2 ** 20
                tracemalloc.stop()
            rows.append(dict(crop=crop, m=m, states=ns, transitions=nt,
                             violations=[k for k, x in v.items() if x], time_s=round(dt, 3), peak_MiB=round(peak, 2)))
            print(flush=True); print(f'A1 {crop:10s} m={m} states={ns:3d} transitions={nt:8d} time={dt:7.3f} s peak={peak:7.2f} MiB')
    return rows


# ------------------------------------------------------------------ A2. independent fixpoint CTL checker
class CTL:
    """Kripke structure of Equations (2)-(3).  A state is (i, u): the input i = (region of each zone,
    rain flag) observed at step k, and the valve vector u decided at step k.  Successors of (i, u) are
    all (i', f(i', u)).  Initial states are (i, f(i, 0)).  Because the successor set depends only on
    u, EX phi is computed on the u-quotient, which makes the fixpoints cheap for m <= 6."""

    def __init__(self, m, zone_rule=None, pump_rule=None):
        self.m = m
        nq = 5 ** m
        self.ni, self.nu = 2 * nq, 2 ** m
        idx = np.arange(self.ni)
        self.R = idx >= nq
        q = idx % nq
        self.q = np.stack([(q // 5 ** j) % 5 for j in range(m)], 1)            # (ni, m) region codes 0..4
        ub = np.stack([(np.arange(self.nu) >> j) & 1 for j in range(m)], 1)   # (nu, m)
        self.ubits = ub.astype(bool)
        zr = zone_rule or (lambda qq, R, up: np.where(R, 0, np.where(qq == 0, 1, np.where(qq == 4, 0, up))))
        nb = zr(self.q[:, None, :], self.R[:, None, None], ub[None, :, :])     # (ni, nu, m)
        self.next_u = (nb.astype(np.int64) << np.arange(m)).sum(2)               # (ni, nu)
        pr = pump_rule or (lambda bits: bits.any(1))
        self.pump_u = np.asarray(pr(self.ubits), bool)                          # pump state for each u
        self.init_u = self.next_u[:, 0]                                         # (ni,)

    # state predicates are boolean arrays of shape (ni, nu)
    def ex(self, phi):
        v = phi[np.arange(self.ni)[:, None], self.next_u].any(0)                 # (nu,): exists input
        return np.broadcast_to(v[None, :], phi.shape).copy()

    def ef(self, phi):
        z = phi.copy()
        while True:
            z2 = phi | self.ex(z)
            if (z2 == z).all(): return z
            z = z2

    def ag(self, phi): return ~self.ef(~phi)
    def ax(self, phi): return ~self.ex(~phi)

    def holds_init(self, phi):
        return bool(phi[np.arange(self.ni), self.init_u].all())

    def props(self):
        S = (self.ni, self.nu)
        R = np.broadcast_to(self.R[:, None], S)
        U = [np.broadcast_to(self.ubits[None, :, j], S) for j in range(self.m)]
        Q = [np.broadcast_to(self.q[:, j][:, None], S) for j in range(self.m)]
        P = np.broadcast_to(self.pump_u[None, :], S)
        anyU = np.zeros(S, bool)
        for x in U: anyU = anyU | x
        res = {}
        res['P1'] = self.holds_init(self.ag(~R | (~anyU & ~P)))
        p2 = np.ones(S, bool); p3 = np.ones(S, bool); p4 = np.ones(S, bool); p6 = np.ones(S, bool)
        for j in range(self.m):
            p2 &= ~(~R & (Q[j] == 0)) | U[j]
            p3 &= ~(~R & (Q[j] == 4)) | ~U[j]
            band = ~R & ((Q[j] == 1) | (Q[j] == 2) | (Q[j] == 3))
            p4 &= (~U[j] | self.ax(~band | U[j])) & (U[j] | self.ax(~band | ~U[j]))
            p6 &= self.ef(U[j]) & self.ef(~U[j])
        res['P2'] = self.holds_init(self.ag(p2))
        res['P3'] = self.holds_init(self.ag(p3))
        res['P4'] = self.holds_init(self.ag(p4))
        res['P5'] = self.holds_init(self.ag(P == anyU))
        res['P6'] = self.holds_init(self.ag(p6))
        return res


def vec_rule(scalar_rule, tl, tu):
    """Wrap a scalar mutant rule of extended.MUT into the vectorised form used by CTL."""
    reps = np.array([K.rep(r, tl, tu) for r in REG])
    f = np.vectorize(lambda th, R, up: scalar_rule(th, int(R), int(up), tl, tu))
    def zr(qq, R, up):
        return f(reps[qq], R, up)
    return zr


def a2_ctl():
    rows = []
    for crop, (tl, tu) in K.CROPS.items():
        for m in range(1, 7):
            t0 = time.perf_counter()
            c = CTL(m)
            r = c.props()
            dt = time.perf_counter() - t0
            rows.append(dict(crop=crop, m=m, kripke_states=c.ni * c.nu, holds=r, time_s=round(dt, 3)))
            print(f'A2 {crop:10s} m={m} Kripke states={c.ni * c.nu:8d} all hold={all(r.values())} ({dt:.2f} s)')
    # mutants, m = 2, cotton: agreement with the explicit-state checker
    agree = []
    tl, tu = K.TL, K.TU
    for key, cls, name, kind, f in E.MUT:
        if kind == 'log': continue
        if kind == 'rule':
            c = CTL(2, zone_rule=vec_rule(f, tl, tu)); _, _, v = K.check_props(f, K.pump, tl, tu, 2)
        elif kind == 'pump':
            c = CTL(2, pump_rule=lambda bits, f=f: np.array([f(list(b)) for b in bits.astype(int)], bool))
            _, _, v = K.check_props(K.eq2, f, tl, tu, 2)
        else:  # stale previous state
            st = lambda th, R, up, tl_, tu_: K.eq2(th, R, 0, tl_, tu_)
            c = CTL(2, zone_rule=vec_rule(st, tl, tu)); _, _, v = K.check_props(st, K.pump, tl, tu, 2)
        r = c.props()
        bfs = sorted(k for k, x in v.items() if x and k != 'P7')
        ctl = sorted(k for k, x in r.items() if not x)
        agree.append(dict(key=key, bfs=bfs, ctl=ctl, agree=bfs == ctl))
        print(f'A2 {key:4s} explicit-state violations={bfs}  CTL violations={ctl}  agree={bfs == ctl}')
    return rows, agree


# ------------------------------------------------------------------ A3. NuSMV / nuXmv export
def a3_smv(folder='smv'):
    import os
    os.makedirs(folder, exist_ok=True)
    for crop in ('cotton',):
        for m in range(1, 7):
            z = range(1, m + 1)
            L = ['-- Finite-state abstraction of Equations (2)-(3), m = %d zones (Section 3.5).' % m,
                 '-- Regions: L (< thL), EL (= thL), B (inside), EU (= thU), U (> thU).', 'MODULE main', 'VAR',
                 '  rain : boolean;']
            L += ['  q%d : {L, EL, B, EU, U};' % j for j in z]
            L += ['  u%d : boolean;' % j for j in z]
            L += ['DEFINE', '  p := %s;' % ' | '.join('u%d' % j for j in z)]
            L += ['ASSIGN']
            for j in z:
                L += ['  init(u%d) := case rain : FALSE; q%d = L : TRUE; q%d = U : FALSE; TRUE : FALSE; esac;' % (j, j, j),
                      '  next(u%d) := case next(rain) : FALSE; next(q%d) = L : TRUE; next(q%d) = U : FALSE; TRUE : u%d; esac;'
                      % (j, j, j, j)]
            allu = ' & '.join('!u%d' % j for j in z)
            L += ['-- P1 rain override', 'CTLSPEC AG (rain -> (%s & !p))' % allu]
            L += ['-- P2 lower threshold', 'CTLSPEC AG (%s)' % ' & '.join('((!rain & q%d = L) -> u%d)' % (j, j) for j in z)]
            L += ['-- P3 upper threshold', 'CTLSPEC AG (%s)' % ' & '.join('((!rain & q%d = U) -> !u%d)' % (j, j) for j in z)]
            band = lambda j: '(!rain & (q%d = EL | q%d = B | q%d = EU))' % (j, j, j)
            L += ['-- P4 hold inside the band', 'CTLSPEC AG (%s)' % ' & '.join(
                '((u%d -> AX (%s -> u%d)) & (!u%d -> AX (%s -> !u%d)))' % (j, band(j), j, j, band(j), j) for j in z)]
            L += ['-- P5 pump rule', 'CTLSPEC AG (p <-> (%s))' % ' | '.join('u%d' % j for j in z)]
            L += ['-- P6 no lock-in', 'CTLSPEC AG (%s)' % ' & '.join('(EF u%d & EF !u%d)' % (j, j) for j in z)]
            open('%s/model_m%d.smv' % (folder, m), 'w', encoding='utf-8').write('\n'.join(L) + '\n')
    print('A3 NuSMV/nuXmv models written to', folder)


# ------------------------------------------------------------------ A4. counterexamples
def a4_cex():
    tl, tu = K.TL, K.TU
    out = []
    for key, cls, name, kind, f in E.MUT:
        if key not in ('M1', 'M5', 'M9', 'M12', 'M17', 'M20'): continue
        rule = f if kind == 'rule' else K.eq2
        pf = f if kind == 'pump' else K.pump
        _, _, v = K.check_props(rule, pf, tl, tu, 2)
        for prop in ('P1', 'P2', 'P3', 'P4', 'P5', 'P6'):
            if v[prop]:
                path = v[prop]
                # replay the path to show the valve vector after each step
                u = (0, 0); steps = []
                for qs, R in path:
                    u2 = tuple(rule(K.rep(q, tl, tu), R, u[j], tl, tu) for j, q in enumerate(qs))
                    steps.append(dict(regions=list(qs), rain=R, u_before=list(u), u_after=list(u2), pump=int(pf(list(u2)))))
                    u = u2
                out.append(dict(key=key, name=name, prop=prop, steps=steps))
                print('A4', key, prop, steps)
                break
    return out


# ------------------------------------------------------------------ A5. coverage, bracket, data quality
def a5_records():
    TL, TU = K.TL, K.TU
    F = K.FIELD; S = K.SIM
    res = {}
    # coverage
    sim_eval = sum(1 for r in S if K.determined(r[3], r[4]))
    fld_eval = len(F) - 1
    res['coverage'] = dict(sim=(sim_eval, len(S)), field=(fld_eval, len(F)), all=(sim_eval + fld_eval, len(S) + len(F)))
    # bracket condition for in-band field records (sparse logging, Section 3.6)
    br = []
    for k in range(1, len(F)):
        th0, th1, R0, R1, s = F[k - 1][4], F[k][4], F[k - 1][5], F[k][5], F[k - 1][6]
        dt = F[k][1] - F[k - 1][1]
        if K.determined(th1, R1):
            br.append((F[k][0], 'determined', None)); continue
        if s == 0: ok = min(th0, th1) >= TL
        else: ok = max(th0, th1) <= TU
        ok = ok and R0 == 0 and R1 == 0 and dt <= 24
        br.append((F[k][0], 'band', dict(prev_state=s, dt_h=round(dt, 2), bracket_ok=ok,
                                         consistent=F[k][6] == s)))
    res['bracket'] = br
    print('A5 bracket:', br)
    # data-quality indicators of the field log
    t = np.array([r[1] for r in F]); th = np.array([r[4] for r in F])
    T = np.array([r[2] for r in F]); RH = np.array([r[3] for r in F])
    dts = np.diff(t)
    tau = 24.0
    span = t[-1] - t[0]
    gaps = dts[dts > tau]
    q = {}
    q['completeness_time'] = 1 - gaps.sum() / span
    q['n_gaps'] = int((dts > tau).sum()); q['longest_gap_h'] = float(dts.max())
    valid = (th >= 0) & (th <= 100) & (RH >= 0) & (RH <= 100) & (T > -40) & (T < 60)
    q['validity'] = float(valid.mean())
    q['uniqueness'] = 1 - (len(t) - len(set(t))) / len(t)
    q['temporal_consistency'] = float((dts > 0).mean())
    rates = []
    for k in range(len(F) - 1):
        if dts[k] > tau: continue
        rates.append((th[k + 1] - th[k]) / dts[k])
    rates = np.array(rates)
    rmax = 10.05
    q['plausibility'] = float((np.abs(rates) <= rmax + 1e-9).mean()); q['n_intervals'] = int(len(rates))
    q['freshness_median_h'] = float(np.median(dts)); q['freshness_share_le_tau'] = float((dts <= tau).mean())
    ok, n = K.compliance_field([r[6] for r in F])
    q['decision_consistency'] = (ok, n)
    # configuration consistency: compliance of the same log under each crop configuration
    conf = {}
    for crop, (tl, tu) in K.CROPS.items():
        okc = nn = 0
        for k in range(1, len(F)):
            thk, Rk = F[k][4], F[k][5]
            nn += 1; okc += (F[k][6] == K.eq2(thk, Rk, F[k - 1][6], tl, tu))
        conf[crop] = (okc, nn)
    q['configuration'] = conf
    # simulation: within-zone spread of the only zone with node readings (Section 4.2)
    nodes = [40.47, 18.87, 31.67, 28.23]
    q['sim_spread_pp'] = max(nodes) - min(nodes)
    # sign (physical-response) consistency on the dry intervals
    dry = 0; okd = 0
    for k in range(len(F) - 1):
        if dts[k] > tau or F[k][5] or F[k + 1][5]: continue
        dry += 1; r = (th[k + 1] - th[k]) / dts[k]
        okd += (r > 0) == (F[k][6] == 1)
    q['response_consistency'] = (okd, dry)
    res['dq'] = q
    for k, v in q.items(): print('A5 DQ', k, v)
    return res


def main():
    OUT['A1_cost'] = a1_cost()
    OUT['A2_ctl'], OUT['A2_agree'] = a2_ctl()
    a3_smv()
    OUT['A4_cex'] = a4_cex()
    OUT['A5'] = a5_records()
    json.dump(OUT, open('results_formal.json', 'w', encoding='utf-8'), ensure_ascii=False, indent=1, default=str)


if __name__ == '__main__':
    main()
