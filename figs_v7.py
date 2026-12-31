# -*- coding: utf-8 -*-
"""Figures of revision v7 drawn from results_formal.json, results_sim.json and mc_raw.json:
scalability, fault-detection heatmap, Monte Carlo strategy comparison, sensitivity and robustness."""
import json, sys
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
import extended as E

sys.stdout.reconfigure(encoding='utf-8')
plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 8, 'axes.spines.top': False,
                     'axes.spines.right': False, 'axes.edgecolor': '#888888', 'axes.linewidth': 0.6,
                     'xtick.color': '#444444', 'ytick.color': '#444444', 'axes.labelcolor': '#191919',
                     'axes.titlesize': 8.5, 'axes.titleweight': 'bold', 'axes.titlelocation': 'left',
                     'legend.frameon': False, 'legend.fontsize': 7, 'grid.color': '#e6e6e6', 'grid.linewidth': 0.5})
S = ['#257de0', '#f47230', '#00b894', '#f2a600', '#ee7fac', '#008a17', '#6a4ce2', '#ec4647']
TXT = '#191919'; TXT2 = '#666666'
F = json.load(open('results_formal.json', encoding='utf-8'))
Rs = json.load(open('results_sim.json', encoding='utf-8'))
RAW = json.load(open('mc_raw.json'))


def grid(ax, axis='y'):
    ax.grid(True, axis=axis); ax.set_axisbelow(True)


# ------------------------------------------------------------------ scalability
def fig_scal():
    fig, axs = plt.subplots(1, 3, figsize=(7.4, 2.5), dpi=300)
    crops = ['cotton', 'vegetables', 'orchard']
    rows = F['A1_cost']; ctl = F['A2_ctl']
    m = np.arange(1, 7)
    tr = [r['transitions'] for r in rows if r['crop'] == 'cotton']
    st = [r['states'] for r in rows if r['crop'] == 'cotton']
    ax = axs[0]
    ax.plot(m, tr, '-o', color=S[0], lw=2, ms=4, label='transitions')
    ax.plot(m, st, '-s', color=S[1], lw=2, ms=4, label='reachable states')
    ax.set_yscale('log'); ax.set_xlabel('Number of zones m'); ax.set_ylabel('Count (per crop)')
    ax.set_title('(a) Model size'); ax.legend(loc='upper left'); grid(ax)
    ax = axs[1]
    for i, c in enumerate(crops[:1]):
        TA = json.load(open('timing_alone.json'))
        tb = [x[1] for x in TA]; tc = [x[2] for x in TA]
        mb = [k for k, v in zip(m, tb) if v > 0]; ax.plot(mb, [v for v in tb if v > 0], '-o', color=S[0], lw=2, ms=4, label='explicit-state (BFS)')
        ax.text(1.15, 2.5e-4, 'm = 1: BFS < 1 ms', fontsize=6, color=TXT2, ha='left')
        ax.plot(m, tc, '-s', color=S[2], lw=2, ms=4, label='CTL fixpoint')
    ax.set_yscale('log'); ax.set_ylim(1e-4, 300); ax.set_xlabel('Number of zones m'); ax.set_ylabel('Run time (s)')
    ax.set_title('(b) Run time, cotton'); ax.legend(loc='upper left'); grid(ax)
    ax = axs[2]
    pk = [r['peak_MiB'] for r in rows if r['crop'] == 'cotton']
    ax.bar(m, pk, color=S[0], width=0.6)
    for x, y in zip(m, pk): ax.text(x, y, '%.2f' % y, ha='center', va='bottom', fontsize=6.5, color=TXT)
    ax.set_xlabel('Number of zones m'); ax.set_ylabel('Peak memory (MiB)')
    ax.set_title('(c) Memory, explicit-state'); grid(ax)
    for a in axs: a.set_xticks(m)
    fig.tight_layout(); fig.savefig('fig_new/fig_scalability.png', bbox_inches='tight', facecolor='white')


# ------------------------------------------------------------------ heatmap
def fig_heat():
    rows, score, per = E.mutation()
    fig = plt.figure(figsize=(7.4, 6.2), dpi=300)
    gs = fig.add_gridspec(1, 2, width_ratios=[1.0, 1.35], wspace=0.95)
    ax = fig.add_subplot(gs[0])
    cols = ['MC', 'Grid', 'C sim.', 'C field', 'All']
    M = np.zeros((len(rows), 5)); NA = np.zeros_like(M, bool)
    for i, r in enumerate(rows):
        M[i] = [r['mc'], r['grid'], r['csim'], r['cfield'], r['mc'] or r['grid'] or r['csim'] or r['cfield']]
        NA[i, 1] = r['gs'] in ('n/a', 'not modelled'); NA[i, 0] = r['mcs'] == 'not modelled'
        NA[i, 2] = r['css'].startswith('n/a'); NA[i, 3] = r['cfs'].startswith('n/a')
    cmap = LinearSegmentedColormap.from_list('b', ['#eef3fa', '#257de0'])
    ax.imshow(M, cmap=cmap, vmin=0, vmax=1, aspect='auto')
    for i in range(M.shape[0]):
        for j in range(5):
            if NA[i, j]:
                ax.add_patch(plt.Rectangle((j - 0.5, i - 0.5), 1, 1, fc='white', ec='#bbbbbb', hatch='////', lw=0))
                ax.text(j, i, 'n/a', ha='center', va='center', fontsize=5.2, color=TXT2)
            else:
                ax.text(j, i, '✓' if M[i, j] else '–', ha='center', va='center', fontsize=6.5,
                        color='white' if M[i, j] else TXT2)
    ax.set_xticks(range(5)); ax.set_xticklabels(cols, rotation=90, fontsize=6.4)
    ax.set_yticks(range(len(rows))); SHORT = {'M1': 'hold branch removed', 'M2': '≤ θL opens', 'M3': '≥ θU closes', 'M4': 'no rain override',
             'M5': 'rain checked late', 'M6': 'rain polarity inverted', 'M7': 'band forced closed',
             'M8': 'band forced open', 'M9': 'thresholds swapped', 'M10': 'vegetable thresholds',
             'M11': 'orchard thresholds', 'M12': 'θL − 1 pp', 'M13': 'θL + 1 pp', 'M14': 'θL − 0.5 pp',
             'M15': 'θL + 0.5 pp', 'M16': 'θU − 1 pp', 'M17': 'θU + 1 pp', 'M18': 'θU − 0.5 pp', 'M19': 'θU + 0.5 pp',
             'M20': 'pump AND', 'M21': 'pump = zone 1', 'M22': 'log before decision', 'M23': 'state not restored'}
    ax.set_yticklabels(['%s  %s' % (r['key'], SHORT[r['key']]) for r in rows], fontsize=6.2)
    ax.xaxis.tick_top(); ax.tick_params(length=0)
    for sp in ax.spines.values(): sp.set_visible(False)
    ax.set_xticks(np.arange(-0.5, 5, 1), minor=True); ax.set_yticks(np.arange(-0.5, len(rows), 1), minor=True)
    ax.grid(which='minor', color='white', lw=1.5); ax.tick_params(which='minor', length=0)
    ax.set_title('(a) 23 seeded faults', pad=30)
    ax2 = fig.add_subplot(gs[1])
    T = Rs['B3_table']; scr = ['completeness', 'validity', 'uniqueness', 'temporal', 'plausibility', 'cross_sensor',
                               'decision', 'response']
    lab = ['Compl.', 'Valid.', 'Uniq.', 'Order', 'Plaus.', 'Cross-\nsensor', 'C', 'r', 'Any']
    D = np.array([[t['det'][s] for s in scr] + [t['any']] for t in T])
    fpr = [Rs['B3_fpr'][s] for s in scr]
    D2 = np.vstack([D, [fpr + [Rs['B3_summary']['FPR']]]])
    cmap2 = LinearSegmentedColormap.from_list('b', ['#f4f7fb', '#9cc3ef', '#257de0', '#0b3f80'])
    ax2.imshow(D2, cmap=cmap2, vmin=0, vmax=1, aspect='auto')
    for i in range(D2.shape[0]):
        for j in range(D2.shape[1]):
            v = D2[i, j]
            ax2.text(j, i, '%.0f' % (100 * v) if v > 0 else '0', ha='center', va='center', fontsize=6,
                     color='white' if v > 0.55 else TXT)
    ax2.axhline(len(T) - 0.5, color=TXT, lw=0.8)
    ax2.set_xticks(range(len(lab))); ax2.set_xticklabels(lab, fontsize=6.0, rotation=90)
    ax2.set_yticks(range(len(T) + 1)); ax2.set_yticklabels([t['name'] for t in T] + ['Fault-free logs (false alarms)'], fontsize=6.2)
    ax2.xaxis.tick_top(); ax2.tick_params(length=0)
    for sp in ax2.spines.values(): sp.set_visible(False)
    ax2.set_xticks(np.arange(-0.5, len(lab), 1), minor=True); ax2.set_yticks(np.arange(-0.5, len(T) + 1, 1), minor=True)
    ax2.grid(which='minor', color='white', lw=1.5); ax2.tick_params(which='minor', length=0)
    ax2.set_title('(b) 12 injected faults: detection (%)', pad=30)
    fig.savefig('fig_new/fig_heatmap.png', bbox_inches='tight', facecolor='white')


# ------------------------------------------------------------------ Monte Carlo
def fig_mc():
    names = list(RAW)
    short = ['S1', 'S2', 'S3', 'S4', 'S5']
    fig, axs = plt.subplots(1, 3, figsize=(7.4, 2.6), dpi=300)
    spec = [('starts_per_day', '(a) Pump starts per day', True),
            ('pct_below', '(b) Time below θ$_L$ (%)', False),
            ('pump_h_rain', '(c) Pumping during rain (h/30 d)', False)]
    for ax, (k, t, lg) in zip(axs, spec):
        data = [np.asarray(RAW[n][k]) for n in names]
        bp = ax.boxplot(data, widths=0.55, patch_artist=True, showfliers=False,
                        medianprops=dict(color=TXT, lw=1.2), whiskerprops=dict(color=TXT2, lw=0.8),
                        capprops=dict(color=TXT2, lw=0.8), boxprops=dict(lw=0))
        for i, b in enumerate(bp['boxes']):
            b.set_facecolor(S[0] if i == 4 else '#b9c7d8')
        ax.set_xticks(range(1, 6)); ax.set_xticklabels(short)
        if lg: ax.set_yscale('log')
        ax.set_title(t); grid(ax)
        for i, d in enumerate(data):
            ax.text(i + 1, ax.get_ylim()[1] if not lg else ax.get_ylim()[1], '%.2f' % d.mean(), ha='center',
                    va='top', fontsize=6, color=TXT2)
    axs[0].set_ylabel('Value across 400 runs')
    fig.text(0.5, -0.02, 'S1 single sensor, single threshold; S2 single sensor + hysteresis; S3 zone mean, single threshold; '
             'S4 zone mean + hysteresis, no rain override; S5 proposed. Numbers: means. Simulated data.',
             ha='center', fontsize=6.3, color=TXT2)
    fig.tight_layout(); fig.savefig('fig_new/fig_mc.png', bbox_inches='tight', facecolor='white')


# ------------------------------------------------------------------ sensitivity and robustness
def fig_sens():
    fig, axs = plt.subplots(2, 3, figsize=(7.4, 4.9), dpi=300)
    b = Rs['B2']['band']; p = Rs['B2']['points']
    w = [x['width'] for x in b]
    ax = axs[0, 0]; ax.plot(w, [x['starts'] for x in b], '-o', color=S[0], lw=2, ms=4)
    ax.set_yscale('log'); ax.set_xlabel('Hysteresis band width (pp)'); ax.set_ylabel('Pump starts per day')
    ax.set_title('(a) Band width: switching'); grid(ax)
    ax = axs[0, 1]
    ax.plot(w, [x['below'] for x in b], '-o', color=S[1], lw=2, ms=4, label='below θ$_L$')
    ax.plot(w, [x['above'] for x in b], '-s', color=S[2], lw=2, ms=4, label='above θ$_U$')
    ax.set_xlabel('Hysteresis band width (pp)'); ax.set_ylabel('Time outside 65–85% (%)')
    ax.set_title('(b) Band width: soil'); ax.legend(); grid(ax)
    ax = axs[0, 2]
    n = [x['n'] for x in p]
    ax.plot(n, [x['below'] for x in p], '-o', color=S[1], lw=2, ms=4, label='below θ$_L$')
    ax.plot(n, [x['above'] for x in p], '-s', color=S[2], lw=2, ms=4, label='above θ$_U$')
    ax.set_xscale('log', base=2); ax.set_xticks(n); ax.set_xticklabels(n)
    ax.set_xlabel('Measurement points per zone'); ax.set_ylabel('Time (%)')
    ax.set_title('(c) Zone averaging'); ax.legend(); grid(ax)
    G = Rs['B4_grid']
    ints = sorted(set(g['log_min'] for g in G)); drops = sorted(set(g['drop'] for g in G))
    for j, (key, tl, yl) in enumerate([('coverage', '(d) Verification coverage κ', 'κ (%)'),
                                       ('mean_det', '(e) Detection, 8 faults', 'Mean detection rate (%)')]):
        ax = axs[1, j]
        for i, d in enumerate(drops):
            ys = [100 * next(g[key] for g in G if g['log_min'] == lm and g['drop'] == d) for lm in ints]
            ax.plot(ints, ys, '-o', color=S[i], lw=2, ms=4, label='%d%% records lost' % (100 * d))
        ax.set_xscale('log', base=2); ax.set_xticks(ints); ax.set_xticklabels(ints)
        ax.set_xlabel('Logging interval (min)'); ax.set_ylabel(yl); ax.set_title(tl); grid(ax)
        ax.set_ylim(0, 100)
        if j == 1: ax.legend(loc='lower left', fontsize=6.5)
    ax = axs[1, 2]
    ext = json.load(open('results_extended.json', encoding='utf-8'))['sensitivity']
    offs = sorted(set(r[0] for r in ext))
    for i, nz in enumerate((0.5, 1.0, 2.0)):
        ax.plot(offs, [next(r[5] for r in ext if r[0] == o and r[1] == nz) for o in offs], '-o', color=S[i], lw=2, ms=4,
                label='noise %.1f pp' % nz)
        ax.plot(offs, [next(r[4] for r in ext if r[0] == o and r[1] == nz) for o in offs], '--', color=S[i], lw=1.2)
    ax.set_xlabel('Offset SD (pp)'); ax.set_ylabel('Time outside band (%)')
    ax.set_title('(f) Offset and noise'); ax.plot([], [], '--', color=TXT2, lw=1.2, label='dashed: S1; solid: S5')
    ax.legend(fontsize=6); grid(ax)
    fig.tight_layout(); fig.savefig('fig_new/fig_sensitivity.png', bbox_inches='tight', facecolor='white')


if __name__ == '__main__':
    fig_scal(); fig_heat(); fig_mc(); fig_sens(); print('figures saved')
