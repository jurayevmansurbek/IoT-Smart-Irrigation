Code S1 - verification scripts (revision v7)

Python 3.12, NumPy, SciPy, Matplotlib.

checks.py              rule, explicit-state model checker, conformance grid, seeded faults M1-M23, field/simulation records
extended.py            closed-loop simulation helpers and offset/noise sensitivity (results_extended.json)
formal_revision.py     A1 cost and memory; A2 independent CTL fixpoint checker; A3 NuSMV/nuXmv export (smv/);
                       A4 counterexamples; A5 coverage, interval feasibility and data-quality indicators -> results_formal.json
sim_revision.py        B1 Monte Carlo statistics (bootstrap, Wilcoxon) -> mc_raw.json; B2 band width and points per zone;
                       B3 fault injection with ground truth; B4 robustness grid -> results_sim.json
figs_v7.py             Figures 5, 7, 8 and 9
timing_alone.json      run times measured on an otherwise idle computer (Table 9 of the manuscript)
smv/model_m1..6.smv    NuSMV/nuXmv models with the CTL properties P1-P6 (exported, not run in the study),
                       e.g.  nuXmv smv/model_m2.smv

Run order: python formal_revision.py ; python sim_revision.py ; python figs_v7.py
