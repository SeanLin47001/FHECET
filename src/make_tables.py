#!/usr/bin/env python3
"""LaTeX tables of Section 6 from the CSV files of fhecet_bench.py."""
import glob, math, os, sys
import pandas as pd

src = sys.argv[1]
T = pd.concat([pd.read_csv(f) for f in sorted(glob.glob(os.path.join(src, 'timing_n*.csv')))])
C = pd.concat([pd.read_csv(f) for f in sorted(glob.glob(os.path.join(src, 'comm_n*.csv')))])
E = pd.concat([pd.read_csv(os.path.join(src, f)) for f in ('errors_k128_n64_128.csv', 'errors_k128_n256.csv')])
NS = sorted(T.n.unique()); LS = sorted(T.L.unique())

def dec_places(x):
    if x <= 0: return 2
    return max(0, 2 - int(math.floor(math.log10(x))))

def pm(m, s):
    d = dec_places(m)
    return '$%.*f \\pm %.*f$' % (d, m, d, s)

def val(op, n, L, what='mean'):
    r = T[(T.op == op) & (T.n == n) & (T.L == L)]
    assert len(r) == 1, (op, n, L)
    return float(r[what].iloc[0])

def cell(op, n, L):
    return pm(val(op, n, L), val(op, n, L, 'std'))

out = []
# ------------------------------------------------------------------ Table: GSW operations
out.append('% ---- Table: GSW operations')
for n in NS:
    for i, L in enumerate(LS):
        first = '\\multirow{3}{*}{%d}' % n if i == 0 else ''
        out.append('%s & $2^{%d}$ & %s \\\\' % (first, L, ' & '.join(cell(op, n, L) for op in ('Setup', 'Enc', 'Dec', 'Add', 'Mul', 'MulConst'))))
    out.append('\\hline' if n != NS[-1] else '')
# ------------------------------------------------------------------ Table: FHECET operations
out.append('% ---- Table: FHECET operations')
for n in NS:
    for i, L in enumerate(LS):
        first = '\\multirow{3}{*}{%d}' % n if i == 0 else ''
        cells = [cell('TestParmGen.offline_steps_1_3', n, L), cell('TestParmGen.total', n, L),
                 cell('TestTrapGen (one helper)', n, L), cell('Test', n, L)]
        out.append('%s & $2^{%d}$ & %s \\\\' % (first, L, ' & '.join(cells)))
    out.append('\\hline' if n != NS[-1] else '')
# ------------------------------------------------------------------ Table: cost of one test and alternatives
out.append('% ---- Table: one test, communication and latency')
def b(item, n, L):
    r = C[(C['item'] == item) & (C.n == n) & (C.L == L)]
    assert len(r) == 1, (item, n, L)
    return int(r['bytes'].iloc[0])
def mb(x):
    v = x / 1e6
    return '%.*f' % (dec_places(v), v)
def kb(x):
    v = x / 1e3
    return '%.*f' % (max(1, dec_places(v)) if v < 10 else dec_places(v), v)
def ms(x):
    return '%.*f' % (dec_places(x), x)
for L in (32, 64):
    for n in NS:
        off = b('offline user->helpers (all ell)', n, L)
        on = b('online CSP->helpers (all ell)', n, L) + b('online helpers->CSP (all ell)', n, L)
        lat_ms = val('TestTrapGen (one helper)', n, L) + val('Test', n, L) + on * 8 / 1e9 * 1e3
        ud = b('baseline user-decrypt CSP->user', n, L)
        th = b('baseline threshold-decrypt CSP->helpers (all ell)', n, L) + b('baseline threshold-decrypt helpers->CSP (all ell)', n, L)
        first = '\\multirow{4}{*}{$2^{%d}$}' % L if n == NS[0] else ''
        out.append('%s & %d & %s & %s & %s & %s & %s & %s & %s \\\\' % (
            first, n, mb(off), mb(on), ('%.2f' % (lat_ms / 1e3)) if lat_ms >= 1000 else ('%.3f' % (lat_ms / 1e3)),
            kb(ud), ms(val('Baseline: user decrypts (Dec + compare)', n, L)),
            kb(th), ms(val('Baseline: threshold decryption without smudging', n, L))))
    out.append('\\hline' if L == 32 else '')
# ------------------------------------------------------------------ Table: error rates
out.append('% ---- Table: false negatives and false positives')
def sci(x):
    x = float(x)
    if x >= 0.1:
        return '%.2f' % x
    if x >= 0.01:
        return '%.3f' % x
    e = int(math.floor(math.log10(x)))
    return '%.1f\\cdot 10^{%d}' % (x / 10 ** e, e)
rows = []
for (n, L), g in E.groupby(['n', 'L']):
    cells = []
    for sc in ('fresh', 'add', 'mulconst', 'mul'):
        r = g[(g.scenario == sc) & (g['case'] == 'FN (t = mu)')].iloc[0]
        bound = float(r['bound'])
        c = '$%d/%d$ ($%s$)' % (r.failures, r.trials, sci(bound) if bound < 1 else '1')
        if sc == 'mul' and r['dec_correct'].startswith('0/'):
            c += '$^{\\dagger}$'
        cells.append(c)
    fp = g[g['case'].str.startswith('FP')]
    fpb = sorted(set(fp[fp.scenario != 'mul']['bound']))
    cells.append('$%d/%d$' % (fp.failures.sum(), fp.trials.sum()))
    rows.append((n, L, cells))
for n in sorted(set(r[0] for r in rows)):
    sub = [r for r in rows if r[0] == n]
    for i, (n_, L, cells) in enumerate(sub):
        first = '\\multirow{%d}{*}{%d}' % (len(sub), n) if i == 0 else ''
        out.append('%s & $2^{%d}$ & %s \\\\' % (first, L, ' & '.join(cells)))
    out.append('\\hline' if n != 256 else '')
open('tables_body.tex', 'w').write('\n'.join(out) + '\n')
print('\n'.join(out))
