#!/usr/bin/env python3
"""Core-SVP estimate of the primal (uSVP) attack on the LWE instances of FHECET (Section 6.2).

Cost model: BKZ with block size beta costs 2^(0.292 beta) (classical core-SVP, "BKZ.ADPS16").
Success condition of Alkim, Ducas, Poeppelmann and Schwabe (USENIX Security 2016):
    sigma * sqrt(beta) <= delta_beta^(2 beta - d) * q^(m'/d),   d = m' + n + 1,
optimized over the number m' of samples. The uniform secret is first transformed into the
normal form (secret distributed as the error), which uses n of the m = N samples.

Validation (run with --validate): reproduces the largest log q for 128-bit security in Table 2
(BKZ.ADPS16, classical, uniform secret, sigma ~ 3.2) of the Homomorphic Encryption Standard
(2018 version): n = 1024 -> 24, n = 2048 -> 46, n = 4096 -> 90.
Not a substitute for the lattice estimator of Albrecht, Player and Scott.

The default search over m' uses a coarse grid (about 800 values). With exact=True, every m'
is tried (requires NumPy for speed); this is used for the smallest dimensions with at least
128 bits (Section 6.6: n = 1363 for q = 2^32) and for n = 1400 (about 133 bits).
"""
import math
import sys


def delta(beta):
    return ((math.pi * beta) ** (1.0 / beta) * beta / (2 * math.pi * math.e)) ** (1.0 / (2 * (beta - 1)))


def primal_beta(n, logq, sigma=3.2, m_max=None, beta_min=50, exact=False):
    """Smallest block size beta (>= beta_min) for which the primal attack succeeds."""
    m_max = m_max or 4 * n + 2000
    np = None
    if exact:
        try:
            import numpy as np
        except ImportError:
            np = None
    step = 1 if exact else max(1, m_max // 800)
    if np is not None:
        mps = np.arange(1, m_max + 1, dtype=np.float64)
        ds = mps + n + 1
    for beta in range(beta_min, 6000):
        lhs = math.log2(sigma) + 0.5 * math.log2(beta)
        ld = math.log2(delta(beta))
        if np is not None:
            ok = (2 * beta <= ds) & (lhs <= (2 * beta - ds) * ld + mps * logq / ds)
            if ok.any():
                return beta
            continue
        for mp in range(1, m_max + 1, step):
            d = mp + n + 1
            if 2 * beta > d:
                continue
            if lhs <= (2 * beta - d) * ld + mp * logq / d:
                return beta
    return None


def bits(n, logq, sigma=3.2, m_max=None, exact=False):
    b = primal_beta(n, logq, sigma, m_max, exact=exact)
    return b, 0.292 * b


if __name__ == '__main__':
    if '--validate' in sys.argv:
        for n, lq in ((1024, 24), (1024, 25), (2048, 46), (2048, 47), (4096, 90), (4096, 91)):
            b, s = bits(n, lq)
            print('HES check n=%d log q=%d: beta=%d, %.1f bits' % (n, lq, b, s))
    print('FHECET parameter sets (sigma = 3.2, m = N = (n+1)L samples):')
    for n in (64, 128, 256, 512):
        for L in (16, 32, 64):
            b, s = bits(n, L, m_max=(n + 1) * L - n)
            print('  n=%4d q=2^%d: beta=%4d  core-SVP %s bits' % (n, L, b, ('%.1f' % s) if b > 50 else '< 15'))
    print('Smallest n with core-SVP >= 128 bits (coarse search in steps of 4, then every n with exact=True):')
    for L, start in ((16, 560), (32, 1300), (64, 2780)):
        for n in range(start, start + 400, 4):
            b, s = bits(n, L, m_max=(n + 1) * L - n)
            if s >= 128:
                for n2 in range(n - 4, n + 40):
                    b2, s2 = bits(n2, L, m_max=(n2 + 1) * L - n2, exact=True)
                    if s2 >= 128:
                        print('  q=2^%d: n=%d (beta=%d, %.2f bits)' % (L, n2, b2, s2))
                        break
                break
    b, s = bits(1400, 32, m_max=1401 * 32 - 1400, exact=True)
    print('n=1400 q=2^32: beta=%d, %.1f bits' % (b, s))
