#!/usr/bin/env python3
"""Benchmark of the revised FHECET construction (Section 4.3 of the 27 November 2026 manuscript).

  Fully Homomorphic Encryption with Constant Equality Test: A Collaborative Approach

Sub-commands
  selftest   checks the implementation on small parameters
  timing     measures every algorithm (mean, std, min, median over --repeat runs) and the
             communication of one equality test, plus two baselines
  errors     measures false-negative and false-positive rates of Test and compares them with
             the bounds of the theorems on false negatives and false positives

Arithmetic is exact modulo q = 2^L for every L <= 64. Vector-matrix products use numpy uint64
arithmetic, which wraps around modulo 2^64 and is therefore exact modulo q. Large
matrix-matrix products with a 0/1 or -1/0/1 right factor are computed in float64 on 32-bit limbs;
every partial sum stays below 2^53, so the result is exact as well.

The number of LWE samples is m = N + 2 lambda + 2 ceil(log2 N) by default, the smallest value
allowed by Lemma 7 (IND-CPA security of the ciphertexts); --m N restores m = N.

This program is for experiments only. It uses numpy's pseudorandom generator instead of a
cryptographic one and makes no attempt to resist side channels.
"""
import os
import sys


def _set_threads_before_numpy():
    """--threads must take effect before numpy loads its BLAS library."""
    if '--threads' in sys.argv:
        i = sys.argv.index('--threads')
        if i + 1 < len(sys.argv):
            for var in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS',
                        'VECLIB_MAXIMUM_THREADS', 'NUMEXPR_NUM_THREADS'):
                os.environ[var] = sys.argv[i + 1]


_set_threads_before_numpy()

import argparse  # noqa: E402
import csv  # noqa: E402
import datetime  # noqa: E402
import hashlib  # noqa: E402
import hmac  # noqa: E402
import json  # noqa: E402
import math  # noqa: E402
import platform  # noqa: E402
import secrets  # noqa: E402
import statistics  # noqa: E402
import subprocess  # noqa: E402
import time  # noqa: E402

import numpy as np  # noqa: E402

U64 = np.uint64
LOW32 = U64(0xFFFFFFFF)


# ---------------------------------------------------------------------------------------------
# Parameters
# ---------------------------------------------------------------------------------------------
def lemma7_m(N, lam):
    """Smallest m allowed by Lemma 7: m >= N + 2 lambda + 2 log2 N, with N = (n+1)L."""
    return N + 2 * lam + 2 * math.ceil(math.log2(N))


class Params:
    """Parameters of Section 4.3: q = 2^L, N = (n+1)L, m, chi (B-bounded), ell, kappa, r, lambda.

    m: None or 'lemma7' for lemma7_m(N, lam), 'N' for m = N, or an explicit number.
    """

    def __init__(self, n, L, ell=10, kappa=128, r=1, lam=128, m=None, sigma=3.2, bound=None):
        if not 2 <= L <= 64:
            raise ValueError('L must satisfy 2 <= L <= 64')
        if not 1 <= r <= L - 1:
            raise ValueError('r must satisfy 1 <= r <= L-1')
        self.n, self.L, self.ell, self.kappa, self.r, self.lam = n, L, ell, kappa, r, lam
        self.q = 1 << L
        self.n1 = n + 1
        self.N = (n + 1) * L
        if m is None or m == 'lemma7':
            self.m = lemma7_m(self.N, lam)
        elif m == 'N':
            self.m = self.N
        else:
            self.m = int(m)
        self.sigma = sigma
        self.B = bound if bound is not None else int(math.ceil(6 * sigma))
        self.mask = U64((1 << L) - 1) if L < 64 else U64(0xFFFFFFFFFFFFFFFF)
        if self.m >= 1 << 21 or self.N >= 1 << 21:
            raise ValueError('m and N must be below 2^21 for the exact float64 products')

    def as_dict(self):
        return dict(n=self.n, L=self.L, q='2^%d' % self.L, N=self.N, m=self.m, ell=self.ell,
                    kappa=self.kappa, r=self.r, lam=self.lam, sigma=self.sigma, B=self.B)

    def tag(self):
        return 'n%d_L%d_k%d_r%d' % (self.n, self.L, self.kappa, self.r)


# ---------------------------------------------------------------------------------------------
# Exact arithmetic modulo q = 2^L
# ---------------------------------------------------------------------------------------------
def to_u64(xf):
    """float64 array holding exact integers (|x| < 2^53) -> uint64 modulo 2^64."""
    return xf.astype(np.int64).view(U64)


def uniform(rng, shape, P):
    if P.L == 64:
        return rng.integers(0, 2 ** 64 - 1, size=shape, dtype=U64, endpoint=True)
    return rng.integers(0, 1 << P.L, size=shape, dtype=U64)


def chi(rng, size, P):
    """Rounded Gaussian with standard deviation sigma, truncated to [-B, B] by rejection."""
    x = np.rint(rng.normal(0.0, P.sigma, size)).astype(np.int64)
    bad = np.abs(x) > P.B
    while bad.any():
        x[bad] = np.rint(rng.normal(0.0, P.sigma, int(bad.sum()))).astype(np.int64)
        bad = np.abs(x) > P.B
    return x


def signed_to_q(x, P):
    """int64 array -> its residues modulo q as uint64."""
    return x.astype(np.int64).view(U64) & P.mask


def vecmat_q(x, C, P):
    """x in Z_q^K (uint64), C in Z_q^{K x M} (uint64) -> x^T C mod q. Exact by wrap-around."""
    return (x @ C) & P.mask


def mat_small(X, S, P):
    """X in Z_q^{a x K} or Z_q^K (uint64), S a float64 K x b matrix with entries in {-1, 0, 1}.

    Returns X S mod q. Each 32-bit limb of X is multiplied in float64; the partial sums are
    bounded by K * 2^32 < 2^53."""
    res = to_u64((X & LOW32).astype(np.float64) @ S)
    if P.L > 32:
        res = res + (to_u64((X >> U64(32)).astype(np.float64) @ S) << U64(32))
    return res & P.mask


def gadget_row(alpha, P):
    """(alpha * 2^j mod q)_{j=0..L-1} as uint64."""
    return np.array([(int(alpha) << j) % P.q for j in range(P.L)], dtype=U64)


def alpha_G(alpha, P):
    """The matrix alpha * G in Z_q^{(n+1) x N}, G = I_{n+1} (x) (1, 2, ..., 2^{L-1})."""
    out = np.zeros((P.n1, P.N), dtype=U64)
    idx = np.arange(P.n1)
    out.reshape(P.n1, P.n1, P.L)[idx, idx, :] = gadget_row(alpha, P)
    return out


def centered(x, P):
    """Residues modulo q (uint64) -> representatives in (-q/2, q/2] as Python-safe int64/float."""
    if P.L == 64:
        return x.view(np.int64)
    xi = x.astype(np.int64)
    return np.where(xi > (P.q >> 1), xi - P.q, xi)


# ---------------------------------------------------------------------------------------------
# GSW part of FHECET (Section 4.4)
# ---------------------------------------------------------------------------------------------
class Keys:
    pass


def setup(P, rng):
    """Setup(1^lambda, ell) -> (pk, sk, {sk_j}): LWE key pair and additive shares of sk."""
    K = Keys()
    A1 = uniform(rng, (P.n, P.m), P)
    s1 = uniform(rng, (P.n,), P)
    e = chi(rng, P.m, P)
    b = (vecmat_q(s1, A1, P) + signed_to_q(e, P)) & P.mask
    K.A = np.vstack([A1, b[None, :]])                       # (n+1) x m
    K.sk = np.concatenate([(U64(0) - s1) & P.mask, np.array([1], dtype=U64)])   # (-s', 1)
    K.e = e
    shares = [uniform(rng, (P.n1,), P) for _ in range(P.ell - 1)]
    last = K.sk.copy()
    for s in shares:
        last = (last - s) & P.mask
    K.shares = shares + [last]
    return K


def enc(mu, K, P, rng, chunk_bytes=1 << 27):
    """Enc_pk(mu) = A R + mu G with R uniform in {0,1}^{m x N}; R is sampled in row chunks."""
    A = K.A
    rows = max(1, min(P.m, chunk_bytes // (8 * P.N)))
    acc_lo = np.zeros((P.n1, P.N))
    acc_hi = np.zeros((P.n1, P.N)) if P.L > 32 else None
    A_lo = (A & LOW32).astype(np.float64)
    A_hi = (A >> U64(32)).astype(np.float64) if P.L > 32 else None
    for s in range(0, P.m, rows):
        e_ = min(P.m, s + rows)
        k = (e_ - s) * P.N
        bits = np.unpackbits(np.frombuffer(rng.bytes((k + 7) // 8), dtype=np.uint8), count=k)
        R = bits.reshape(e_ - s, P.N).astype(np.float64)
        acc_lo += A_lo[:, s:e_] @ R
        if acc_hi is not None:
            acc_hi += A_hi[:, s:e_] @ R
    c = to_u64(acc_lo)
    if acc_hi is not None:
        c = c + (to_u64(acc_hi) << U64(32))
    idx = np.arange(P.n1)
    c.reshape(P.n1, P.n1, P.L)[idx, idx, :] += gadget_row(mu, P)
    return c & P.mask


def mpdec_last_block(v, P):
    """MPDec on the last L entries v_k = 2^k mu + e_k of sk^T c (Equation (lastblock))."""
    q, L = P.q, P.L
    v = [int(x) for x in v]
    mu = 0
    for i in range(L):
        y = (v[L - 1 - i] - (mu << (L - 1 - i))) % q
        if 4 * min(y, q - y) >= q:          # |y| >= q/4  ->  bit 1
            mu |= 1 << i
    return mu


def dec(c, sk, P):
    """Dec_sk(c): only the last L columns of sk^T c are needed, so only those are computed."""
    v = vecmat_q(sk, c[:, P.n * P.L:], P)
    return mpdec_last_block(v, P)


def add(c1, c2, P):
    return (c1 + c2) & P.mask


def mul(c1, c2, P):
    """Mul(c1, c2) = c1 G^{-1}(c2), computed as sum_j C1_j B_j over the bit planes B_j of c2.

    Row i*L + j of G^{-1}(c2) is bit j of row i of c2, so c1 G^{-1}(c2) = sum_j C1_j B_j with
    C1_j = c1[:, j::L] and B_j = bit j of c2. All partial sums are below L (n+1) 2^32 < 2^53."""
    n1, L = P.n1, P.L
    c1r = c1.reshape(n1, n1, L)
    lo = np.ascontiguousarray((c1r & LOW32).astype(np.float64).transpose(2, 0, 1))
    hi = np.ascontiguousarray((c1r >> U64(32)).astype(np.float64).transpose(2, 0, 1)) if L > 32 else None
    acc_lo = np.zeros((n1, P.N))
    acc_hi = np.zeros((n1, P.N)) if hi is not None else None
    for j in range(L):
        Bj = ((c2 >> U64(j)) & U64(1)).astype(np.float64)
        acc_lo += lo[j] @ Bj
        if hi is not None:
            acc_hi += hi[j] @ Bj
    res = to_u64(acc_lo)
    if hi is not None:
        res = res + (to_u64(acc_hi) << U64(32))
    return res & P.mask


def mul_const(c, alpha, P):
    """Mul(c, alpha G) = c G^{-1}(alpha G); G^{-1}(alpha G) is block diagonal with L x L blocks D."""
    n1, L = P.n1, P.L
    g = [int(x) for x in gadget_row(alpha, P)]
    D = np.array([[(g[j] >> jp) & 1 for j in range(L)] for jp in range(L)], dtype=np.float64)
    c3 = c.reshape(n1, n1, L)
    res = to_u64((c3 & LOW32).astype(np.float64) @ D)
    if L > 32:
        res = res + (to_u64((c3 >> U64(32)).astype(np.float64) @ D) << U64(32))
    return res.reshape(n1, P.N) & P.mask


# ---------------------------------------------------------------------------------------------
# Equality test (TestParmGen, TestTrapGen, Test)
# ---------------------------------------------------------------------------------------------
def full_rank_mod2(Sig):
    """True if Sig mod 2 (N x kappa) has full column rank over Z_2."""
    cols = np.packbits((Sig & 1).astype(np.uint8).T, axis=1)
    basis = {}
    for row in cols:
        v = int.from_bytes(row.tobytes(), 'big')
        while v:
            p = v.bit_length() - 1
            if p in basis:
                v ^= basis[p]
            else:
                basis[p] = v
                break
        if v == 0:
            return False
    return True


def round_r(y, P):
    """Equation (round): floor(2^r y / q + 1/2) mod 2^r, ties rounded up; no overflow for L = 64."""
    sh = P.L - P.r
    out = (y >> U64(sh)) + ((y >> U64(sh - 1)) & U64(1))
    return out & U64((1 << P.r) - 1)


def H(rounded, P):
    """H: {0,1}^{r kappa} -> {0,1}^lambda, instantiated with SHA-256 truncated to lambda bits."""
    if P.r == 1:
        data = np.packbits(rounded.astype(np.uint8)).tobytes()
    else:
        data = rounded.astype(np.uint16 if P.r <= 16 else np.uint32).tobytes()
    return hashlib.sha256(data).digest()[:max(1, P.lam // 8)]


def wire(x, P):
    """Serialization of elements of Z_q with ceil(L/8) bytes each."""
    nbytes = (P.L + 7) // 8
    dt = {1: np.uint8, 2: np.uint16}.get(nbytes, np.uint32 if nbytes <= 4 else U64)
    return np.ascontiguousarray(x.astype(dt)).tobytes()


def pack_sigma(Sig):
    """2 bits per entry of Sig in {-1, 0, 1}."""
    return np.packbits(((Sig + 1).astype(np.uint8)[..., None] >> np.array([1, 0], dtype=np.uint8)) & 1).tobytes()


class ParamSet:
    pass


def test_parm_gen(t, K, P, rng, auth_keys=None):
    """TestParmGen_pk(t), steps (1)-(5). Returns (Delta_CSP, [Delta_helper_j], component times in ms)."""
    tm = {}
    t0 = time.perf_counter()
    Ps = [uniform(rng, (P.N,), P) for _ in range(P.ell)]                       # step (1)
    Psum = Ps[0].copy()
    for x in Ps[1:]:
        Psum = (Psum + x) & P.mask
    resample = 0
    while True:                                                                 # step (2)
        Sig = rng.integers(-1, 2, size=(P.N, P.kappa), dtype=np.int8)
        if full_rank_mod2(Sig):
            break
        resample += 1
    t1 = time.perf_counter()
    h = H(round_r(mat_small(Psum, Sig.astype(np.float64), P), P), P)          # step (3)
    t2 = time.perf_counter()
    ct = enc(t, K, P, rng)                                                      # step (4)
    t3 = time.perf_counter()
    test_id = rng.bytes(16)
    tags = [None] * P.ell
    if auth_keys is not None:                                                   # step (5)
        common = hashlib.sha256(test_id + pack_sigma(Sig) + wire(ct, P)).digest()
        tags = [hmac.new(auth_keys[j], common + wire(Ps[j], P), hashlib.sha256).digest()
                for j in range(P.ell)]
    t4 = time.perf_counter()
    tm['masks_and_sigma'] = (t1 - t0) * 1e3
    tm['reference_hash'] = (t2 - t1) * 1e3
    tm['enc_t'] = (t3 - t2) * 1e3
    tm['auth'] = (t4 - t3) * 1e3
    tm['offline_steps_1_3'] = (t2 - t0) * 1e3
    tm['total'] = (t4 - t0) * 1e3
    D_csp = (test_id, h)
    D_helpers = []
    for j in range(P.ell):
        d = ParamSet()
        d.test_id, d.P, d.Sig, d.ct, d.tag = test_id, Ps[j], Sig, ct, tags[j]
        D_helpers.append(d)
    return D_csp, D_helpers, tm, resample


class Helper:
    def __init__(self, j, share, auth_key):
        self.j, self.share, self.auth_key, self.used = j, share, auth_key, set()

    def trapgen(self, d, c, P):
        """TestTrapGen(Delta_helper_j, sk_j, c) -> w_j = (P_j + sk_j^T (c - c_t)) Sigma."""
        if self.auth_key is not None:
            common = hashlib.sha256(d.test_id + pack_sigma(d.Sig) + wire(d.ct, P)).digest()
            tag = hmac.new(self.auth_key, common + wire(d.P, P), hashlib.sha256).digest()
            if not hmac.compare_digest(tag, d.tag):
                raise ValueError('parameter set not authenticated')
        if d.test_id in self.used:
            raise ValueError('parameter set already used')
        self.used.add(d.test_id)
        cD = (c - d.ct) & P.mask
        x = (d.P + vecmat_q(self.share, cD, P)) & P.mask
        return mat_small(x, d.Sig.astype(np.float64), P)


def test(ws, D_csp, P):
    """Test({w_j}, Delta_CSP): True iff H(round(sum_j w_j)) = h."""
    w = ws[0].copy()
    for x in ws[1:]:
        w = (w + x) & P.mask
    return hmac.compare_digest(H(round_r(w, P), P), D_csp[1])


# ---------------------------------------------------------------------------------------------
# Baselines and analysis helpers
# ---------------------------------------------------------------------------------------------
def baseline_user_decrypt(c, t, K, P):
    """The CSP sends the last L columns of c to the user, who decrypts and compares (user online)."""
    return dec(c, K.sk, P) == t % P.q


def baseline_threshold_decrypt(c, t, K, P):
    """Threshold decryption without smudging noise: the combiner learns mu itself."""
    last = c[:, P.n * P.L:]
    parts = [vecmat_q(s, last, P) for s in K.shares]
    v = parts[0]
    for x in parts[1:]:
        v = (v + x) & P.mask
    return mpdec_last_block(v, P) == t % P.q


def noise_of(c, mu, K, P):
    """e_c of Definition 6: sk^T c - mu sk^T G, as centered integers (analysis only)."""
    v = vecmat_q(K.sk, c, P)
    z = vecmat_q(K.sk, alpha_G(1, P), P)
    return centered((v - (U64(mu % P.q) * z)) & P.mask, P)


def bound_fn(e_delta, P):
    corr = 1.0 - 2.0 ** P.kappa * (5.0 / 9.0) ** P.N if P.kappa * 1.0 < 0.848 * P.N else float('nan')
    l2 = float(np.sqrt(np.sum(e_delta.astype(np.float64) ** 2)))
    return min(1.0, P.kappa * 2 ** P.r * math.sqrt(2.0 / 3.0) * l2 / (P.q * corr))


def log2_bound_fp(e_delta, P):
    binf = float(np.max(np.abs(e_delta.astype(np.float64))))
    base = 2.0 / 3.0 + 2 ** P.r * binf / P.q
    corr = 1.0 - 2.0 ** P.kappa * (5.0 / 9.0) ** P.N
    val = P.kappa * math.log2(min(base, 1.0)) - math.log2(corr) if corr > 0 else 0.0
    return math.log2(2.0 ** val + 2.0 ** (-P.lam))


def wilson(k, n, z=1.96):
    if n == 0:
        return (float('nan'), float('nan'))
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return (max(0.0, c - h), min(1.0, c + h))


def comm_bytes(P):
    ct = P.n1 * P.N * ((P.L + 7) // 8)
    elem = (P.L + 7) // 8
    sig = (2 * P.N * P.kappa + 7) // 8
    d_helper = P.N * elem + sig + ct + 16 + 32
    return {
        'ciphertext_c': ct,
        'Delta_helper_j (P_j, Sigma, c_t, id, tag)': d_helper,
        'Delta_CSP (id, h)': 16 + max(1, P.lam // 8),
        'w_j': P.kappa * elem,
        'offline user->helpers (all ell)': P.ell * d_helper,
        'online CSP->helpers (all ell)': P.ell * ct,
        'online helpers->CSP (all ell)': P.ell * P.kappa * elem,
        'baseline user-decrypt CSP->user': P.n1 * P.L * elem,
        'baseline threshold-decrypt CSP->helpers (all ell)': P.ell * P.n1 * P.L * elem,
        'baseline threshold-decrypt helpers->CSP (all ell)': P.ell * P.L * elem,
    }


# ---------------------------------------------------------------------------------------------
# Environment information
# ---------------------------------------------------------------------------------------------
def environment():
    info = {
        'time': datetime.datetime.now().isoformat(timespec='seconds'),
        'platform': platform.platform(),
        'machine': platform.machine(),
        'processor': platform.processor(),
        'cpu_count': os.cpu_count(),
        'python': sys.version.split()[0],
        'numpy': np.__version__,
        'threads_env': {k: os.environ.get(k) for k in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS')},
    }
    try:
        if sys.platform.startswith('linux'):
            out = subprocess.run(['lscpu'], capture_output=True, text=True, timeout=10).stdout
            for line in out.splitlines():
                if line.startswith(('Model name', 'Socket(s)', 'Core(s) per socket', 'Thread(s) per core')):
                    k, v = line.split(':', 1)
                    info[k.strip()] = v.strip()
            with open('/proc/meminfo') as f:
                info['MemTotal'] = f.readline().split(':', 1)[1].strip()
        elif sys.platform == 'darwin':
            info['cpu'] = subprocess.run(['sysctl', '-n', 'machdep.cpu.brand_string'],
                                         capture_output=True, text=True, timeout=10).stdout.strip()
            info['MemTotal_bytes'] = subprocess.run(['sysctl', '-n', 'hw.memsize'],
                                                    capture_output=True, text=True, timeout=10).stdout.strip()
    except Exception as exc:  # noqa: BLE001
        info['cpu_info_error'] = repr(exc)
    try:
        cfg = np.show_config(mode='dicts')
        info['blas'] = cfg.get('Build Dependencies', {}).get('blas', {}).get('name')
    except Exception:  # noqa: BLE001
        pass
    try:
        import threadpoolctl
        info['threadpools'] = [{k: d.get(k) for k in ('internal_api', 'num_threads', 'version')}
                               for d in threadpoolctl.threadpool_info()]
    except Exception:  # noqa: BLE001
        pass
    return info


# ---------------------------------------------------------------------------------------------
# Self-test
# ---------------------------------------------------------------------------------------------
def run_selftest(args):
    rng = np.random.default_rng(args.seed if args.seed is not None else 2026)
    ok = True

    def check(name, cond):
        nonlocal ok
        print('  [%s] %s' % ('ok' if cond else 'FAIL', name))
        ok &= bool(cond)

    for L in (16, 32, 64):
        P = Params(n=8, L=L, ell=3, kappa=16, r=1, lam=128)
        print('L = %d (n = %d, N = %d, m = %d)' % (L, P.n, P.N, P.m))
        K = setup(P, rng)
        check('sk^T A = e^T', np.array_equal(vecmat_q(K.sk, K.A, P), signed_to_q(K.e, P)))
        tot = K.shares[0].copy()
        for s in K.shares[1:]:
            tot = (tot + s) & P.mask
        check('sum of shares = sk', np.array_equal(tot, K.sk))
        X = uniform(rng, (3, 50), P)
        S = rng.integers(-1, 2, size=(50, 4), dtype=np.int8)
        ref = [[sum(int(X[a, k]) * int(S[k, b]) for k in range(50)) % P.q for b in range(4)] for a in range(3)]
        check('exact product with a ternary matrix', [[int(v) for v in row] for row in mat_small(X, S.astype(np.float64), P)] == ref)
        x = uniform(rng, (20,), P)
        C = uniform(rng, (20, 7), P)
        ref = [sum(int(x[k]) * int(C[k, b]) for k in range(20)) % P.q for b in range(7)]
        check('exact vector-matrix product mod q', [int(v) for v in vecmat_q(x, C, P)] == ref)
        mus = [int(v) for v in uniform(rng, (5,), P)] + [0, 1, P.q - 1, P.q // 2]
        check('Dec(Enc(mu)) = mu for mu in Z_q', all(dec(enc(mu, K, P, rng), K.sk, P) == mu for mu in mus))
        a, b = int(uniform(rng, (), P)), int(uniform(rng, (), P))
        check('Add', dec(add(enc(a, K, P, rng), enc(b, K, P, rng), P), K.sk, P) == (a + b) % P.q)
        c2 = enc(b, K, P, rng)
        res = [dec(mul(enc(bit, K, P, rng), c2, P), K.sk, P) == (bit * b) % P.q for bit in (0, 1)]
        check('Mul with mu_1 in {0, 1}', all(res))
        c = enc(a, K, P, rng)
        g1 = mul(c, alpha_G(1, P), P)
        check('Mul(c, G) = c, that is, G G^{-1}(c) = c and c G^{-1}(G) = c', np.array_equal(g1, c))
        ginv = ((c2[:, None, :] >> np.arange(P.L, dtype=U64)[None, :, None]) & U64(1)).reshape(P.N, P.N)
        check('G G^{-1}(c2) = c2 for the explicit bit decomposition',
              np.array_equal((alpha_G(1, P) @ ginv) & P.mask, c2))
        check('Mul agrees with c1 G^{-1}(c2) computed with uint64 arithmetic',
              np.array_equal(mul(c, c2, P), (c @ ginv) & P.mask))
        e_c = noise_of(c, a, K, P)
        B1 = int(np.max(np.abs(e_c)))
        check('Lemma 1: noise of a fresh ciphertext at most m B', B1 <= P.m * P.B)
        alpha0 = int(uniform(rng, (), P))
        e_k = noise_of(mul_const(c, alpha0, P), (a * alpha0) % P.q, K, P)
        check('Lemma 2(c): noise after Mul by alpha G at most L B_1', int(np.max(np.abs(e_k))) <= P.L * B1)
        alpha = int(uniform(rng, (), P))
        check('Mul by a constant via alpha G', dec(mul_const(c, alpha, P), K.sk, P) == (a * alpha) % P.q)
        check('mul_const agrees with the general Mul', np.array_equal(mul_const(c, alpha, P), mul(c, alpha_G(alpha, P), P)))
        ys = np.array([0, (P.q >> 2) - 1, P.q >> 2, (P.q >> 1) - 1, P.q >> 1, P.q - 1], dtype=U64)
        exp = [((2 * (2 ** P.r) * int(y) + P.q) // (2 * P.q)) % (2 ** P.r) for y in ys]
        check('rounding with ties rounded up', [int(v) for v in round_r(ys, P)] == exp)
        eye = np.zeros((40, 5), dtype=np.int8)
        eye[np.arange(5), np.arange(5)] = 1
        dup = eye.copy()
        dup[:, 4] = dup[:, 3]
        check('rank test over Z_2', full_rank_mod2(eye) and not full_rank_mod2(dup))
        if L >= 32:
            keys = [secrets.token_bytes(32) for _ in range(P.ell)]
            helpers = [Helper(j, K.shares[j], keys[j]) for j in range(P.ell)]
            mu = int(uniform(rng, (), P))
            c = enc(mu, K, P, rng)
            outs = []
            for t in (mu, (mu + 1) % P.q, (mu + P.q // 2) % P.q, int(uniform(rng, (), P))):
                Dc, Dh, _, _ = test_parm_gen(t, K, P, rng, keys)
                outs.append(test([helpers[j].trapgen(Dh[j], c, P) for j in range(P.ell)], Dc, P))
            check('Test: True for t = mu, False for three t != mu', outs == [True, False, False, False])
            try:
                helpers[0].trapgen(Dh[0], c, P)
                check('a parameter set cannot be used twice', False)
            except ValueError:
                check('a parameter set cannot be used twice', True)
            Dc, Dh, _, _ = test_parm_gen(mu, K, P, rng, keys)
            Dh[0].tag = bytes(32)
            try:
                helpers[0].trapgen(Dh[0], c, P)
                check('a parameter set with a wrong tag is rejected', False)
            except ValueError:
                check('a parameter set with a wrong tag is rejected', True)
    print('SELFTEST', 'PASSED' if ok else 'FAILED')
    return 0 if ok else 1


# ---------------------------------------------------------------------------------------------
# Timing
# ---------------------------------------------------------------------------------------------
def stats(xs):
    return dict(mean=statistics.fmean(xs), std=statistics.stdev(xs) if len(xs) > 1 else 0.0,
                min=min(xs), median=statistics.median(xs), reps=len(xs))


def timed(fn, *a, **k):
    t0 = time.perf_counter()
    out = fn(*a, **k)
    return out, (time.perf_counter() - t0) * 1e3


def time_one(P, args, rng):
    """All measurements for one parameter set. Returns (raw times, correctness flags, extra info)."""
    ops = set(args.ops)
    R = {}
    flags = {}

    def rec(name, ms):
        R.setdefault(name, []).append(ms)

    def flag(name, good):
        f = flags.setdefault(name, [0, 0])
        f[0] += int(bool(good))
        f[1] += 1

    keys = [secrets.token_bytes(32) for _ in range(P.ell)] if args.auth == 'hmac' else None
    resamples = 0
    for rep in range(args.warmup + args.repeat):
        keep = rep >= args.warmup
        K, ms = timed(setup, P, rng)
        if keep:
            rec('Setup', ms)
        helpers = [Helper(j, K.shares[j], keys[j] if keys else None) for j in range(P.ell)]
        mu1, mu2 = int(uniform(rng, (), P)), int(uniform(rng, (), P))
        c1, ms = timed(enc, mu1, K, P, rng)
        if keep:
            rec('Enc', ms)
        c2 = enc(mu2, K, P, rng)
        out, ms = timed(dec, c1, K.sk, P)
        if keep:
            rec('Dec', ms)
            flag('Dec correct (fresh)', out == mu1)
        out, ms = timed(add, c1, c2, P)
        if keep:
            rec('Add', ms)
            flag('Dec correct (Add)', dec(out, K.sk, P) == (mu1 + mu2) % P.q)
        if 'mul' in ops:
            bit = rep % 2
            cb = enc(bit, K, P, rng)
            out, ms = timed(mul, cb, c2, P)
            if keep:
                rec('Mul', ms)
                flag('Dec correct (Mul, mu_1 in {0,1})', dec(out, K.sk, P) == (bit * mu2) % P.q)
        alpha = int(uniform(rng, (), P))
        out, ms = timed(mul_const, c1, alpha, P)
        if keep:
            rec('MulConst', ms)
            flag('Dec correct (MulConst)', dec(out, K.sk, P) == (alpha * mu1) % P.q)
        # equality test against t = mu1 (expected True) and t = mu1 + 1 (expected False)
        for t, expect in ((mu1, True), ((mu1 + 1) % P.q, False)):
            (Dc, Dh, tm, rs) = test_parm_gen(t, K, P, rng, keys)
            resamples += rs
            ws = []
            per_helper = []
            for j in range(P.ell):
                w, ms = timed(helpers[j].trapgen, Dh[j], c1, P)
                ws.append(w)
                per_helper.append(ms)
            out, ms_test = timed(test, ws, Dc, P)
            if keep:
                for k, v in tm.items():
                    rec('TestParmGen.' + k, v)
                rec('TestTrapGen (one helper)', statistics.fmean(per_helper))
                rec('TestTrapGen (all helpers, sequential)', sum(per_helper))
                rec('Test', ms_test)
                flag('Test outcome for t = mu' if expect else 'Test outcome for t = mu + 1', out == expect)
        out, ms = timed(baseline_user_decrypt, c1, mu1, K, P)
        if keep:
            rec('Baseline: user decrypts (Dec + compare)', ms)
        out, ms = timed(baseline_threshold_decrypt, c1, mu1, K, P)
        if keep:
            rec('Baseline: threshold decryption without smudging', ms)
    return R, flags, {'sigma_resamples': resamples}


def run_timing(args):
    rng = np.random.default_rng(args.seed)
    os.makedirs(args.out, exist_ok=True)
    tag = args.tag or datetime.datetime.now().strftime('%Y%m%d_%H%M%S')
    env = environment()
    all_rows, comm_rows, report = [], [], {'environment': env, 'args': vars(args), 'results': []}
    print('environment:', json.dumps(env, ensure_ascii=False))
    for n in args.n:
        for L in args.logq:
            P = Params(n=n, L=L, ell=args.helpers, kappa=args.kappa, r=args.r, lam=args.lam,
                       m=args.m, sigma=args.sigma, bound=args.bound)
            print('\n=== n = %d, q = 2^%d, N = %d, m = %d, ell = %d, kappa = %d, r = %d ===' %
                  (n, L, P.N, P.m, P.ell, P.kappa, P.r), flush=True)
            t0 = time.perf_counter()
            R, flags, extra = time_one(P, args, rng)
            wall = time.perf_counter() - t0
            rows = []
            for op, xs in R.items():
                s = stats(xs)
                row = dict(n=n, L=L, kappa=P.kappa, r=P.r, ell=P.ell, m=P.m, op=op, **s)
                rows.append(row)
                print('  %-52s mean %11.3f ms  std %10.3f  min %11.3f  (reps %d)' % (op, s['mean'], s['std'], s['min'], s['reps']))
            for k, (good, tot) in flags.items():
                print('  check: %-45s %d / %d' % (k, good, tot))
            cb = comm_bytes(P)
            per_helper = next(r['mean'] for r in rows if r['op'] == 'TestTrapGen (one helper)')
            test_ms = next(r['mean'] for r in rows if r['op'] == 'Test')
            online_bytes = cb['online CSP->helpers (all ell)'] + cb['online helpers->CSP (all ell)']
            est = per_helper + test_ms + online_bytes * 8 / (args.bandwidth_mbps * 1e6) * 1e3
            print('  communication (bytes):')
            for k, v in cb.items():
                print('    %-52s %14d  (%.3f MB)' % (k, v, v / 1e6))
                comm_rows.append(dict(n=n, L=L, kappa=P.kappa, ell=P.ell, m=P.m, item=k, bytes=v))
            print('  estimated online latency of one test at %g Mbit/s: %.1f ms (helpers in parallel)' % (args.bandwidth_mbps, est))
            all_rows.extend(rows)
            report['results'].append(dict(params=P.as_dict(), raw_ms=R, checks=flags, comm_bytes=cb,
                                          est_online_latency_ms=est, wall_s=wall, **extra))
            # written after every parameter set, so that an interrupted run keeps its results
            with open(os.path.join(args.out, 'timing_%s.json' % tag), 'w') as f:
                json.dump(report, f, indent=1)
            for name, data in (('timing', all_rows), ('comm', comm_rows)):
                with open(os.path.join(args.out, '%s_%s.csv' % (name, tag)), 'w', newline='') as f:
                    w = csv.DictWriter(f, fieldnames=list(data[0].keys()))
                    w.writeheader()
                    w.writerows(data)
    print('\nwritten: %s/timing_%s.{csv,json}, comm_%s.csv' % (args.out, tag, tag))
    return 0


# ---------------------------------------------------------------------------------------------
# Error rates
# ---------------------------------------------------------------------------------------------
def make_ciphertext(kind, K, P, rng):
    """Ciphertext of a known message for the scenarios fresh, add, mulconst and mul."""
    if kind == 'fresh':
        mu = int(uniform(rng, (), P))
        return enc(mu, K, P, rng), mu
    if kind == 'add':
        a, b = int(uniform(rng, (), P)), int(uniform(rng, (), P))
        return add(enc(a, K, P, rng), enc(b, K, P, rng), P), (a + b) % P.q
    if kind == 'mulconst':
        a, alpha = int(uniform(rng, (), P)), int(uniform(rng, (), P))
        return mul_const(enc(a, K, P, rng), alpha, P), (a * alpha) % P.q
    if kind == 'mul':
        bit, b = int(rng.integers(0, 2)), int(uniform(rng, (), P))
        return mul(enc(bit, K, P, rng), enc(b, K, P, rng), P), (bit * b) % P.q
    raise ValueError(kind)


def run_errors(args):
    rng = np.random.default_rng(args.seed)
    os.makedirs(args.out, exist_ok=True)
    tag = args.tag or datetime.datetime.now().strftime('%Y%m%d_%H%M%S')
    rows = []
    for n in args.n:
        for L in args.logq:
            for kappa in args.kappa_list:
                P = Params(n=n, L=L, ell=args.helpers, kappa=kappa, r=args.r, lam=args.lam,
                           m=args.m, sigma=args.sigma, bound=args.bound)
                K = setup(P, rng)
                keys = [secrets.token_bytes(32) for _ in range(P.ell)] if args.auth == 'hmac' else None
                helpers = [Helper(j, K.shares[j], keys[j] if keys else None) for j in range(P.ell)]
                for kind in args.scenarios:
                    cases = [('FN (t = mu)', None)] + [('FP (delta = %s)' % d, d) for d in args.delta]
                    for label, dmode in cases:
                        fails, bounds, ninf, nl2, dec_ok = 0, [], [], [], 0
                        t0 = time.perf_counter()
                        c, mu = None, None
                        for trial in range(args.trials):
                            if trial % args.ct_reuse == 0:
                                c, mu = make_ciphertext(kind, K, P, rng)
                                dec_ok += int(dec(c, K.sk, P) == mu)
                            if dmode is None:
                                t = mu
                            elif dmode == 'half':
                                t = (mu + P.q // 2) % P.q
                            elif dmode == 'one':
                                t = (mu + 1) % P.q
                            else:
                                t = (mu + int(rng.integers(1, P.q - 1, endpoint=True, dtype=U64))) % P.q
                            Dc, Dh, _, _ = test_parm_gen(t, K, P, rng, keys)
                            out = test([helpers[j].trapgen(Dh[j], c, P) for j in range(P.ell)], Dc, P)
                            fails += int(out != (dmode is None))
                            cD = (c - Dh[0].ct) & P.mask
                            e_delta = noise_of(cD, (mu - t) % P.q, K, P)
                            ninf.append(float(np.max(np.abs(e_delta.astype(np.float64)))))
                            nl2.append(float(np.sqrt(np.sum(e_delta.astype(np.float64) ** 2))))
                            bounds.append(bound_fn(e_delta, P) if dmode is None else log2_bound_fp(e_delta, P))
                        lo, hi = wilson(fails, args.trials)
                        n_ct = (args.trials + args.ct_reuse - 1) // args.ct_reuse
                        row = dict(n=n, L=L, kappa=kappa, r=P.r, m=P.m, scenario=kind, case=label, trials=args.trials,
                                   failures=fails, rate=fails / args.trials, wilson95_low=lo, wilson95_high=hi,
                                   bound=('%.3e' % statistics.fmean(bounds)) if dmode is None
                                   else ('2^%.1f' % max(bounds)),
                                   max_noise_inf=max(ninf), mean_noise_l2=statistics.fmean(nl2),
                                   dec_correct='%d/%d' % (dec_ok, n_ct),
                                   seconds=time.perf_counter() - t0)
                        rows.append(row)
                        print('n=%d q=2^%d kappa=%d %-8s %-16s failures %d/%d (rate %.4g, 95%% CI [%.3g, %.3g])  '
                              'bound %s  max|e_Delta| %.0f  Dec %s' %
                              (n, L, kappa, kind, label, fails, args.trials, row['rate'], lo, hi, row['bound'],
                               row['max_noise_inf'], row['dec_correct']), flush=True)
                        with open(os.path.join(args.out, 'errors_%s.csv' % tag), 'w', newline='') as f:
                            w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
                            w.writeheader()
                            w.writerows(rows)
    with open(os.path.join(args.out, 'errors_%s_env.json' % tag), 'w') as f:
        json.dump({'environment': environment(), 'args': vars(args)}, f, indent=1)
    print('\nwritten: %s/errors_%s.csv' % (args.out, tag))
    return 0


# ---------------------------------------------------------------------------------------------
# Command line
# ---------------------------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest='cmd', required=True)

    def common(p):
        p.add_argument('--n', type=int, nargs='+', default=[64, 128], help='LWE dimensions n')
        p.add_argument('--logq', type=int, nargs='+', default=[32], help='L with q = 2^L (2..64)')
        p.add_argument('--helpers', type=int, default=10, help='number of helpers ell')
        p.add_argument('--r', type=int, default=1, help='bits kept per coordinate after rounding')
        p.add_argument('--lam', type=int, default=128, help='security parameter lambda (hash output bits)')
        p.add_argument('--m', default='lemma7',
                       help="LWE samples m: 'lemma7' (default) for N + 2 lambda + 2 ceil(log2 N) as required by "
                            "Lemma 7, 'N' for m = N, or a number")
        p.add_argument('--sigma', type=float, default=3.2, help='standard deviation of chi')
        p.add_argument('--bound', type=int, default=None, help='bound B of chi (default ceil(6 sigma))')
        p.add_argument('--auth', choices=['hmac', 'none'], default='hmac',
                       help='authenticate parameter sets with HMAC-SHA256 (stand-in for the authenticated channel)')
        p.add_argument('--seed', type=int, default=None, help='seed of the pseudorandom generator')
        p.add_argument('--threads', type=int, default=None, help='number of BLAS threads')
        p.add_argument('--out', default='results', help='output directory')
        p.add_argument('--tag', default=None, help='suffix of the output files')

    p = sub.add_parser('selftest', help='check the implementation on small parameters')
    p.add_argument('--seed', type=int, default=None)
    p.add_argument('--threads', type=int, default=None)

    p = sub.add_parser('timing', help='running times and communication')
    common(p)
    p.add_argument('--kappa', type=int, default=128, help='columns of Sigma')
    p.add_argument('--repeat', type=int, default=10, help='measured repetitions per operation')
    p.add_argument('--warmup', type=int, default=1, help='unmeasured warm-up repetitions')
    p.add_argument('--ops', nargs='+', default=['mul'], help="include 'mul' to time the general Mul")
    p.add_argument('--bandwidth-mbps', type=float, default=1000.0, help='bandwidth for the latency estimate')

    p = sub.add_parser('errors', help='false-negative and false-positive rates of Test')
    common(p)
    p.add_argument('--kappa', dest='kappa_list', type=int, nargs='+', default=[128], help='columns of Sigma')
    p.add_argument('--trials', type=int, default=200, help='tests per scenario and case')
    p.add_argument('--scenarios', nargs='+', default=['fresh', 'add', 'mulconst', 'mul'],
                   choices=['fresh', 'add', 'mulconst', 'mul'])
    p.add_argument('--delta', nargs='+', default=['random', 'half', 'one'], choices=['random', 'half', 'one'],
                   help='differences mu - t for the false-positive trials')
    p.add_argument('--ct-reuse', type=int, default=10, help='tests per tested ciphertext')

    args = ap.parse_args()
    if args.cmd == 'selftest':
        return run_selftest(args)
    if args.cmd == 'timing':
        return run_timing(args)
    return run_errors(args)


if __name__ == '__main__':
    sys.exit(main())
