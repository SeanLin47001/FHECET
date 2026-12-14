#!/usr/bin/env python3
"""FHECET benchmark on an NVIDIA GPU with PyTorch (version of 12 December 2026).

  Fully Homomorphic Encryption with Constant Equality Test: A Collaborative Approach

The program implements the construction of Section 4.3 exactly as fhecet_bench.py (the CPU program
of 28 November 2026, which must be in the same folder and is the reference of the self-test) and
moves the large matrix products to the GPU. Parameter sets with 128-bit LWE security that also
support a multiplication before the test, such as n = 2900 and q = 2^64 with kappa = 256, can then be
measured in hours instead of weeks.

Sub-commands
  selftest   compares every GPU operation bit by bit with fhecet_bench.py and runs every experiment
             once on tiny parameters (run it first on every machine)
  bigcheck   one checked run of every algorithm for one large parameter set; prints the time of
             every step and the projected durations of the experiments
  timing     running times of all algorithms, communication of one test, estimated online latency
  depth      supported multiplicative depth: decryption, noise and equality tests after balanced
             products of 1, 2, 4, ..., 2^D ciphertexts (depth 0, ..., D), with the a priori bound of
             Remark 2 and the bound of Theorem 2 evaluated with the actual noise
  errors     false-negative and false-positive rates for several keys, constants and circuits
             (fresh, add, mulconst, mul), compared with the bounds of Theorems 2 and 3
  summary    one table per parameter set built from the result files: LWE security estimate, hash
             output length, error bounds and measured rates, supported circuits, the terms of the
             simulation bound of Theorem 4, and the measured costs

Exact arithmetic. Keys and ciphertexts are int64 tensors on the GPU that hold the residues modulo
2^64 in two's complement; sums, differences and products of int64 tensors wrap around modulo 2^64,
which the self-test checks against NumPy uint64. The large products have a 0/1 right factor: Enc
computes A R, Mul computes c1 G^{-1}(c2) and MulConst computes c G^{-1}(alpha G). Every entry of the
left factor is written with ceil(L/8) balanced base-256 digits in [-128, 127], and every digit matrix
is multiplied with the 0/1 matrix on the int8 tensor cores (torch._int_mm, int32 accumulation). Every
partial sum is at most 128 K < 2^31 for an inner dimension K < 2^24, so the products are exact; they
are shifted by 8k bits and added modulo 2^64. At the start, every candidate configuration of
torch._int_mm (layout of the right factor, inner dimension in one piece or in pieces) is tried in a
separate process on every product size of the experiments, and the first one whose sampled entries
equal NumPy's is used (cached in gemm_probe_cache.json). With --gemm fp32, or if no configuration is
exact, the digit products are computed in float32 on chunks of at most 65,536 terms, so that every
partial sum is at most 2^23 and exact.

Division of work. The GPU computes Setup, Enc (also the encryption of the constant in TestParmGen),
Mul, MulConst, the masks and Sigma, the products of the helpers and the noise. The CPU computes
SHA-256 and HMAC for the authentication of the parameter sets (the helpers in parallel threads,
while the GPU computes their trapdoors), the rank test of Sigma, MPDec, the rounding and the hash H.
Ciphertexts that are not needed for a while are moved to host memory.

Shortcuts of the experiments errors and depth (they do not change the outcome of any test): every
tested ciphertext c and every encrypted constant c_t is used for several tests (--ct-reuse), each
with fresh masks P_j, a fresh Sigma and a fresh test identifier; c - c_t is computed once per pair
and shared by the helpers; the noise e_Delta, and hence the bounds of Theorems 2 and 3, is computed
once per pair. Given e_Delta, the outcome of a test depends only on P_j and Sigma (Theorem 2), so the
tests of one pair are independent. Parameter sets are authenticated only with --auth hmac.

Requires NumPy and PyTorch with CUDA. For experiments only: the generators of PyTorch and NumPy are
not cryptographic, and nothing resists side channels.
"""
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

import argparse  # noqa: E402
import concurrent.futures  # noqa: E402
import csv  # noqa: E402
import datetime  # noqa: E402
import gc  # noqa: E402
import glob  # noqa: E402
import hashlib  # noqa: E402
import hmac  # noqa: E402
import json  # noqa: E402
import math  # noqa: E402
import secrets  # noqa: E402
import shutil  # noqa: E402
import statistics  # noqa: E402
import subprocess  # noqa: E402
import tempfile  # noqa: E402
import time  # noqa: E402

import numpy as np  # noqa: E402

import fhecet_bench as ref  # noqa: E402

try:
    import torch  # noqa: E402
except ImportError:  # pragma: no cover
    torch = None

U64 = np.uint64
DEV = None             # torch.device, set by init_gpu
GEMM = 'int8'          # 'int8' (tensor cores) or 'fp32'
B_COLMAJOR = False     # whether torch._int_mm needs its right factor in column-major layout
BLOCK_COLS = 4096      # columns of the 0/1 factor produced at a time
ROW_CHUNK = 1 << 20    # rows of the left factor multiplied at a time (multiple of 32)
K_CHUNK = 0            # inner dimension per call of torch._int_mm (0: in one piece)
GEMM_DESC = ''         # configuration of the products, for the logs
GEMM_TOPS = None       # int8 throughput of the largest product, measured by the probe (10^12 op/s)
POOL = None            # threads of the CPU for hashing
OOM_RETRIES = 30
OOM_WAIT = 120
SCENARIOS = ['fresh', 'add', 'mulconst', 'mul']
DELTAS = ['random', 'half', 'one']


# ---------------------------------------------------------------------------------------------
# Device, conversions and exact arithmetic modulo q = 2^L
# ---------------------------------------------------------------------------------------------
def init_gpu(args, params=()):
    """Initializes the GPU once per process; params are the parameter sets whose products are probed."""
    global DEV, POOL, OOM_RETRIES, OOM_WAIT
    if torch is None:
        raise SystemExit('PyTorch is not installed (see README_zh-TW.md)')
    if getattr(args, 'seed', None) is not None:
        torch.manual_seed(args.seed)
    if DEV is not None:            # already initialized (the self-test runs the experiments)
        return
    if not torch.cuda.is_available():
        raise SystemExit('CUDA is not available to PyTorch: install PyTorch with CUDA support')
    DEV = torch.device(args.device)
    torch.cuda.set_device(DEV)
    torch.backends.cuda.matmul.allow_tf32 = False      # float32 products must be exact
    torch.set_float32_matmul_precision('highest')
    if args.block_cols is not None and (args.block_cols < 16 or args.block_cols % 8):
        raise SystemExit('--block-cols must be a multiple of 8 and at least 16')
    OOM_RETRIES, OOM_WAIT = args.oom_retries, args.oom_wait
    POOL = concurrent.futures.ThreadPoolExecutor(max_workers=max(1, args.cpu_threads or min(32, os.cpu_count() or 4)))
    choose_gemm(args, list(params))


def sync():
    torch.cuda.synchronize(DEV)


def free():
    """Return cached GPU memory to the driver, so that other users of a shared GPU can use it."""
    gc.collect()
    torch.cuda.empty_cache()


def i64(x):
    """NumPy uint64 or int64 array -> int64 tensor on the GPU with the same bits."""
    a = np.array(x, copy=True, order='C')
    if a.dtype == U64:
        a = a.view(np.int64)
    return torch.from_numpy(a).to(DEV)


def u64(t):
    """int64 tensor -> NumPy uint64 array with the same bits."""
    return t.contiguous().cpu().numpy().view(U64)


def red(t, P):
    """Residues modulo q (nothing to do for L = 64: int64 arithmetic wraps modulo 2^64)."""
    return t if P.L == 64 else t & ((1 << P.L) - 1)


def i64_scalar(v):
    """Python integer -> the int64 value with the same residue modulo 2^64."""
    v %= 1 << 64
    return v - (1 << 64) if v >= 1 << 63 else v


def pad_up(x, mult, low):
    return max(low, -(-x // mult) * mult)


def uniform_fill_(t, P, chunk=1 << 24):
    """Fills a contiguous int64 tensor with uniform residues modulo q (two 32-bit halves)."""
    flat = t.view(-1)
    for s in range(0, flat.numel(), chunk):
        e = min(flat.numel(), s + chunk)
        hi = torch.randint(-2 ** 31, 2 ** 31, (e - s,), dtype=torch.int64, device=DEV)
        lo = torch.randint(0, 2 ** 32, (e - s,), dtype=torch.int64, device=DEV)
        v = hi * 4294967296 + lo                  # every int64 value, without overflow
        flat[s:e] = v if P.L == 64 else v & ((1 << P.L) - 1)
    return t


def uniform_t(shape, P):
    return uniform_fill_(torch.empty(shape, dtype=torch.int64, device=DEV), P)


def vecmat_t(x, C, P, chunk=1 << 26):
    """x^T C modulo q for x in Z_q^K and C in Z_q^{K x M} (int64 tensors): products and sums wrap."""
    K_, M = C.shape
    cols = max(1, chunk // max(1, K_))
    xv = x.view(-1, 1)
    out = torch.empty(M, dtype=torch.int64, device=DEV)
    for s in range(0, M, cols):
        e = min(M, s + cols)
        out[s:e] = (xv * C[:, s:e]).sum(0)
    return red(out, P)


def vec_ternary(x, S, P, chunk=1 << 25):
    """x^T S modulo q for x in Z_q^N (int64) and S in {-1, 0, 1}^{N x kappa} (int8 tensor)."""
    N_, k = S.shape
    rows = max(1, chunk // max(1, k))
    xv = x.view(-1, 1)
    out = torch.zeros(k, dtype=torch.int64, device=DEV)
    for s in range(0, N_, rows):
        e = min(N_, s + rows)
        out += (xv[s:e] * S[s:e].to(torch.int64)).sum(0)
    return red(out, P)


def digits(X, P):
    """Balanced base-256 digits of X (rows x K, residues modulo q) as an int8 tensor (nd, rp, kp):
    X = sum_k 256^k D_k modulo 2^(8 nd), with nd = ceil(L/8), so also modulo q. Rows are padded to a
    multiple of 32 and columns to a multiple of 8 with zeros, as torch._int_mm requires."""
    rows, K_ = X.shape
    nd = (P.L + 7) // 8
    D = torch.zeros((nd, pad_up(rows, 32, 32), pad_up(K_, 8, 16)), dtype=torch.int8, device=DEV)
    step = max(1, (1 << 24) // max(1, K_))
    for r0 in range(0, rows, step):
        r1 = min(rows, r0 + step)
        x = X[r0:r1]
        carry = torch.zeros(x.shape, dtype=torch.int16, device=DEV)
        for k in range(nd):
            b = ((x >> (8 * k)) & 255).to(torch.int16) + carry     # in [0, 256]
            neg = b >= 128
            D[k, r0:r1, :K_] = torch.where(neg, b - 256, b).to(torch.int8)
            carry = neg.to(torch.int16)
    return D


# Candidate configurations of the int8 products, tried in this order: (layout of the right factor,
# inner dimension per call of torch._int_mm (0: in one piece), columns per block, rows per call).
# cuBLASLt has fast tensor-core kernels for a column-major right factor ("TN" in cuBLAS terms); with a
# row-major right factor and a very long inner dimension it failed on the RTX A6000 (12 December 2026).
CANDIDATES = [('col', 0, 4096, 1 << 20), ('col', 65536, 4096, 1 << 20), ('row', 65536, 4096, 1 << 20),
              ('col', 16384, 2048, 1 << 16), ('row', 16384, 2048, 1 << 16), ('row', 4096, 1024, 1 << 16)]


def k_bounds(K_, kc):
    """Pieces of the inner dimension: multiples of 8, at most kc long (a short tail is merged)."""
    if not kc or K_ <= kc:
        return [(0, K_)]
    out, s = [], 0
    while s < K_:
        e = min(K_, s + kc)
        if e < K_ and K_ - e < 64:
            e = K_
        out.append((s, e))
        s = e
    return out


def int_mm(a, b):
    """Exact a b (int32) for int8 a with entries in [-128, 127] and int8 b with entries in {0, 1}:
    every partial sum is at most 128 K < 2^31, also when the inner dimension is split."""
    if GEMM == 'int8':
        bounds = k_bounds(a.shape[1], K_CHUNK)
        if len(bounds) == 1:
            return torch._int_mm(a, b)
        acc = None
        for s, e in bounds:
            p = torch._int_mm(a[:, s:e], b[s:e])
            if acc is None:
                acc = p
            else:
                acc += p
        return acc
    out = None
    for s in range(0, a.shape[1], 65536):            # every partial sum is at most 128 * 2^16 = 2^23
        e = min(a.shape[1], s + 65536)
        p = torch.matmul(a[:, s:e].float(), b[s:e].float()).to(torch.int32)
        out = p if out is None else out + p
    return out


def prep_b(B):
    """The right factor in the layout of the chosen configuration."""
    return B.t().contiguous().t() if GEMM == 'int8' and B_COLMAJOR else B


def probe_shapes(params, bc, rc):
    """Every product (rows, inner dimension, columns) that the experiments compute for these parameter
    sets with bc columns per block and rc rows per call, and the small products of the self-test."""
    shapes = {(32, 16, 16), (32, 1000, 24), (128, 1000, 24), (64, 4096, 64), (32, 1 << 18, 16)}
    for P in params:
        rows = pad_up(P.n1, 32, 32)
        cols = {pad_up(min(bc, P.N), 8, 16)}
        if P.N > bc and P.N % bc:
            cols.add(pad_up(P.N % bc, 8, 16))
        for K_ in (pad_up(P.m, 8, 16), pad_up(P.N, 8, 16)):
            for c in cols:
                shapes.add((rows, K_, c))
        Lp = pad_up(P.L, 8, 16)
        rp2 = pad_up(P.n1 * P.n1, 32, 32)
        shapes.add((min(rc, rp2), Lp, Lp))
        if rp2 > rc and rp2 % rc:
            shapes.add((rp2 % rc, Lp, Lp))
    return sorted(shapes)


def run_probe(args):
    """Child process of probe_gemm: computes the products of --shapes in one configuration and compares
    sampled entries (including the largest partial sums) with NumPy. A failing CUDA call can leave the
    CUDA context unusable, so this never runs in the process of an experiment."""
    global DEV, GEMM, B_COLMAJOR, K_CHUNK
    DEV = torch.device(args.device)
    torch.cuda.set_device(DEV)
    GEMM, B_COLMAJOR, K_CHUNK = 'int8', args.layout == 'col', args.kchunk
    rng = np.random.default_rng(1)
    out = {'ok': True, 'shapes': []}
    for M, K_, N_ in json.loads(args.shapes):
        rec = {'shape': [M, K_, N_], 'ok': False}
        try:
            A = torch.randint(-128, 128, (M, K_), dtype=torch.int8, device=DEV)
            A[0] = -128
            B = torch.randint(0, 2, (K_, N_), dtype=torch.int8, device=DEV)
            B[:, 0] = 1
            Bp = prep_b(B)
            C = int_mm(A, Bp)
            torch.cuda.synchronize(DEV)
            best = float('inf')
            for _ in range(2):
                t0 = time.perf_counter()
                C = int_mm(A, Bp)
                torch.cuda.synchronize(DEV)
                best = min(best, time.perf_counter() - t0)
            rows = [0] + sorted(rng.choice(np.arange(1, M), size=min(3, M - 1), replace=False).tolist())
            cols = list(range(N_)) if N_ <= 64 else \
                [0] + sorted(rng.choice(np.arange(1, N_), size=63, replace=False).tolist())
            exp = A[rows].cpu().numpy().astype(np.int64) @ B[:, cols].cpu().numpy().astype(np.int64)
            got = C[rows][:, cols].cpu().numpy().astype(np.int64)
            rec['ok'] = bool(C.dtype == torch.int32 and np.array_equal(exp, got))
            rec['tops'] = 2.0 * M * K_ * N_ / max(best, 1e-9) / 1e12
            if not rec['ok']:
                rec['error'] = 'wrong entries'
        except Exception as exc:  # noqa: BLE001
            rec['error'] = ('%s: %s' % (type(exc).__name__, exc)).splitlines()[0][:400]
        out['shapes'].append(rec)
        if not rec['ok']:
            out['ok'] = False
            break
    print('PROBE_RESULT ' + json.dumps(out), flush=True)
    return 0


def _probe_child(args, layout, kc, shapes):
    cmd = [sys.executable, os.path.abspath(__file__), '_probe', '--device', args.device, '--layout', layout,
           '--kchunk', str(kc), '--shapes', json.dumps(shapes)]
    try:
        p = subprocess.run(cmd, capture_output=True, text=True, timeout=1800)
    except subprocess.TimeoutExpired:
        return None, 'the probe did not finish within 30 minutes'
    for line in p.stdout.splitlines():
        if line.startswith('PROBE_RESULT '):
            return json.loads(line[len('PROBE_RESULT '):]), None
    tail = [x for x in (p.stderr or p.stdout or '').strip().splitlines() if x.strip()][-2:]
    return None, 'the probe process ended with code %d: %s' % (p.returncode, ' | '.join(tail)[:400])


def probe_gemm(args, params):
    """Returns the first candidate configuration whose products are exact for every product that the
    experiments compute (each candidate is tried in its own process), or None. The outcome for every
    product is cached in gemm_probe_cache.json next to this file (--reprobe ignores the cache)."""
    base = '%s|torch %s|cuda %s' % (torch.cuda.get_device_name(DEV), torch.__version__, torch.version.cuda)
    path = os.path.join(HERE, 'gemm_probe_cache.json')
    cache = {}
    if os.path.exists(path) and not args.reprobe:
        try:
            with open(path) as f:
                cache = json.load(f)
        except (OSError, ValueError):
            cache = {}
    cands = CANDIDATES
    if args.gemm_config:
        lay, kc, bc, rc = args.gemm_config.split(':')
        cands = [(lay, int(kc), int(bc), int(rc))]
    found = None
    for layout, kc, bc, rc in cands:
        if args.block_cols:
            bc = args.block_cols
        shapes = probe_shapes(params, bc, rc)
        name = 'right factor %s, inner dimension %s, %d columns per block' % (
            'column-major' if layout == 'col' else 'row-major', 'in one piece' if not kc else 'in pieces of %d' % kc, bc)

        def key(s):
            return '%s|%s|%s|%dx%dx%d' % (base, layout, kc, s[0], s[1], s[2])

        attempt = 0
        while not any(cache.get(key(s), {}).get('ok') is False for s in shapes):
            todo = [list(s) for s in shapes if key(s) not in cache]
            if not todo:
                break
            res, err = _probe_child(args, layout, kc, todo)
            oom = 'out of memory' in (err or '').lower()
            if res is not None:
                for rec in res['shapes']:
                    if not rec['ok'] and 'out of memory' in rec.get('error', '').lower():
                        oom = True
                        break
                    cache[key(rec['shape'])] = rec
            if oom and attempt < OOM_RETRIES:
                attempt += 1
                print('  GPU out of memory while probing (other users?); waiting %d s, retry %d of %d' %
                      (OOM_WAIT, attempt, OOM_RETRIES), flush=True)
                time.sleep(OOM_WAIT)
                continue
            if res is None:
                cache[key(todo[0])] = {'shape': todo[0], 'ok': False, 'error': err}
            break
        bad = [cache[key(s)] for s in shapes if key(s) in cache and not cache[key(s)].get('ok')]
        if not bad and all(key(s) in cache for s in shapes):
            big = max(shapes, key=lambda s: s[0] * s[1] * s[2])
            tops = cache[key(big)].get('tops')
            print('  %s: exact for all %d products (largest %d x %d x %d: %.0f x 10^12 int8 operations/s)' %
                  (name, len(shapes), big[0], big[1], big[2], tops or 0), flush=True)
            found = (layout, kc, bc, rc, tops)
            break
        rec = bad[0] if bad else {'shape': shapes[0], 'error': 'not tested'}
        print('  %s: failed at %s (%s)' % (name, ' x '.join(str(x) for x in rec['shape']), rec.get('error', '?')),
              flush=True)
    try:
        write_json(path, cache)
    except OSError:
        pass
    return found


def sanity_check():
    """Small products in this process with the chosen configuration (they were probed already)."""
    a = torch.randint(-128, 128, (64, 4096), dtype=torch.int8, device=DEV)
    b = torch.randint(0, 2, (4096, 64), dtype=torch.int8, device=DEV)
    exp = a.cpu().numpy().astype(np.int64) @ b.cpu().numpy().astype(np.int64)
    got = int_mm(a, prep_b(b))
    K_ = 1 << 18
    a2 = torch.full((32, K_), -128, dtype=torch.int8, device=DEV)
    b2 = torch.ones((K_, 16), dtype=torch.int8, device=DEV)
    got2 = int_mm(a2, prep_b(b2))
    return (got.dtype == torch.int32 and np.array_equal(got.cpu().numpy().astype(np.int64), exp)
            and bool((got2.cpu().numpy().astype(np.int64) == -128 * K_).all()))


def choose_gemm(args, params):
    global GEMM, B_COLMAJOR, K_CHUNK, BLOCK_COLS, ROW_CHUNK, GEMM_DESC, GEMM_TOPS
    if args.gemm != 'fp32':
        print('choosing the configuration of the int8 products (every candidate runs in its own process):', flush=True)
        found = probe_gemm(args, params)
        if found is not None:
            layout, K_CHUNK, BLOCK_COLS, ROW_CHUNK, GEMM_TOPS = found
            GEMM, B_COLMAJOR = 'int8', layout == 'col'
            GEMM_DESC = ('int8 tensor cores (torch._int_mm), right factor %s, inner dimension %s, %d columns per block'
                         % ('column-major' if B_COLMAJOR else 'row-major',
                            'in one piece' if not K_CHUNK else 'in pieces of %d' % K_CHUNK, BLOCK_COLS))
            if sanity_check():
                return
            msg = 'the chosen int8 configuration failed the check in this process'
        else:
            msg = 'no configuration of torch._int_mm gave exact products'
        if args.gemm == 'int8':
            raise SystemExit(msg)
        print('warning: %s; using float32 products instead (about 8 times slower)' % msg, flush=True)
    GEMM, B_COLMAJOR, K_CHUNK, GEMM_TOPS = 'fp32', False, 0, None
    BLOCK_COLS = args.block_cols or 4096
    ROW_CHUNK = 1 << 20
    GEMM_DESC = 'float32 products (exact: chunks of 65,536 terms)'
    if not sanity_check():
        raise SystemExit('float32 products are not exact on this GPU')


def gemm_binary(D, rows, K_, fill, ncols, P):
    """X B modulo q (rows x ncols, int64) for D = digits(X) and a K_ x ncols 0/1 matrix B that is
    produced column block by column block: fill(view, c0, c1) writes columns c0..c1-1 into view."""
    nd, rp, kp = D.shape
    out = torch.empty((rows, ncols), dtype=torch.int64, device=DEV)
    for c0 in range(0, ncols, BLOCK_COLS):
        c1 = min(ncols, c0 + BLOCK_COLS)
        b = c1 - c0
        B = torch.zeros((kp, pad_up(b, 8, 16)), dtype=torch.int8, device=DEV)
        fill(B[:K_, :b], c0, c1)
        B = prep_b(B)
        for r0 in range(0, rp, ROW_CHUNK):             # every chunk has a multiple of 32 rows
            if r0 >= rows:
                break
            r1 = min(rp, r0 + ROW_CHUNK)
            acc = None
            for k in range(nd):
                t = int_mm(D[k, r0:r1], B)[:, :b].to(torch.int64)
                if k:
                    t = t << (8 * k)                  # wraps modulo 2^64
                acc = t if acc is None else acc + t
            rr = min(r1, rows) - r0
            out[r0:r0 + rr, c0:c1] = acc[:rr]
            del acc, t
        del B
    return red(out, P)


def fill_random(view, c0, c1):
    """Uniform bits: the columns of R in Enc."""
    view.random_(0, 2)


def fill_bits(c2, P):
    """Columns of G^{-1}(c2): row i L + j is bit j of row i of c2."""
    def fill(view, c0, c1):
        sub = c2[:, c0:c1]
        for j in range(P.L):
            view[j::P.L] = ((sub >> j) & 1).to(torch.int8)
    return fill


def fill_const(M):
    """Columns of a fixed 0/1 matrix M (int8 tensor)."""
    def fill(view, c0, c1):
        view.copy_(M[:, c0:c1])
    return fill


# ---------------------------------------------------------------------------------------------
# GSW part of FHECET (Section 4.4)
# ---------------------------------------------------------------------------------------------
class Keys:
    pass


def setup(P, rng):
    """Setup(1^lambda, ell) -> (pk, sk, {sk_j}). pk is kept as the digits of A, which Enc uses."""
    K = Keys()
    A = torch.empty((P.n1, P.m), dtype=torch.int64, device=DEV)
    uniform_fill_(A[:P.n], P)
    s1 = uniform_t((P.n,), P)
    e = ref.chi(rng, P.m, P)
    A[P.n] = red(vecmat_t(s1, A[:P.n], P) + torch.from_numpy(e).to(DEV), P)
    K.D = digits(A, P)
    K.A = A if A.numel() <= 1 << 22 else None         # kept only for the self-test
    del A
    K.sk = torch.cat([red(-s1, P), torch.ones(1, dtype=torch.int64, device=DEV)])   # (-s', 1)
    K.sk_np = u64(K.sk)
    K.e = e
    K.e_sum = int(e.sum())
    K.z = abs(K.e_sum) / (math.sqrt(P.m) * P.sigma)   # |sum e_i| relative to its typical size
    shares = [uniform_t((P.n1,), P) for _ in range(P.ell - 1)]
    last = K.sk.clone()
    for s in shares:
        last = red(last - s, P)
    K.shares = shares + [last]
    K.shares_np = [u64(s) for s in K.shares]
    return K


def enc(mu, K, P):
    """Enc_pk(mu) = A R + mu G with R uniform in {0,1}^{m x N}, produced block by block on the GPU."""
    C = gemm_binary(K.D, P.n1, P.m, fill_random, P.N, P)
    g = torch.from_numpy(ref.gadget_row(mu, P).view(np.int64).copy()).to(DEV)
    idx = torch.arange(P.n1, device=DEV)
    Cv = C.view(P.n1, P.n1, P.L)
    Cv[idx, idx] += g
    return red(C, P)


def dec(c, K, P):
    """Dec_sk(c): only the last L columns of sk^T c are needed (computed on the CPU)."""
    v = ref.vecmat_q(K.sk_np, u64(c[:, P.n * P.L:]), P)
    return ref.mpdec_last_block(v, P)


def add(c1, c2, P):
    return red(c1 + c2, P)


def mul(c1, c2, P):
    """Mul(c1, c2) = c1 G^{-1}(c2)."""
    D = digits(c1, P)
    out = gemm_binary(D, P.n1, P.N, fill_bits(c2, P), P.N, P)
    del D
    return out


def mul_const(c, alpha, P):
    """Mul(c, alpha G) = c G^{-1}(alpha G); G^{-1}(alpha G) is block diagonal with L x L blocks."""
    n1, L = P.n1, P.L
    g = [int(x) for x in ref.gadget_row(alpha, P)]
    M = torch.tensor([[(g[j] >> jp) & 1 for j in range(L)] for jp in range(L)], dtype=torch.int8, device=DEV)
    D = digits(c.view(n1 * n1, L), P)
    out = gemm_binary(D, n1 * n1, L, fill_const(M), L, P)
    del D
    return out.view(n1, P.N)


def noise_of(c, mu, K, P):
    """e_c of Definition 6: sk^T c - mu sk^T G, as centered integers (NumPy int64; analysis only)."""
    v = vecmat_t(K.sk, c, P)
    pw = torch.tensor([i64_scalar(1 << j) for j in range(P.L)], dtype=torch.int64, device=DEV)
    z = red((K.sk.view(-1, 1) * pw.view(1, -1)).reshape(-1), P)          # sk^T G
    e = red(v - i64_scalar(mu % P.q) * z, P)
    return ref.centered(e.cpu().numpy().view(U64), P)


def noise_stats(e):
    ef = e.astype(np.float64)
    return float(np.max(np.abs(ef))), float(np.sqrt(np.sum(ef * ef)))


# ---------------------------------------------------------------------------------------------
# Equality test (TestParmGen, TestTrapGen, Test)
# ---------------------------------------------------------------------------------------------
class ParamSet:
    pass


def sample_sigma(P):
    """Sigma uniform in {-1, 0, 1}^{N x kappa}, resampled until Sigma mod 2 has full column rank.
    The rank is first tested on the top rows only: if they have full column rank, so has Sigma;
    otherwise the whole matrix is tested. Hence the distribution is exactly that of TestParmGen."""
    resamples = 0
    top = min(P.N, max(4 * P.kappa, 1024))
    while True:
        S = torch.randint(-1, 2, (P.N, P.kappa), dtype=torch.int8, device=DEV)
        if ref.full_rank_mod2(S[:top].cpu().numpy()):
            return S, resamples
        if top < P.N and ref.full_rank_mod2(S.cpu().numpy()):
            return S, resamples
        resamples += 1


def common_hash(test_id, Sig_np, ct_np, P):
    """SHA-256(test_id || Sigma || c_t) exactly as in fhecet_bench.py, without concatenating copies."""
    h = hashlib.sha256()
    h.update(test_id)
    h.update(ref.pack_sigma(Sig_np))
    nbytes = (P.L + 7) // 8
    dt = {1: np.uint8, 2: np.uint16}.get(nbytes, np.uint32 if nbytes <= 4 else U64)
    h.update(np.ascontiguousarray(ct_np.astype(dt, copy=False)))
    return h.digest()


def make_param_set(K, P, rng, ct, ct_np, auth_keys):
    """Steps (1)-(3) and (5) of TestParmGen for an encrypted constant c_t that already exists
    (ct on the GPU, ct_np its serialization, needed only for the tags)."""
    sync()
    t0 = time.perf_counter()
    Ps = [uniform_t((P.N,), P) for _ in range(P.ell)]                       # step (1)
    Psum = Ps[0].clone()
    for x in Ps[1:]:
        Psum = red(Psum + x, P)
    Sig, resample = sample_sigma(P)                                         # step (2)
    sync()
    t1 = time.perf_counter()
    h = ref.H(ref.round_r(u64(vec_ternary(Psum, Sig, P)), P), P)           # step (3)
    sync()
    t2 = time.perf_counter()
    test_id = rng.bytes(16)
    tags = [None] * P.ell
    Sig_np, P_np = None, [None] * P.ell
    if auth_keys is not None:                                               # step (5)
        Sig_np = Sig.cpu().numpy()
        P_np = [u64(x) for x in Ps]
        common = common_hash(test_id, Sig_np, ct_np, P)
        tags = [hmac.new(auth_keys[j], common + ref.wire(P_np[j], P), hashlib.sha256).digest()
                for j in range(P.ell)]
    t3 = time.perf_counter()
    tm = {'masks_and_sigma': (t1 - t0) * 1e3, 'reference_hash': (t2 - t1) * 1e3, 'tags': (t3 - t2) * 1e3}
    D_helpers = []
    for j in range(P.ell):
        d = ParamSet()
        d.test_id, d.P, d.P_np, d.Sig, d.Sig_np, d.ct, d.ct_np, d.tag = \
            test_id, Ps[j], P_np[j], Sig, Sig_np, ct, ct_np, tags[j]
        D_helpers.append(d)
    return (test_id, h), D_helpers, tm, resample


def test_parm_gen(t, K, P, rng, auth_keys=None):
    """TestParmGen_pk(t), steps (1)-(5). Returns (Delta_CSP, [Delta_helper_j], component times in ms)."""
    sync()
    t0 = time.perf_counter()
    ct = enc(t, K, P)                                                       # step (4)
    sync()
    t1 = time.perf_counter()
    ct_np = u64(ct) if auth_keys is not None else None   # c_t is serialized for the helpers
    t2 = time.perf_counter()
    Dc, Dh, tm, resample = make_param_set(K, P, rng, ct, ct_np, auth_keys)
    out = {'masks_and_sigma': tm['masks_and_sigma'], 'reference_hash': tm['reference_hash'],
           'enc_t': (t1 - t0) * 1e3, 'auth': (t2 - t1) * 1e3 + tm['tags']}
    out['offline_steps_1_3'] = out['masks_and_sigma'] + out['reference_hash']
    out['total'] = out['offline_steps_1_3'] + out['enc_t'] + out['auth']
    return Dc, Dh, out, resample


class Helper:
    def __init__(self, j, share, auth_key):
        self.j, self.share, self.auth_key, self.used = j, share, auth_key, set()

    def verify(self, d, P):
        """Checks the tag of a parameter set (CPU). Returns (authentic, time in ms)."""
        t0 = time.perf_counter()
        ok = True
        if self.auth_key is not None:
            common = common_hash(d.test_id, d.Sig_np, d.ct_np, P)
            tag = hmac.new(self.auth_key, common + ref.wire(d.P_np, P), hashlib.sha256).digest()
            ok = hmac.compare_digest(tag, d.tag)
        return ok, (time.perf_counter() - t0) * 1e3

    def compute(self, d, c, P, cD=None):
        """w_j = (P_j + sk_j^T (c - c_t)) Sigma (GPU); cD = c - c_t may be shared by the helpers."""
        if d.test_id in self.used:
            raise ValueError('parameter set already used')
        self.used.add(d.test_id)
        sync()
        t0 = time.perf_counter()
        if cD is None:
            cD = red(c - d.ct, P)
        x = red(d.P + vecmat_t(self.share, cD, P), P)
        w = u64(vec_ternary(x, d.Sig, P))
        sync()
        return w, (time.perf_counter() - t0) * 1e3


def run_test(c, Dc, Dh, helpers, P, cD=None):
    """TestTrapGen of all helpers and Test. The tags are checked on the CPU in parallel threads while
    the GPU computes the trapdoors. Returns (outcome, verify ms per helper, compute ms per helper,
    Test ms)."""
    futs = None
    if any(h.auth_key is not None for h in helpers):
        futs = [POOL.submit(helpers[j].verify, Dh[j], P) for j in range(P.ell)]
    ws, comp = [], []
    for j in range(P.ell):
        w, ms = helpers[j].compute(Dh[j], c, P, cD)
        ws.append(w)
        comp.append(ms)
    ver = [0.0] * P.ell
    if futs is not None:
        res = [f.result() for f in futs]
        if not all(ok for ok, _ in res):
            raise ValueError('parameter set not authenticated')
        ver = [ms for _, ms in res]
    t0 = time.perf_counter()
    out = ref.test(ws, Dc, P)
    return out, ver, comp, (time.perf_counter() - t0) * 1e3


def baseline_user_decrypt(c, t, K, P):
    """The CSP sends the last L columns of c to the user, who decrypts and compares (user online)."""
    return dec(c, K, P) == t % P.q


def baseline_threshold_decrypt(c, t, K, P):
    """Threshold decryption without smudging noise: the combiner learns mu itself."""
    last = u64(c[:, P.n * P.L:])
    parts = [ref.vecmat_q(s, last, P) for s in K.shares_np]
    v = parts[0]
    for x in parts[1:]:
        v = (v + x) & P.mask
    return ref.mpdec_last_block(v, P) == t % P.q


def rand_q(rng, P):
    return int(ref.uniform(rng, (), P))


def choose_t(mu, dmode, P, rng):
    """The constant of a test: t = mu, or t != mu with the difference given by dmode."""
    if dmode is None:
        return mu
    if dmode == 'half':
        return (mu + P.q // 2) % P.q
    if dmode == 'one':
        return (mu + 1) % P.q
    return (mu + int(rng.integers(1, P.q - 1, endpoint=True, dtype=U64))) % P.q


def make_ciphertext(kind, K, P, rng):
    """Ciphertext of a known message for the circuits fresh, add, mulconst and mul."""
    if kind == 'fresh':
        mu = rand_q(rng, P)
        return enc(mu, K, P), mu
    if kind == 'add':
        a, b = rand_q(rng, P), rand_q(rng, P)
        return add(enc(a, K, P), enc(b, K, P), P), (a + b) % P.q
    if kind == 'mulconst':
        a, alpha = rand_q(rng, P), rand_q(rng, P)
        return mul_const(enc(a, K, P), alpha, P), (a * alpha) % P.q
    if kind == 'mul':
        bit, b = int(rng.integers(0, 2)), rand_q(rng, P)
        return mul(enc(bit, K, P), enc(b, K, P), P), (bit * b) % P.q
    raise ValueError(kind)


# ---------------------------------------------------------------------------------------------
# Bounds
# ---------------------------------------------------------------------------------------------
def corr_factor(P):
    if P.kappa >= 0.848 * P.N:
        return float('nan')
    return 1.0 - 2.0 ** P.kappa * (5.0 / 9.0) ** P.N


def bound_fn_l2(l2, P):
    """Theorem 2 for a noise vector of l2-norm l2."""
    return min(1.0, P.kappa * 2 ** P.r * math.sqrt(2.0 / 3.0) * l2 / (P.q * corr_factor(P)))


def log2_guess(binf, P):
    """log2 of epsilon_guess of Lemma 9 for noise entries of magnitude at most binf."""
    base = min(1.0, 2.0 / 3.0 + 2 ** P.r * binf / P.q)
    return P.kappa * math.log2(base) - math.log2(corr_factor(P))


def log2_bound_fp_inf(binf, P):
    """Theorem 3: epsilon_FP = epsilon_guess + 2^-lambda."""
    g = log2_guess(binf, P)
    return math.log2(2.0 ** g + 2.0 ** (-P.lam))


def worst_case_noise(P, depth, leaf_max=1):
    """Remark 2 for a balanced product tree: B_0 = m B and B_h = N B_{h-1} + T_{h-1} B_{h-1}, where
    T_{h-1} = leaf_max^(2^(h-1)) bounds the message of the left factor. Exact Python integer."""
    B = P.m * P.B
    T = leaf_max
    for _ in range(depth):
        B = P.N * B + T * B
        T = T * T
    return B


def lg(x):
    return math.log2(x) if x > 0 else float('-inf')


# ---------------------------------------------------------------------------------------------
# Environment, memory, files and retries
# ---------------------------------------------------------------------------------------------
def nvidia_smi():
    out = {}
    try:
        out['gpu'] = subprocess.run(['nvidia-smi', '--query-gpu=name,driver_version,memory.used,memory.total,'
                                     'utilization.gpu', '--format=csv,noheader'],
                                    capture_output=True, text=True, timeout=10).stdout.strip()
        out['processes'] = subprocess.run(['nvidia-smi', '--query-compute-apps=pid,process_name,used_memory',
                                           '--format=csv,noheader'],
                                          capture_output=True, text=True, timeout=10).stdout.strip()
    except Exception as exc:  # noqa: BLE001
        out['error'] = repr(exc)
    return out


def environment():
    info = ref.environment()
    info['torch'] = torch.__version__
    info['torch_cuda'] = getattr(torch.version, 'cuda', None)
    info['gpu'] = torch.cuda.get_device_name(DEV)
    info['gpu_capability'] = '%d.%d' % tuple(torch.cuda.get_device_capability(DEV))
    free_b, total_b = torch.cuda.mem_get_info(DEV)
    info['gpu_memory_total_GB'] = round(total_b / 1e9, 2)
    info['gpu_memory_free_GB'] = round(free_b / 1e9, 2)
    info['gemm'] = GEMM_DESC
    info['gemm_probe_tops'] = GEMM_TOPS
    info['block_cols'] = BLOCK_COLS
    info['cpu_threads_for_hashing'] = POOL._max_workers if POOL is not None else None
    try:
        info['loadavg'] = os.getloadavg()
    except (AttributeError, OSError):
        pass
    info['nvidia_smi'] = nvidia_smi()
    return info


def peak_estimate_GB(P):
    """Rough peak of GPU memory (during Mul): digits of A, three ciphertexts, the digits of the left
    factor, the product and one block of the 0/1 factor."""
    ct = P.n1 * P.N * 8
    nd = (P.L + 7) // 8
    dig_A = nd * pad_up(P.n1, 32, 32) * pad_up(P.m, 8, 16)
    dig_c = nd * pad_up(P.n1, 32, 32) * pad_up(P.N, 8, 16)
    block = pad_up(max(P.N, P.m), 8, 16) * BLOCK_COLS
    return (dig_A + 3 * ct + dig_c + block) / 1e9 + 1.0


def warn_memory(P):
    need = peak_estimate_GB(P)
    free_b, total_b = torch.cuda.mem_get_info(DEV)
    print('  GPU memory: about %.1f GB needed at the peak, %.1f GB free of %.1f GB' %
          (need, free_b / 1e9, total_b / 1e9), flush=True)
    if need > free_b / 1e9:
        print('  warning: not enough free GPU memory now (other users?); the program waits and retries '
              'when the GPU runs out of memory (--oom-wait, --oom-retries)', flush=True)


def is_oom(exc):
    oom_cls = getattr(getattr(torch, 'cuda', None), 'OutOfMemoryError', None)
    if oom_cls is not None and isinstance(exc, oom_cls):
        return True
    return isinstance(exc, RuntimeError) and 'out of memory' in str(exc).lower()


def retry_oom(label, fn, *a, **k):
    """Runs fn; if the GPU runs out of memory (another user of a shared GPU), frees the cache,
    waits --oom-wait seconds and runs fn again, at most --oom-retries times."""
    attempt = 0
    while True:
        try:
            return fn(*a, **k)
        except Exception as exc:  # noqa: BLE001
            if not is_oom(exc) or attempt >= OOM_RETRIES:
                raise
            msg = str(exc).splitlines()[0][:160] if str(exc) else repr(exc)
        attempt += 1
        free()
        print('  GPU out of memory during %s (%s); waiting %d s, retry %d of %d' %
              (label, msg, OOM_WAIT, attempt, OOM_RETRIES), flush=True)
        time.sleep(OOM_WAIT)
        free()


def write_json(path, obj):
    tmp = path + '.tmp'
    with open(tmp, 'w') as f:
        json.dump(obj, f, indent=1, default=str)
    os.replace(tmp, path)


def write_csv(path, rows):
    if not rows:
        return
    fields = []
    for r in rows:
        for k in r:
            if k not in fields:
                fields.append(k)
    tmp = path + '.tmp'
    with open(tmp, 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)
    os.replace(tmp, path)


def now_tag():
    return datetime.datetime.now().strftime('%Y%m%d_%H%M%S')


def make_params(n, L, kappa, args):
    return ref.Params(n=n, L=L, ell=args.helpers, kappa=kappa, r=args.r, lam=args.lam,
                      m=args.m, sigma=args.sigma, bound=args.bound)


def timed(fn, *a, **k):
    sync()
    t0 = time.perf_counter()
    out = fn(*a, **k)
    sync()
    return out, (time.perf_counter() - t0) * 1e3


def fmt_s(sec):
    if sec < 120:
        return '%.0f s' % sec
    if sec < 7200:
        return '%.1f min' % (sec / 60)
    return '%.1f h' % (sec / 3600)


# ---------------------------------------------------------------------------------------------
# Timing
# ---------------------------------------------------------------------------------------------
def timing_rep(P, args, rng, keys, rep):
    """One repetition: every algorithm once (twice for the tests). Returns (times, checks, resamples)."""
    R, F = {}, {}

    def rec(name, ms):
        R.setdefault(name, []).append(ms)

    def flag(name, good):
        F.setdefault(name, []).append(bool(good))

    resamples = 0
    K, ms = timed(setup, P, rng)
    rec('Setup', ms)
    helpers = [Helper(j, K.shares[j], keys[j] if keys else None) for j in range(P.ell)]
    mu1, mu2 = rand_q(rng, P), rand_q(rng, P)
    c1, ms = timed(enc, mu1, K, P)
    rec('Enc', ms)
    c2 = enc(mu2, K, P)
    out, ms = timed(dec, c1, K, P)
    rec('Dec', ms)
    flag('Dec correct (fresh)', out == mu1)
    s, ms = timed(add, c1, c2, P)
    rec('Add', ms)
    flag('Dec correct (Add)', dec(s, K, P) == (mu1 + mu2) % P.q)
    del s
    if 'mul' in args.ops:
        bit = rep % 2
        cb = enc(bit, K, P)
        c1_host = None
        if args.offload:                     # c1 waits in host memory while Mul runs
            c1_host = c1.cpu()
            del c1
            free()
        pr, ms = timed(mul, cb, c2, P)
        rec('Mul', ms)
        flag('Dec correct (Mul, mu_1 in {0,1})', dec(pr, K, P) == (bit * mu2) % P.q)
        del pr, cb
        if c1_host is not None:
            c1 = c1_host.to(DEV)
            del c1_host
    del c2
    free()
    alpha = rand_q(rng, P)
    cm, ms = timed(mul_const, c1, alpha, P)
    rec('MulConst', ms)
    flag('Dec correct (MulConst)', dec(cm, K, P) == (alpha * mu1) % P.q)
    del cm
    free()
    # equality test against t = mu1 (expected True) and t = mu1 + 1 (expected False)
    for t, expect in ((mu1, True), ((mu1 + 1) % P.q, False)):
        Dc, Dh, tm, rs = test_parm_gen(t, K, P, rng, keys)
        resamples += rs
        out, ver, comp, test_ms = run_test(c1, Dc, Dh, helpers, P)
        for k_, v in tm.items():
            rec('TestParmGen.' + k_, v)
        tot = [a + b for a, b in zip(ver, comp)]
        rec('TestTrapGen.verify (one helper)', statistics.fmean(ver))
        rec('TestTrapGen.compute (one helper)', statistics.fmean(comp))
        rec('TestTrapGen (one helper)', statistics.fmean(tot))
        rec('TestTrapGen (all helpers, sequential)', sum(tot))
        rec('Test', test_ms)
        flag('Test outcome for t = mu' if expect else 'Test outcome for t = mu + 1', out == expect)
        del Dh
        free()
    out, ms = timed(baseline_user_decrypt, c1, mu1, K, P)
    rec('Baseline: user decrypts (Dec + compare)', ms)
    out, ms = timed(baseline_threshold_decrypt, c1, mu1, K, P)
    rec('Baseline: threshold decryption without smudging', ms)
    del c1, K, helpers
    free()
    return R, F, resamples


def run_timing(args):
    init_gpu(args, [make_params(n, L, args.kappa, args) for n in args.n for L in args.logq])
    rng = np.random.default_rng(args.seed)
    os.makedirs(args.out, exist_ok=True)
    tag = args.tag or 'gpu_' + now_tag()
    env = environment()
    json_path = os.path.join(args.out, 'timing_%s.json' % tag)
    report = {'environment': env, 'args': vars(args), 'results': []}
    print('environment:', json.dumps(env, ensure_ascii=False), flush=True)
    all_rows, comm_rows = [], []
    for n in args.n:
        for L in args.logq:
            P = make_params(n, L, args.kappa, args)
            print('\n=== timing: n = %d, q = 2^%d, N = %d, m = %d, ell = %d, kappa = %d, r = %d ===' %
                  (n, L, P.N, P.m, P.ell, P.kappa, P.r), flush=True)
            warn_memory(P)
            keys = [secrets.token_bytes(32) for _ in range(P.ell)] if args.auth == 'hmac' else None
            R, flags, resamples = {}, {}, 0
            entry = dict(params=P.as_dict(), raw_ms=R, checks=flags, comm_bytes=ref.comm_bytes(P),
                         completed_reps=0, warmup=args.warmup)
            report['results'].append(entry)
            torch.cuda.reset_peak_memory_stats(DEV)
            t_start = time.perf_counter()
            for rep in range(args.warmup + args.repeat):
                t_rep = time.perf_counter()
                Rr, Fr, rs = retry_oom('timing repetition %d' % (rep + 1), timing_rep, P, args, rng, keys, rep)
                keep = rep >= args.warmup
                if keep:
                    for k_, v in Rr.items():
                        R.setdefault(k_, []).extend(v)
                    for k_, v in Fr.items():
                        f = flags.setdefault(k_, [0, 0])
                        f[0] += sum(v)
                        f[1] += len(v)
                    resamples += rs
                    entry['completed_reps'] += 1
                entry['sigma_resamples'] = resamples
                entry['gpu_peak_allocated_GB'] = round(torch.cuda.max_memory_allocated(DEV) / 1e9, 2)
                entry['wall_s'] = time.perf_counter() - t_start
                write_json(json_path, report)        # after every repetition: nothing is lost
                print('  repetition %d of %d%s done in %s (Enc %.1f s, Mul %s)' %
                      (rep + 1, args.warmup + args.repeat, '' if keep else ' (warm-up)',
                       fmt_s(time.perf_counter() - t_rep), Rr['Enc'][0] / 1e3,
                       ('%.1f s' % (Rr['Mul'][0] / 1e3)) if 'Mul' in Rr else '-'), flush=True)
            rows = []
            for op, xs in R.items():
                st = ref.stats(xs)
                rows.append(dict(n=n, L=L, kappa=P.kappa, r=P.r, ell=P.ell, m=P.m, op=op, **st))
                print('  %-52s median %12.3f ms  mean %12.3f  std %10.3f  (reps %d)' %
                      (op, st['median'], st['mean'], st['std'], st['reps']))
            for k_, (good, tot) in flags.items():
                print('  check: %-45s %d / %d' % (k_, good, tot))
            print('  GPU memory peak (allocated): %.2f GB' % entry['gpu_peak_allocated_GB'])
            cb = entry['comm_bytes']
            online_bytes = cb['online CSP->helpers (all ell)'] + cb['online helpers->CSP (all ell)']
            net_ms = online_bytes * 8 / (args.bandwidth_mbps * 1e6) * 1e3
            byop = {r['op']: r for r in rows}
            if 'TestTrapGen (one helper)' in byop and 'Test' in byop:
                entry['est_online_latency_ms'] = byop['TestTrapGen (one helper)']['mean'] + byop['Test']['mean'] + net_ms
                entry['est_online_latency_ms_median'] = (byop['TestTrapGen (one helper)']['median'] +
                                                         byop['Test']['median'] + net_ms)
                entry['bandwidth_mbps'] = args.bandwidth_mbps
            print('  communication (bytes):')
            for k_, v in cb.items():
                print('    %-52s %16d  (%.3f MB)' % (k_, v, v / 1e6))
                comm_rows.append(dict(n=n, L=L, kappa=P.kappa, ell=P.ell, m=P.m, item=k_, bytes=v))
            if 'est_online_latency_ms' in entry:
                print('  estimated online latency of one test at %g Mbit/s: %.2f s (helpers in parallel)' %
                      (args.bandwidth_mbps, entry['est_online_latency_ms_median'] / 1e3))
            entry['nvidia_smi_after'] = nvidia_smi()
            all_rows.extend(rows)
            write_json(json_path, report)
            write_csv(os.path.join(args.out, 'timing_%s.csv' % tag), all_rows)
            write_csv(os.path.join(args.out, 'comm_%s.csv' % tag), comm_rows)
            free()
    print('\nwritten: %s/timing_%s.{csv,json}, comm_%s.csv' % (args.out, tag, tag), flush=True)
    return 0


# ---------------------------------------------------------------------------------------------
# Error rates over keys, constants and circuits
# ---------------------------------------------------------------------------------------------
def error_block(kind, dmode, ntests, K, P, rng, auth_keys, helpers):
    """One tested ciphertext c, one encrypted constant c_t and ntests tests with fresh parameter sets."""
    c, mu = make_ciphertext(kind, K, P, rng)
    dec_ok = dec(c, K, P) == mu
    t = choose_t(mu, dmode, P, rng)
    free()
    ct = enc(t, K, P)
    ct_np = u64(ct) if auth_keys is not None else None
    cD = red(c - ct, P)
    del c, ct
    e = noise_of(cD, (mu - t) % P.q, K, P)
    binf, l2 = noise_stats(e)
    del e
    fails = 0
    for _ in range(ntests):
        Dc, Dh, _, _ = make_param_set(K, P, rng, None, ct_np, auth_keys)
        out, _, _, _ = run_test(None, Dc, Dh, helpers, P, cD=cD)
        fails += int(out != (dmode is None))
    del cD
    free()
    return dict(fails=fails, tests=ntests, dec_ok=bool(dec_ok), binf=binf, l2=l2,
                bound_fn=bound_fn_l2(l2, P), log2_fp=log2_bound_fp_inf(binf, P))


def run_errors(args):
    init_gpu(args, [make_params(n, L, args.kappa[0], args) for n in args.n for L in args.logq])
    rng = np.random.default_rng(args.seed)
    os.makedirs(args.out, exist_ok=True)
    tag = args.tag or 'gpu_' + now_tag()
    csv_path = os.path.join(args.out, 'errors_%s.csv' % tag)
    env = environment()
    print('environment:', json.dumps(env, ensure_ascii=False), flush=True)
    write_json(os.path.join(args.out, 'errors_%s_env.json' % tag), {'environment': env, 'args': vars(args)})
    rows = []
    cases = [('FN (t = mu)', None)] + [('FP (delta = %s)' % d, d) for d in args.delta]
    for n in args.n:
        for L in args.logq:
            for kappa in args.kappa:
                P = make_params(n, L, kappa, args)
                print('\n=== errors: n = %d, q = 2^%d, N = %d, m = %d, kappa = %d, %d keys ===' %
                      (n, L, P.N, P.m, kappa, args.keys), flush=True)
                warn_memory(P)
                t_set = time.perf_counter()
                for key_i in range(args.keys):
                    K = retry_oom('Setup', setup, P, rng)
                    auth_keys = [secrets.token_bytes(32) for _ in range(P.ell)] if args.auth == 'hmac' else None
                    helpers = [Helper(j, K.shares[j], auth_keys[j] if auth_keys else None) for j in range(P.ell)]
                    print('  key %d of %d: |sum e_i| = %.2f sqrt(m) sigma' % (key_i + 1, args.keys, K.z), flush=True)
                    for kind in args.scenarios:
                        for label, dmode in cases:
                            trials = args.trials_eq if dmode is None else args.trials_neq
                            if trials <= 0:
                                continue
                            t0 = time.perf_counter()
                            blocks = []
                            done = 0
                            while done < trials:
                                nb = min(args.ct_reuse, trials - done)
                                blocks.append(retry_oom('%s %s' % (kind, label), error_block, kind, dmode, nb,
                                                        K, P, rng, auth_keys, helpers))
                                done += nb
                                if args.progress:
                                    print('    %s %s: %d / %d tests, %d failures, %s' %
                                          (kind, label, done, trials, sum(b['fails'] for b in blocks),
                                           fmt_s(time.perf_counter() - t0)), flush=True)
                            fails = sum(b['fails'] for b in blocks)
                            lo, hi = ref.wilson(fails, trials)
                            bfn = [b['bound_fn'] for b in blocks]
                            lfp = [b['log2_fp'] for b in blocks]
                            row = dict(n=n, L=L, kappa=kappa, r=P.r, m=P.m, ell=P.ell, lam=P.lam, sigma=P.sigma, B=P.B,
                                       key=key_i + 1, key_z=round(K.z, 3),
                                       scenario=kind, case=label, trials=trials, failures=fails,
                                       rate=fails / trials, wilson95_low=lo, wilson95_high=hi,
                                       bound=('%.3e' % statistics.fmean(bfn)) if dmode is None else ('2^%.1f' % max(lfp)),
                                       bound_fn_mean=statistics.fmean(bfn), bound_fn_max=max(bfn),
                                       log2_bound_fp_max=max(lfp),
                                       max_noise_inf=max(b['binf'] for b in blocks),
                                       mean_noise_l2=statistics.fmean(b['l2'] for b in blocks),
                                       dec_correct='%d/%d' % (sum(b['dec_ok'] for b in blocks), len(blocks)),
                                       pairs=len(blocks), seconds=round(time.perf_counter() - t0, 1))
                            rows.append(row)
                            print('  n=%d q=2^%d kappa=%d key %d %-8s %-16s failures %d/%d (rate %.4g, 95%% CI '
                                  '[%.3g, %.3g])  bound %s  max|e_Delta| 2^%.1f  Dec %s  (%s)' %
                                  (n, L, kappa, key_i + 1, kind, label, fails, trials, row['rate'], lo, hi,
                                   row['bound'], lg(row['max_noise_inf']), row['dec_correct'],
                                   fmt_s(row['seconds'])), flush=True)
                            write_csv(csv_path, rows)
                    del K, helpers
                    free()
                print('  pooled over %d keys (n = %d, q = 2^%d, kappa = %d), %s:' %
                      (args.keys, n, L, kappa, fmt_s(time.perf_counter() - t_set)))
                for kind in args.scenarios:
                    for label, dmode in cases:
                        sel = [r for r in rows if (r['n'], r['L'], r['kappa'], r['scenario'], r['case']) ==
                               (n, L, kappa, kind, label)]
                        if not sel:
                            continue
                        f_, t_ = sum(r['failures'] for r in sel), sum(r['trials'] for r in sel)
                        lo, hi = ref.wilson(f_, t_)
                        print('    %-8s %-16s %d/%d (95%% CI [%.3g, %.3g])' % (kind, label, f_, t_, lo, hi), flush=True)
    print('\nwritten: %s' % csv_path, flush=True)
    return 0


# ---------------------------------------------------------------------------------------------
# Supported multiplicative depth
# ---------------------------------------------------------------------------------------------
def leaf_message(args, rng):
    if args.leaf == 'one':
        return 1
    if args.leaf == 'bit':
        return int(rng.integers(0, 2))
    return int(rng.integers(0, args.small_max + 1))


def depth_tests(c, mu, K, P, rng, args, helpers, auth_keys):
    """Equality tests of c (a product of known message mu) against t = mu and t != mu."""
    res = {}
    dec_ok = dec(c, K, P) == mu
    for label, dmode in [('eq', None)] + [(d, d) for d in args.delta]:
        trials = args.trials_eq if dmode is None else args.trials_neq
        t = choose_t(mu, dmode, P, rng)
        ct = enc(t, K, P)
        ct_np = u64(ct) if auth_keys is not None else None
        cD = red(c - ct, P)
        del ct
        e = noise_of(cD, (mu - t) % P.q, K, P)
        binf, l2 = noise_stats(e)
        del e
        fails = 0
        for _ in range(trials):
            Dc, Dh, _, _ = make_param_set(K, P, rng, None, ct_np, auth_keys)
            out, _, _, _ = run_test(None, Dc, Dh, helpers, P, cD=cD)
            fails += int(out != (dmode is None))
        del cD
        free()
        res[label] = dict(trials=trials, fails=fails, binf=binf, l2=l2)
    return dec_ok, res


def depth_one_key(P, args, rng, key_i, emit):
    K = setup(P, rng)
    auth_keys = [secrets.token_bytes(32) for _ in range(P.ell)] if args.auth == 'hmac' else None
    helpers = [Helper(j, K.shares[j], auth_keys[j] if auth_keys else None) for j in range(P.ell)]
    leaf_max = 1 if args.leaf in ('one', 'bit') else args.small_max
    print('  key %d of %d: |sum e_i| = %.2f sqrt(m) sigma' % (key_i + 1, args.keys, K.z), flush=True)
    counts = {'enc': 0, 'mul': 0}

    def tree(h):
        """Balanced product of 2^h fresh ciphertexts (built depth first; waiting factors in host memory)."""
        if h == 0:
            m_ = leaf_message(args, rng)
            counts['enc'] += 1
            return enc(m_, K, P), m_
        a, ma = tree(h - 1)
        a_host = a.cpu()
        del a
        free()
        b, mb = tree(h - 1)
        a = a_host.to(DEV)
        del a_host
        c = mul(a, b, P)
        counts['mul'] += 1
        del a, b
        free()
        return c, (ma * mb) % P.q

    t0 = time.perf_counter()
    path, pmu = tree(0)
    for h in range(args.max_depth + 1):
        if h > 0:
            path_host = path.cpu()
            del path
            free()
            right, rmu = tree(h - 1)
            path = path_host.to(DEV)
            del path_host
            path = mul(path, right, P)
            counts['mul'] += 1
            del right
            free()
            pmu = (pmu * rmu) % P.q
        t_lvl = time.perf_counter()
        dec_ok, res = depth_tests(path, pmu, K, P, rng, args, helpers, auth_keys)
        eq = res['eq']
        Bh = worst_case_noise(P, h, leaf_max)
        BD = Bh + P.m * P.B
        neq = [res[d] for d in args.delta]
        fp_f, fp_t = sum(x['fails'] for x in neq), sum(x['trials'] for x in neq)
        lo, hi = ref.wilson(eq['fails'], eq['trials']) if eq['trials'] else (float('nan'), float('nan'))
        row = dict(n=P.n, L=P.L, kappa=P.kappa, r=P.r, m=P.m, ell=P.ell, lam=P.lam, sigma=P.sigma, B=P.B,
                   key=key_i + 1, key_z=round(K.z, 3), depth=h,
                   leaves=2 ** h, leaf=args.leaf, message=pmu, dec_correct=int(bool(dec_ok)),
                   noise_inf=eq['binf'], log2_noise_inf=round(lg(eq['binf']), 2), noise_l2=eq['l2'],
                   bound_fn=bound_fn_l2(eq['l2'], P), log2_bound_fp=round(log2_bound_fp_inf(eq['binf'], P), 2),
                   worst_log2_B=round(math.log2(Bh), 2), worst_dec_guaranteed=int(4 * Bh < P.q),
                   worst_bound_fn=bound_fn_l2(math.sqrt(P.N) * BD, P),
                   fn_trials=eq['trials'], fn_failures=eq['fails'], fn_wilson95_low=lo, fn_wilson95_high=hi,
                   fp_trials=fp_t, fp_failures=fp_f,
                   fp_detail=' '.join('%s:%d/%d' % (d, res[d]['fails'], res[d]['trials']) for d in args.delta),
                   enc_so_far=counts['enc'], mul_so_far=counts['mul'],
                   seconds_tests=round(time.perf_counter() - t_lvl, 1),
                   seconds_total=round(time.perf_counter() - t0, 1))
        emit(row)
        print('  key %d depth %d (%d factors): Dec %s, max|e_Delta| 2^%.1f, Theorem 2 bound %.3g '
              '(a priori %.3g), FN %d/%d, FP %d/%d  (%s)' %
              (key_i + 1, h, 2 ** h, 'ok' if dec_ok else 'WRONG', lg(eq['binf']), row['bound_fn'],
               row['worst_bound_fn'], eq['fails'], eq['trials'], fp_f, fp_t, fmt_s(row['seconds_total'])), flush=True)
    del path, K, helpers
    free()


def run_depth(args):
    init_gpu(args, [make_params(n, L, args.kappa[0], args) for n in args.n for L in args.logq])
    rng = np.random.default_rng(args.seed)
    os.makedirs(args.out, exist_ok=True)
    tag = args.tag or 'gpu_' + now_tag()
    csv_path = os.path.join(args.out, 'depth_%s.csv' % tag)
    env = environment()
    print('environment:', json.dumps(env, ensure_ascii=False), flush=True)
    write_json(os.path.join(args.out, 'depth_%s_env.json' % tag), {'environment': env, 'args': vars(args)})
    rows = []
    for n in args.n:
        for L in args.logq:
            for kappa in args.kappa:
                P = make_params(n, L, kappa, args)
                print('\n=== depth: n = %d, q = 2^%d, N = %d, m = %d, kappa = %d, depth 0..%d, %d keys ===' %
                      (n, L, P.N, P.m, kappa, args.max_depth, args.keys), flush=True)
                warn_memory(P)
                for key_i in range(args.keys):
                    key_rows = []

                    def emit(row):
                        key_rows.append(row)
                        write_csv(csv_path, rows + key_rows)

                    def attempt():
                        del key_rows[:]
                        depth_one_key(P, args, rng, key_i, emit)

                    retry_oom('depth experiment, key %d' % (key_i + 1), attempt)
                    rows.extend(key_rows)
                    write_csv(csv_path, rows)
    print('\nwritten: %s' % csv_path, flush=True)
    return 0


# ---------------------------------------------------------------------------------------------
# Summary of the result files
# ---------------------------------------------------------------------------------------------
def _num(x, default=float('nan')):
    try:
        return float(x)
    except (TypeError, ValueError):
        return default


def _ratio(s):
    a, b = str(s).split('/')
    return int(a), int(b)


def fmt_e(x):
    if x != x:
        return '-'
    if x == 0:
        return '0'
    return '%.2e' % x


def run_summary(args):
    d = args.dir
    groups = {}

    def grp(n, L, k):
        return groups.setdefault((int(n), int(L), int(k)), {'timing': None, 'errors': [], 'depth': []})

    for path in sorted(glob.glob(os.path.join(d, 'timing_*.json')), key=os.path.getmtime):
        with open(path) as f:
            rep = json.load(f)
        for r in rep.get('results', []):
            if r.get('completed_reps', len(next(iter(r['raw_ms'].values()), []))) == 0:
                continue
            p = r['params']
            grp(p['n'], p['L'], p['kappa'])['timing'] = (path, rep.get('environment', {}), r)
    for kind in ('errors', 'depth'):
        for path in sorted(glob.glob(os.path.join(d, '%s_*.csv' % kind))):
            with open(path, newline='') as f:
                for row in csv.DictReader(f):
                    grp(row['n'], row['L'], row['kappa'])[kind].append(row)
    if not groups:
        print('no result files in %s' % d)
        return 1
    try:
        import lwe_coresvp_estimate as lwe
    except ImportError:
        lwe = None
    md = ['# FHECET results summary', '',
          'Generated %s from the files in `%s`. A circuit or depth counts as supported if every decryption '
          'was correct and the bound of Theorem 2, evaluated with the actual noise, is at most %g.' %
          (datetime.datetime.now().isoformat(timespec='seconds'), os.path.abspath(d), args.fn_threshold), '']
    out = {}
    for (n, L, kappa) in sorted(groups):
        g = groups[(n, L, kappa)]
        srcrow = (g['errors'] or g['depth'] or [None])[0]
        if srcrow is not None and 'ell' in srcrow:
            P = ref.Params(n=n, L=L, ell=int(srcrow['ell']), kappa=kappa, r=int(srcrow['r']), lam=int(srcrow['lam']),
                           m=int(srcrow['m']), sigma=float(srcrow['sigma']), bound=int(srcrow['B']))
        else:
            P = ref.Params(n=n, L=L, kappa=kappa)
        if g['timing']:
            tp = g['timing'][2]['params']
            P = ref.Params(n=n, L=L, ell=tp['ell'], kappa=kappa, r=tp['r'], lam=tp['lam'], m=tp['m'],
                           sigma=tp['sigma'], bound=tp['B'])
        res = {'params': P.as_dict()}
        md += ['## n = %d, q = 2^%d, kappa = %d' % (n, L, kappa), '',
               'N = %d, m = %d, ell = %d, r = %d, lambda = %d, sigma = %g, B = %d.' %
               (P.N, P.m, P.ell, P.r, P.lam, P.sigma, P.B), '']
        # --- LWE estimate
        lwe_bits = None
        if lwe is not None and not args.no_lwe:
            beta, lwe_bits = lwe.bits(n, L, P.sigma, m_max=P.m - n, exact=True)
            res['lwe'] = {'beta': beta, 'bits': lwe_bits}
        # --- depth
        depth_tab = {}
        for r in g['depth']:
            h = int(r['depth'])
            t = depth_tab.setdefault(h, dict(keys=0, dec_ok=0, bound_max=0.0, noise_max=0.0, worst=_num(r['worst_bound_fn']),
                                            worst_dec=int(r['worst_dec_guaranteed']), fn_f=0, fn_t=0, fp_f=0, fp_t=0,
                                            leaves=int(r['leaves'])))
            t['keys'] += 1
            t['dec_ok'] += int(r['dec_correct'])
            t['bound_max'] = max(t['bound_max'], _num(r['bound_fn']))
            t['noise_max'] = max(t['noise_max'], _num(r['noise_inf']))
            t['fn_f'] += int(r['fn_failures'])
            t['fn_t'] += int(r['fn_trials'])
            t['fp_f'] += int(r['fp_failures'])
            t['fp_t'] += int(r['fp_trials'])
        sup_depth, sup_depth_apriori = None, None
        for h in sorted(depth_tab):
            t = depth_tab[h]
            if t['dec_ok'] == t['keys'] and t['bound_max'] <= args.fn_threshold and (sup_depth == h - 1 or h == 0):
                sup_depth = h
            if t['worst_dec'] and t['worst'] <= args.fn_threshold and (sup_depth_apriori == h - 1 or h == 0):
                sup_depth_apriori = h
        res['depth'] = depth_tab
        res['supported_depth'] = sup_depth
        res['supported_depth_a_priori'] = sup_depth_apriori
        # --- errors
        err_tab = {}
        for r in g['errors']:
            k_ = (r['scenario'], r['case'])
            t = err_tab.setdefault(k_, dict(f=0, t=0, bmax=0.0, lfp=-1e9, nmax=0.0, dec_ok=0, dec_n=0, keys=0))
            t['keys'] += 1
            t['f'] += int(r['failures'])
            t['t'] += int(r['trials'])
            t['bmax'] = max(t['bmax'], _num(r.get('bound_fn_max')))
            t['lfp'] = max(t['lfp'], _num(r.get('log2_bound_fp_max'), -1e9))
            t['nmax'] = max(t['nmax'], _num(r['max_noise_inf']))
            a, b = _ratio(r['dec_correct'])
            t['dec_ok'] += a
            t['dec_n'] += b
        res['errors'] = {'%s | %s' % k_: v for k_, v in err_tab.items()}
        supported = []
        for sc in SCENARIOS:
            fn = err_tab.get((sc, 'FN (t = mu)'))
            if fn and fn['dec_ok'] == fn['dec_n'] and fn['bmax'] <= args.fn_threshold:
                supported.append(sc)
        res['supported_circuits'] = supported
        # --- security components (Reviewer 1, point 2): the bounds of the supported circuits, or of
        # fresh ciphertexts if no circuit meets the threshold
        basis = []                       # (label, eps_fn, B_Delta, FN failures, FN tests)

        def from_errors(sc):
            fn = err_tab.get((sc, 'FN (t = mu)'))
            nm = max([t['nmax'] for (s2, _), t in err_tab.items() if s2 == sc] or [0.0])
            return (sc, fn['bmax'], nm, fn['f'], fn['t']) if fn else None

        for sc in supported:
            basis.append(from_errors(sc))
        for h in sorted(depth_tab):
            if sup_depth is not None and h <= sup_depth:
                t = depth_tab[h]
                basis.append(('depth %d' % h, t['bound_max'], t['noise_max'], t['fn_f'], t['fn_t']))
        basis_note = 'the supported circuits'
        if not basis:
            fb = from_errors('fresh')
            if fb is None and 0 in depth_tab:
                t = depth_tab[0]
                fb = ('depth 0', t['bound_max'], t['noise_max'], t['fn_f'], t['fn_t'])
            if fb is not None:
                basis.append(fb)
                basis_note = 'fresh ciphertexts; no circuit meets the threshold'
        eps_fn = max([b[1] for b in basis] or [0.0])
        bdelta = max([b[2] for b in basis] or [0.0])
        fn_f, fn_t = sum(b[3] for b in basis), sum(b[4] for b in basis)
        res['basis_of_bounds'] = [b[0] for b in basis]
        md += ['### Security, stated separately (Reviewer 1, point 2)', '',
               '| Item | Value |', '|---|---|']
        if lwe_bits is not None:
            md.append('| LWE (primal attack, core-SVP 2^(0.292 beta), ADPS16 condition, m = %d samples) | '
                      'beta = %d, about %.1f bits |' % (P.m, res['lwe']['beta'], lwe_bits))
        else:
            md.append('| LWE | not computed (lwe_coresvp_estimate.py missing or --no-lwe) |')
        md.append('| Hash H | SHA-256 truncated to lambda = %d bits; a wrong reference value is accepted with '
                  'probability 2^-%d per test |' % (P.lam, P.lam))
        if bdelta > 0:
            lgg = log2_guess(bdelta, P)
            base = min(1.0, 2.0 / 3.0 + 2 ** P.r * bdelta / P.q)
            res['log2_eps_guess'] = lgg
            res['eps_fn'] = eps_fn
            res['B_delta'] = bdelta
            lo, hi = ref.wilson(fn_f, fn_t) if fn_t else (float('nan'), float('nan'))
            md.append('| Guessing the reference value (Lemma 9) | epsilon_guess = 2^%.1f (kappa = %d, B_Delta = 2^%.1f, '
                      'the largest noise of %s) |' % (lgg, kappa, lg(bdelta), basis_note))
            md.append('| Equality-test error | epsilon_FN <= %s (largest Theorem 2 bound with the actual noise; %s: %s); '
                      'measured false negatives %d/%d (95%% CI [%.2g, %.2g]); epsilon_FP <= 2^%.1f |' %
                      (fmt_e(eps_fn), basis_note, ', '.join(res['basis_of_bounds']), fn_f, fn_t, lo, hi,
                       log2_bound_fp_inf(bdelta, P)))
            md += ['', 'Terms of the simulation bound of Theorem 4, Adv <= Q eps_FN + (Q_H + Q) Q eps_guess + Adv_cpa. '
                   '"Guessing, bits" is log2(time/advantage) of the guessing term (Q_H hash queries take at least '
                   'Q_H time, so Q_H cancels).', '',
                   '| Q (tests) | Q eps_FN | guessing, bits | ' +
                   ' | '.join('log2((Q_H+Q) Q eps_guess), Q_H = 2^%d' % int(round(math.log2(qh))) for qh in args.QH) +
                   ' | kappa needed for 128-bit guessing |',
                   '|---|---|---|' + '---|' * len(args.QH) + '---|']
            res['overall'] = []
            for Q in args.Q:
                gbits = -(math.log2(Q) + lgg)
                absl = [math.log2((qh + Q) * Q) + lgg for qh in args.QH]
                kmin = int(math.ceil((128 + math.log2(Q)) / -math.log2(base))) if base < 1 else None
                res['overall'].append(dict(Q=Q, Q_eps_fn=Q * eps_fn, guess_bits=gbits, log2_abs=absl, kappa_min=kmin))
                md.append('| 2^%d | %s | %.1f | %s | %s |' % (int(round(math.log2(Q))), fmt_e(Q * eps_fn), gbits,
                                                             ' | '.join('%.1f' % a for a in absl), kmin))
        md.append('')
        # --- depth table
        md += ['### Supported multiplicative depth (depth experiment, balanced products)', '']
        if depth_tab:
            md += ['| depth | factors | Dec correct (keys) | max log2 abs(e_Delta) | Theorem 2 bound, actual noise (max) | '
                   'a priori bound (Remark 2) | Dec guaranteed a priori | FN failures | FP failures |',
                   '|---|---|---|---|---|---|---|---|---|']
            for h in sorted(depth_tab):
                t = depth_tab[h]
                md.append('| %d | %d | %d/%d | %.1f | %s | %s | %s | %d/%d | %d/%d |' %
                          (h, t['leaves'], t['dec_ok'], t['keys'], lg(t['noise_max']), fmt_e(t['bound_max']),
                           fmt_e(t['worst']), 'yes' if t['worst_dec'] else 'no', t['fn_f'], t['fn_t'], t['fp_f'], t['fp_t']))
            md += ['', 'Supported depth (actual noise): %s; guaranteed a priori by Remark 2: %s.' %
                   (sup_depth if sup_depth is not None else 'none', sup_depth_apriori if sup_depth_apriori is not None else 'none')]
        else:
            md.append('not run')
        md.append('')
        # --- error table
        md += ['### Error rates by circuit (errors experiment)', '']
        if err_tab:
            md += ['| circuit | case | failures / tests (95% CI) | bound | max log2 abs(e_Delta) | Dec correct | keys |',
                   '|---|---|---|---|---|---|---|']
            for sc in SCENARIOS:
                for case in ['FN (t = mu)'] + ['FP (delta = %s)' % x for x in DELTAS]:
                    t = err_tab.get((sc, case))
                    if not t:
                        continue
                    lo, hi = ref.wilson(t['f'], t['t'])
                    bound = fmt_e(t['bmax']) if case.startswith('FN') else '2^%.1f' % t['lfp']
                    md.append('| %s | %s | %d/%d ([%.2g, %.2g]) | %s | %.1f | %d/%d | %d |' %
                              (sc, case, t['f'], t['t'], lo, hi, bound, lg(t['nmax']), t['dec_ok'], t['dec_n'], t['keys']))
            md += ['', 'Supported circuits: %s.' % (', '.join(supported) or 'none')]
        else:
            md.append('not run')
        md.append('')
        # --- costs
        md += ['### Measured costs (timing experiment)', '']
        if g['timing']:
            path, env, r = g['timing']
            md.append('From `%s`: %d measured repetitions, GPU %s, products %s.' %
                      (os.path.basename(path), r.get('completed_reps', 0), env.get('gpu', '?'), env.get('gemm', '?')))
            md += ['', '| operation | median (ms) | mean (ms) | std (ms) |', '|---|---|---|---|']
            res['timing'] = {}
            for op, xs in r['raw_ms'].items():
                if not xs:
                    continue
                st = ref.stats(xs)
                res['timing'][op] = st
                md.append('| %s | %.3f | %.3f | %.3f |' % (op, st['median'], st['mean'], st['std']))
            md += ['', '| communication | bytes | MB |', '|---|---|---|']
            for k_, v in r['comm_bytes'].items():
                md.append('| %s | %d | %.1f |' % (k_, v, v / 1e6))
            if 'est_online_latency_ms_median' in r:
                md += ['', 'Estimated online latency of one test at %g Mbit/s (helpers in parallel): %.2f s.' %
                       (r.get('bandwidth_mbps', 1000.0), r['est_online_latency_ms_median'] / 1e3)]
            chk = r.get('checks', {})
            if chk:
                md += ['', 'Correctness checks: ' + '; '.join('%s %d/%d' % (k_, a, b) for k_, (a, b) in chk.items()) + '.']
        else:
            md.append('not run')
        md.append('')
        out['n%d_L%d_k%d' % (n, L, kappa)] = res
    tag = args.tag or now_tag()
    md_path = os.path.join(args.out or d, 'summary_%s.md' % tag)
    with open(md_path, 'w', encoding='utf-8') as f:
        f.write('\n'.join(md) + '\n')
    write_json(os.path.join(args.out or d, 'summary_%s.json' % tag), out)
    print('\n'.join(md))
    print('\nwritten: %s and summary_%s.json' % (md_path, tag))
    return 0


# ---------------------------------------------------------------------------------------------
# One checked run at a large parameter set, with projected durations
# ---------------------------------------------------------------------------------------------
def ginv_columns(c2_np, cols, P):
    """Columns cols of G^{-1}(c2) as a uint64 N x len(cols) matrix (row i L + j = bit j of row i)."""
    sub = c2_np[:, cols]
    bits = (sub[:, None, :] >> np.arange(P.L, dtype=U64)[None, :, None]) & U64(1)
    return bits.reshape(P.N, len(cols))


def run_bigcheck(args):
    init_gpu(args, [make_params(args.n[0], args.logq[0], args.kappa, args)])
    rng = np.random.default_rng(args.seed)
    n, L = args.n[0], args.logq[0]
    P = make_params(n, L, args.kappa, args)
    env = environment()
    print('environment:', json.dumps(env, ensure_ascii=False))
    print('products on the GPU:', GEMM_DESC + ('' if GEMM_TOPS is None else
                                               ' (probe: %.0f x 10^12 int8 operations/s)' % GEMM_TOPS))
    cbytes = ref.comm_bytes(P)
    print('\n=== bigcheck: n = %d, q = 2^%d, N = %d, m = %d, ell = %d, kappa = %d ===' % (n, L, P.N, P.m, P.ell, P.kappa))
    print('  ciphertext %.2f GB; one test moves %.1f GB (offline user->helpers %.1f GB, online CSP->helpers %.1f GB)' %
          (cbytes['ciphertext_c'] / 1e9,
           (cbytes['offline user->helpers (all ell)'] + cbytes['online CSP->helpers (all ell)']) / 1e9,
           cbytes['offline user->helpers (all ell)'] / 1e9, cbytes['online CSP->helpers (all ell)'] / 1e9))
    warn_memory(P)
    ok = True
    T = {}

    def check(name, cond):
        nonlocal ok
        print('  [%s] %s' % ('ok' if cond else 'FAIL', name), flush=True)
        ok &= bool(cond)

    def step(name, fn, *a):
        out, ms = timed(fn, *a)
        T[name] = ms
        print('  %-44s %10.2f s' % (name, ms / 1e3), flush=True)
        return out

    torch.cuda.reset_peak_memory_stats(DEV)
    keys = [secrets.token_bytes(32) for _ in range(P.ell)]
    K = step('Setup', setup, P, rng)
    print('  key: |sum e_i| = %.2f sqrt(m) sigma' % K.z)
    helpers = [Helper(j, K.shares[j], keys[j]) for j in range(P.ell)]
    fast = [Helper(j, K.shares[j], None) for j in range(P.ell)]
    mu1, mu2 = rand_q(rng, P), rand_q(rng, P)
    c1 = step('Enc', enc, mu1, K, P)
    check('Dec(Enc(mu)) = mu', dec(c1, K, P) == mu1)
    e1 = noise_of(c1, mu1, K, P)
    check('Lemma 1: noise of a fresh ciphertext at most m B (max |e| = 2^%.1f)' % lg(float(np.max(np.abs(e1)))),
          int(np.max(np.abs(e1))) <= P.m * P.B)
    c2 = step('Enc (second)', enc, mu2, K, P)
    s = step('Add', add, c1, c2, P)
    check('Dec(Add) = mu_1 + mu_2', dec(s, K, P) == (mu1 + mu2) % P.q)
    del s
    cb = step('Enc (bit 1)', enc, 1, K, P)
    c1_host = c1.cpu()
    del c1
    free()
    pr = step('Mul', mul, cb, c2, P)
    check('Dec(Mul) = 1 * mu_2', dec(pr, K, P) == mu2)
    cols = sorted(rng.choice(P.N, size=min(4, P.N), replace=False).tolist())
    t0 = time.perf_counter()
    exact = (u64(cb) @ ginv_columns(u64(c2), cols, P)) & P.mask
    check('Mul: %d random columns equal the exact CPU product (%.0f s on the CPU)' % (len(cols), time.perf_counter() - t0),
          np.array_equal(u64(pr[:, cols]), exact))
    e_mul = noise_of(pr, mu2, K, P)
    binf, l2 = noise_stats(e_mul)
    print('  noise after one multiplication: max |e| = 2^%.1f, ||e||_2 = 2^%.1f; Theorem 2 bound for a test of this '
          'product (noise of c_t ignored): %.2e' % (lg(binf), lg(l2), bound_fn_l2(l2, P)))
    del pr, cb, c2, e_mul
    free()
    c1 = c1_host.to(DEV)
    del c1_host
    alpha = rand_q(rng, P)
    cm = step('MulConst', mul_const, c1, alpha, P)
    check('Dec(MulConst) = alpha mu_1', dec(cm, K, P) == (alpha * mu1) % P.q)
    g = [int(x) for x in ref.gadget_row(alpha, P)]
    Dm = np.array([[(g[j] >> jp) & 1 for j in range(L)] for jp in range(L)], dtype=U64)
    blk = int(rng.integers(0, P.n1))
    exact = (u64(c1[:, blk * L:(blk + 1) * L]) @ Dm) & P.mask
    check('MulConst: one L-column block equals the exact CPU product', np.array_equal(u64(cm[:, blk * L:(blk + 1) * L]), exact))
    del cm
    free()
    outs = []
    for t, expect in ((mu1, True), ((mu1 + 1) % P.q, False)):
        (Dc, Dh, tm, _), ms = timed(test_parm_gen, t, K, P, rng, keys)
        T['TestParmGen'] = ms
        out, ver, comp, test_ms = run_test(c1, Dc, Dh, helpers, P)
        T['helper_verify'] = statistics.fmean(ver)
        T['helper_compute'] = statistics.fmean(comp)
        print('  %-44s %10.2f s  (encryption of t %.1f s, serialization and tags %.1f s)' %
              ('TestParmGen', ms / 1e3, tm['enc_t'] / 1e3, tm['auth'] / 1e3), flush=True)
        print('  %-44s %10.2f s  (verify %.2f s on the CPU, compute %.3f s on the GPU)' %
              ('TestTrapGen (one helper)', (T['helper_verify'] + T['helper_compute']) / 1e3,
               T['helper_verify'] / 1e3, T['helper_compute'] / 1e3), flush=True)
        outs.append(out == expect)
        del Dh
        free()
    check('Test with authentication: True for t = mu, False for t = mu + 1', all(outs))
    # one test as in the experiments errors and depth: c - c_t shared, no authentication
    ct = enc(mu1, K, P)
    cD = red(c1 - ct, P)
    del ct
    free()
    nt = 5
    sync()
    t0 = time.perf_counter()
    res_fast = []
    for _ in range(nt):
        Dc, Dh, _, _ = make_param_set(K, P, rng, None, None, None)
        res_fast.append(run_test(None, Dc, Dh, fast, P, cD=cD)[0])
    sync()
    T['test_fast'] = (time.perf_counter() - t0) * 1e3 / nt
    check('Test as in the experiments (shared c - c_t, no tags): True %d times' % nt, all(res_fast))
    print('  %-44s %10.2f s' % ('one test in the experiments errors and depth', T['test_fast'] / 1e3))
    del cD
    peak = torch.cuda.max_memory_allocated(DEV) / 1e9
    print('  GPU memory peak (allocated): %.2f GB' % peak)
    # projections
    enc_s, mul_s = T['Enc'] / 1e3, T['Mul'] / 1e3
    mc_s, setup_s, tf = T['MulConst'] / 1e3, T['Setup'] / 1e3, T['test_fast'] / 1e3
    test_auth = T['TestParmGen'] / 1e3 + max(T['helper_verify'] / 1e3, P.ell * T['helper_compute'] / 1e3)
    rep_s = setup_s + 3 * enc_s + mul_s + mc_s + 2 * test_auth + 5
    print('\nprojected durations (from the times above; other users of the GPU make everything slower):')
    print('  timing, %d + %d repetitions: about %s' % (args.plan_warmup, args.plan_repeat,
                                                       fmt_s((args.plan_warmup + args.plan_repeat) * rep_s)))
    D = args.plan_depth
    nd_ = args.plan_depth_deltas
    per_key = (2 ** D * enc_s + (2 ** D - 1) * mul_s + (D + 1) * (1 + nd_) * (enc_s + 0.5) +
               (D + 1) * (args.plan_depth_trials_eq + nd_ * args.plan_depth_trials_neq) * tf + setup_s)
    print('  depth 0..%d, %d keys, %d + %d x %d tests per depth: about %s' %
          (D, args.plan_keys, args.plan_depth_trials_eq, nd_, args.plan_depth_trials_neq, fmt_s(args.plan_keys * per_key)))
    circ = {'fresh': enc_s, 'add': 2 * enc_s, 'mulconst': enc_s + mc_s, 'mul': 2 * enc_s + mul_s}
    ne = args.plan_err_deltas
    blocks = -(-args.plan_err_trials_eq // args.plan_ct_reuse) + ne * -(-args.plan_err_trials_neq // args.plan_ct_reuse)
    tests = args.plan_err_trials_eq + ne * args.plan_err_trials_neq
    per_key = setup_s + sum(blocks * (circ[s_] + enc_s + 0.5) + tests * tf for s_ in SCENARIOS)
    print('  errors, %d keys x 4 circuits x (%d + %d x %d) tests, --ct-reuse %d: about %s' %
          (args.plan_keys, args.plan_err_trials_eq, ne, args.plan_err_trials_neq, args.plan_ct_reuse,
           fmt_s(args.plan_keys * per_key)))
    del c1, K, helpers, fast
    free()
    print('BIGCHECK', 'PASSED' if ok else 'FAILED')
    return 0 if ok else 1


# ---------------------------------------------------------------------------------------------
# Self-test
# ---------------------------------------------------------------------------------------------
class _RefKeys:
    pass


def selftest_params(args):
    """Parameter sets whose products the self-test probes: its own, and the largest experiment (so that
    the self-test checks the configuration that the experiments will use)."""
    ps = [ref.Params(n=8, L=L, ell=3, kappa=16) for L in (16, 20, 32, 64)]
    if not args.quick:
        ps += [ref.Params(n=64, L=L, ell=3, kappa=128) for L in (32, 64)]
    if args.probe_n:
        ps.append(ref.Params(n=args.probe_n, L=args.probe_logq, kappa=256))
    return ps


def run_selftest(args):
    global BLOCK_COLS, ROW_CHUNK
    init_gpu(args, selftest_params(args))
    rng = np.random.default_rng(args.seed if args.seed is not None else 2026)
    ok = True

    def check(name, cond):
        nonlocal ok
        print('  [%s] %s' % ('ok' if cond else 'FAIL', name), flush=True)
        ok &= bool(cond)

    env = environment()
    print('environment:', json.dumps(env, ensure_ascii=False))
    print('products on the GPU:', GEMM_DESC)

    saved = (BLOCK_COLS, ROW_CHUNK)
    BLOCK_COLS, ROW_CHUNK = 24, 32             # small blocks: exercise padding and every loop
    print('building blocks against NumPy uint64 arithmetic')
    for L in (16, 20, 32, 64):
        P = ref.Params(n=8, L=L, ell=3, kappa=16, r=1, lam=128)
        x = ref.uniform(rng, (37,), P)
        C = ref.uniform(rng, (37, 53), P)
        check('L = %d: vector-matrix product' % L, np.array_equal(u64(vecmat_t(i64(x), i64(C), P)), ref.vecmat_q(x, C, P)))
        X = ref.uniform(rng, (45, 77), P)
        D = digits(i64(X), P).cpu().numpy().astype(np.int64)
        rec = np.zeros(X.shape, dtype=U64)
        for k in range(D.shape[0]):
            rec += np.ascontiguousarray(D[k, :45, :77]).view(U64) * U64(1 << (8 * k))   # wraps modulo 2^64
        check('L = %d: digits in [-128, 127] and X = sum 256^k D_k mod q' % L,
              D.min() >= -128 and D.max() <= 127 and np.array_equal(rec & P.mask, X))
        good = True
        for rows, K_, ncols in ((9, 13, 7), (40, 300, 50), (100, 1000, 129)):
            X = ref.uniform(rng, (rows, K_), P)
            Bm = rng.integers(0, 2, size=(K_, ncols), dtype=np.uint8)
            exp = (X @ Bm.astype(U64)) & P.mask
            got = u64(gemm_binary(digits(i64(X), P), rows, K_,
                                  fill_const(torch.from_numpy(Bm.astype(np.int8)).to(DEV)), ncols, P))
            good &= np.array_equal(got, exp)
        check('L = %d: products with 0/1 matrices (three shapes, several blocks)' % L, good)
        c1 = ref.uniform(rng, (P.n1, P.N), P)
        c2 = ref.uniform(rng, (P.n1, P.N), P)
        check('L = %d: Mul equals fhecet_bench.mul bit by bit' % L,
              np.array_equal(u64(mul(i64(c1), i64(c2), P)), ref.mul(c1, c2, P)))
        alpha = rand_q(rng, P)
        check('L = %d: MulConst equals fhecet_bench.mul_const bit by bit' % L,
              np.array_equal(u64(mul_const(i64(c1), alpha, P)), ref.mul_const(c1, alpha, P)))
        xs = ref.uniform(rng, (P.N,), P)
        S = rng.integers(-1, 2, size=(P.N, 24), dtype=np.int8)
        check('L = %d: product with a ternary matrix equals fhecet_bench.mat_small' % L,
              np.array_equal(u64(vec_ternary(i64(xs), torch.from_numpy(S).to(DEV), P)),
                             ref.mat_small(xs, S.astype(np.float64), P)))
        u = u64(uniform_t((4000,), P))
        check('L = %d: uniform residues lie in [0, q) and use the top bit' % L,
              int(u.max()) < P.q and int(u.max()) >= P.q // 2)
    BLOCK_COLS, ROW_CHUNK = saved
    P = ref.Params(n=8, L=32, ell=3, kappa=16, r=1, lam=128)
    S, _ = sample_sigma(P)
    Sn = S.cpu().numpy()
    check('Sigma: N x kappa, entries in {-1, 0, 1}, full column rank modulo 2',
          Sn.shape == (P.N, P.kappa) and set(np.unique(Sn).tolist()) <= {-1, 0, 1} and ref.full_rank_mod2(Sn))

    for L in (16, 32, 64):
        P = ref.Params(n=8, L=L, ell=3, kappa=16, r=1, lam=128)
        print('L = %d (n = %d, N = %d, m = %d)' % (L, P.n, P.N, P.m))
        K = setup(P, rng)
        check('sk^T A = e^T', np.array_equal(ref.vecmat_q(K.sk_np, u64(K.A), P), ref.signed_to_q(K.e, P)))
        tot = K.shares_np[0].copy()
        for s in K.shares_np[1:]:
            tot = (tot + s) & P.mask
        check('sum of shares = sk', np.array_equal(tot, K.sk_np))
        mus = [rand_q(rng, P) for _ in range(5)] + [0, 1, P.q - 1, P.q // 2]
        check('Dec(Enc(mu)) = mu for mu in Z_q', all(dec(enc(mu, K, P), K, P) == mu for mu in mus))
        a, b = rand_q(rng, P), rand_q(rng, P)
        check('Add', dec(add(enc(a, K, P), enc(b, K, P), P), K, P) == (a + b) % P.q)
        c2 = enc(b, K, P)
        check('Mul with mu_1 in {0, 1}', all(dec(mul(enc(bit, K, P), c2, P), K, P) == (bit * b) % P.q for bit in (0, 1)))
        c = enc(a, K, P)
        check('Mul(c, G) = c', np.array_equal(u64(mul(c, i64(ref.alpha_G(1, P)), P)), u64(c)))
        check('two encryptions of the same message differ', not np.array_equal(u64(enc(a, K, P)), u64(c)))
        RK = _RefKeys()
        RK.sk = K.sk_np
        e_c = noise_of(c, a, K, P)
        check('noise equals fhecet_bench.noise_of', np.array_equal(e_c, ref.noise_of(u64(c), a, RK, P)))
        B1 = int(np.max(np.abs(e_c)))
        check('Lemma 1: noise of a fresh ciphertext at most m B', B1 <= P.m * P.B)
        alpha = rand_q(rng, P)
        cm = mul_const(c, alpha, P)
        check('Lemma 2(c): noise after Mul by alpha G at most L B_1',
              int(np.max(np.abs(noise_of(cm, (a * alpha) % P.q, K, P)))) <= P.L * B1)
        check('Mul by a constant via alpha G', dec(cm, K, P) == (a * alpha) % P.q)
        check('MulConst agrees with the general Mul', np.array_equal(u64(cm), u64(mul(c, i64(ref.alpha_G(alpha, P)), P))))
        bit, b2 = 1, rand_q(rng, P)
        pr = mul(enc(bit, K, P), enc(b2, K, P), P)
        e_pr = noise_of(pr, b2, K, P)
        check('Lemma 2(b) and Remark 2: noise after one Mul at most (N + 1) m B',
              int(np.max(np.abs(e_pr))) <= worst_case_noise(P, 1, 1))
        if L >= 32:
            keys = [secrets.token_bytes(32) for _ in range(P.ell)]
            helpers = [Helper(j, K.shares[j], keys[j]) for j in range(P.ell)]
            mu = rand_q(rng, P)
            c = enc(mu, K, P)
            outs = []
            for t in (mu, (mu + 1) % P.q, (mu + P.q // 2) % P.q, rand_q(rng, P)):
                Dc, Dh, _, _ = test_parm_gen(t, K, P, rng, keys)
                ws = [helpers[j].compute(Dh[j], c, P)[0] for j in range(P.ell)]
                outs.append(ref.test(ws, Dc, P))
                ref_ws = [ref.mat_small((u64(Dh[j].P) + ref.vecmat_q(K.shares_np[j], (u64(c) - u64(Dh[j].ct)) & P.mask, P))
                                        & P.mask, Dh[j].Sig.cpu().numpy().astype(np.float64), P) for j in range(P.ell)]
                if not all(np.array_equal(w, rw) for w, rw in zip(ws, ref_ws)):
                    outs.append('mismatch')
                if not all(helpers[j].verify(Dh[j], P)[0] for j in range(P.ell)):
                    outs.append('tag')
            check('Test: True for t = mu, False for three t != mu; w_j equal the CPU values; tags verify',
                  outs == [True, False, False, False])
            Dc, Dh, _, _ = test_parm_gen(mu, K, P, rng, keys)
            out = run_test(c, Dc, Dh, helpers, P)[0]
            check('run_test with tags checked in parallel threads: True for t = mu', out is True)
            try:
                run_test(c, Dc, Dh, helpers, P)
                check('a parameter set cannot be used twice', False)
            except ValueError:
                check('a parameter set cannot be used twice', True)
            Dc, Dh, _, _ = test_parm_gen(mu, K, P, rng, keys)
            Dh[0].tag = bytes(32)
            try:
                run_test(c, Dc, Dh, helpers, P)
                check('a parameter set with a wrong tag is rejected', False)
            except ValueError:
                check('a parameter set with a wrong tag is rejected', True)
            # the shortcut of the experiments: shared c - c_t and a reused c_t give the same w_j
            ct = enc(mu, K, P)
            ct_np = u64(ct)
            cD = red(c - ct, P)
            fresh = [Helper(j, K.shares[j], keys[j]) for j in range(P.ell)]
            same = True
            for _ in range(3):
                Dc, Dh, _, _ = make_param_set(K, P, rng, ct, ct_np, keys)
                w_own = [fresh[j].compute(Dh[j], c, P)[0] for j in range(P.ell)]
                for j in range(P.ell):
                    fresh[j].used.discard(Dh[j].test_id)
                w_sh = [fresh[j].compute(Dh[j], None, P, cD)[0] for j in range(P.ell)]
                same &= all(np.array_equal(a_, b_) for a_, b_ in zip(w_own, w_sh)) and ref.test(w_sh, Dc, P)
                same &= all(fresh[j].verify(Dh[j], P)[0] for j in range(P.ell))
            check('shared c - c_t and a reused c_t: same w_j, Test True, tags verify', same)
        del K
    if not args.quick:
        for L in (32, 64):
            P = ref.Params(n=64, L=L, ell=3, kappa=128, r=1, lam=128)
            print('L = %d, n = 64 (N = %d, m = %d): full-size blocks' % (L, P.N, P.m))
            c1 = ref.uniform(rng, (P.n1, P.N), P)
            c2 = ref.uniform(rng, (P.n1, P.N), P)
            check('Mul equals fhecet_bench.mul bit by bit', np.array_equal(u64(mul(i64(c1), i64(c2), P)), ref.mul(c1, c2, P)))
            alpha = rand_q(rng, P)
            check('MulConst equals fhecet_bench.mul_const bit by bit',
                  np.array_equal(u64(mul_const(i64(c1), alpha, P)), ref.mul_const(c1, alpha, P)))
            K = setup(P, rng)
            mu = rand_q(rng, P)
            c = enc(mu, K, P)
            check('Dec(Enc(mu)) = mu', dec(c, K, P) == mu)
            b = rand_q(rng, P)
            check('Dec(Mul) = 1 * mu_2', dec(mul(enc(1, K, P), enc(b, K, P), P), K, P) == b)
            helpers = [Helper(j, K.shares[j], None) for j in range(P.ell)]
            outs = []
            for t in (mu, (mu + 1) % P.q):
                Dc, Dh, _, _ = test_parm_gen(t, K, P, rng, None)
                outs.append(run_test(c, Dc, Dh, helpers, P)[0])
            check('Test: True for t = mu, False for t = mu + 1', outs == [True, False])
            del K
    # every experiment once on tiny parameters, then the summary of their files
    tmp = tempfile.mkdtemp(prefix='fhecet_selftest_')
    try:
        ap = build_parser()
        base = ['--helpers', '3', '--out', tmp, '--seed', '7', '--oom-retries', '0']
        print('experiments on tiny parameters (files in %s)' % tmp)
        run_timing(ap.parse_args(['timing', '--n', '8', '--logq', '32', '--kappa', '16', '--repeat', '2',
                                  '--warmup', '0', '--tag', 'st'] + base))
        run_depth(ap.parse_args(['depth', '--n', '8', '--logq', '64', '--kappa', '16', '--keys', '2',
                                 '--max-depth', '2', '--trials-eq', '6', '--trials-neq', '3', '--tag', 'st'] + base))
        run_errors(ap.parse_args(['errors', '--n', '8', '--logq', '32', '--kappa', '16', '--keys', '2',
                                  '--trials-eq', '6', '--trials-neq', '3', '--ct-reuse', '4', '--tag', 'st'] + base))
        rc = run_summary(ap.parse_args(['summary', '--dir', tmp, '--tag', 'st', '--no-lwe']))
        with open(os.path.join(tmp, 'depth_st.csv'), newline='') as f:
            drows = list(csv.DictReader(f))
        with open(os.path.join(tmp, 'errors_st.csv'), newline='') as f:
            erows = list(csv.DictReader(f))
        check('depth: 2 keys x depths 0, 1, 2; every decryption correct; no false positive',
              len(drows) == 6 and all(r['dec_correct'] == '1' for r in drows) and all(r['fp_failures'] == '0' for r in drows))
        check('depth: Remark 2 bounds the measured noise at every depth',
              all(float(r['noise_inf']) <= 2.0 ** float(r['worst_log2_B']) + worst_case_noise(
                  ref.Params(n=8, L=64, ell=3, kappa=16), 0) for r in drows))
        check('errors: 2 keys x 4 circuits x 4 cases, no false positive, every decryption correct',
              len(erows) == 32 and all(r['failures'] == '0' for r in erows if r['case'].startswith('FP'))
              and all(_ratio(r['dec_correct'])[0] == _ratio(r['dec_correct'])[1] for r in erows))
        check('timing and summary files written', rc == 0 and os.path.exists(os.path.join(tmp, 'timing_st.json'))
              and os.path.exists(os.path.join(tmp, 'summary_st.md')))
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
    free()
    print('SELFTEST', 'PASSED' if ok else 'FAILED')
    return 0 if ok else 1


# ---------------------------------------------------------------------------------------------
# Command line
# ---------------------------------------------------------------------------------------------
def build_parser():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest='cmd', metavar='{selftest,bigcheck,timing,depth,errors,summary}')

    def gpu_opts(p):
        p.add_argument('--device', default='cuda:0', help='GPU to use (default cuda:0)')
        p.add_argument('--gemm', choices=['auto', 'int8', 'fp32'], default='auto',
                       help='int8 tensor cores (torch._int_mm) or float32 products; auto tests int8 first')
        p.add_argument('--block-cols', type=int, default=None,
                       help='columns of the 0/1 matrix produced at a time (multiple of 8); default: from the probe')
        p.add_argument('--reprobe', action='store_true',
                       help='probe the configurations of the int8 products again (ignore gemm_probe_cache.json)')
        p.add_argument('--gemm-config', default=None,
                       help='probe only this configuration layout:kchunk:block_cols:row_chunk, e.g. col:0:4096:1048576')
        p.add_argument('--cpu-threads', type=int, default=0, help='CPU threads for hashing (default min(32, cores))')
        p.add_argument('--oom-retries', type=int, default=30,
                       help='retries after the GPU runs out of memory (shared GPU), default 30')
        p.add_argument('--oom-wait', type=int, default=120, help='seconds to wait before such a retry, default 120')

    def common(p):
        p.add_argument('--n', type=int, nargs='+', default=[2900], help='LWE dimensions n')
        p.add_argument('--logq', type=int, nargs='+', default=[64], help='L with q = 2^L (2..64)')
        p.add_argument('--helpers', type=int, default=10, help='number of helpers ell')
        p.add_argument('--r', type=int, default=1, help='bits kept per coordinate after rounding')
        p.add_argument('--lam', type=int, default=128, help='security parameter lambda (hash output bits)')
        p.add_argument('--m', default='lemma7',
                       help="LWE samples m: 'lemma7' (default) for N + 2 lambda + 2 ceil(log2 N), 'N', or a number")
        p.add_argument('--sigma', type=float, default=3.2, help='standard deviation of chi')
        p.add_argument('--bound', type=int, default=None, help='bound B of chi (default ceil(6 sigma))')
        p.add_argument('--seed', type=int, default=None, help='seed of the pseudorandom generators')
        p.add_argument('--out', default='results_1212', help='output directory')
        p.add_argument('--tag', default=None, help='suffix of the output files')
        gpu_opts(p)

    p = sub.add_parser('selftest', help='compare every GPU operation with fhecet_bench.py; tiny experiments')
    p.add_argument('--seed', type=int, default=None)
    p.add_argument('--quick', action='store_true', help='skip the checks with n = 64')
    p.add_argument('--probe-n', type=int, default=2900,
                   help='also probe the products of this n (the largest experiment), 0 to skip; default 2900')
    p.add_argument('--probe-logq', type=int, default=64, help='L of that parameter set, default 64')
    gpu_opts(p)

    p = sub.add_parser('bigcheck', help='one checked run of every algorithm for one large parameter set')
    common(p)
    p.add_argument('--kappa', type=int, default=256, help='columns of Sigma')
    p.add_argument('--auth', choices=['hmac'], default='hmac', help=argparse.SUPPRESS)
    for name, val, hlp in (('plan-warmup', 1, 'timing warm-up repetitions'), ('plan-repeat', 5, 'timing repetitions'),
                           ('plan-keys', 3, 'keys in depth and errors'), ('plan-depth', 3, 'largest depth'),
                           ('plan-depth-trials-eq', 200, 'depth: tests with t = mu per depth'),
                           ('plan-depth-trials-neq', 100, 'depth: tests per kind of t != mu'),
                           ('plan-depth-deltas', 2, 'depth: kinds of t != mu'),
                           ('plan-err-trials-eq', 600, 'errors: tests with t = mu per circuit'),
                           ('plan-err-trials-neq', 200, 'errors: tests per kind of t != mu'),
                           ('plan-err-deltas', 3, 'errors: kinds of t != mu'),
                           ('plan-ct-reuse', 100, 'errors: tests per pair (c, c_t)')):
        p.add_argument('--' + name, type=int, default=val, help='projection: ' + hlp)

    p = sub.add_parser('timing', help='running times and communication')
    common(p)
    p.add_argument('--kappa', type=int, default=256, help='columns of Sigma')
    p.add_argument('--auth', choices=['hmac', 'none'], default='hmac',
                   help='authenticate parameter sets with HMAC-SHA256 (stand-in for the authenticated channel)')
    p.add_argument('--repeat', type=int, default=5, help='measured repetitions')
    p.add_argument('--warmup', type=int, default=1, help='unmeasured warm-up repetitions')
    p.add_argument('--ops', nargs='+', default=['mul'], help="include 'mul' to time the general Mul")
    p.add_argument('--bandwidth-mbps', type=float, default=1000.0, help='bandwidth for the latency estimate')
    p.add_argument('--no-offload', dest='offload', action='store_false',
                   help='keep c1 on the GPU during Mul (uses one more ciphertext of GPU memory)')

    p = sub.add_parser('depth', help='supported multiplicative depth')
    common(p)
    p.add_argument('--kappa', type=int, nargs='+', default=[256], help='columns of Sigma')
    p.add_argument('--auth', choices=['hmac', 'none'], default='none', help='authenticate parameter sets')
    p.add_argument('--keys', type=int, default=3, help='independent keys')
    p.add_argument('--max-depth', type=int, default=3, help='largest depth D (2^D fresh factors)')
    p.add_argument('--leaf', choices=['one', 'bit', 'small'], default='one',
                   help='messages of the factors: 1 (default), random bits, or random integers in [0, --small-max]')
    p.add_argument('--small-max', type=int, default=3, help='largest message of a factor for --leaf small')
    p.add_argument('--delta', nargs='+', default=['one', 'random'], choices=DELTAS,
                   help='differences mu - t for the tests with t != mu')
    p.add_argument('--trials-eq', type=int, default=200, help='tests with t = mu per depth')
    p.add_argument('--trials-neq', type=int, default=100, help='tests per kind of t != mu per depth')

    p = sub.add_parser('errors', help='false-negative and false-positive rates of Test')
    common(p)
    p.add_argument('--kappa', type=int, nargs='+', default=[256], help='columns of Sigma')
    p.add_argument('--auth', choices=['hmac', 'none'], default='none', help='authenticate parameter sets')
    p.add_argument('--keys', type=int, default=3, help='independent keys')
    p.add_argument('--scenarios', nargs='+', default=SCENARIOS, choices=SCENARIOS)
    p.add_argument('--delta', nargs='+', default=DELTAS, choices=DELTAS,
                   help='differences mu - t for the false-positive trials')
    p.add_argument('--trials-eq', type=int, default=600, help='tests with t = mu per circuit and key')
    p.add_argument('--trials-neq', type=int, default=200, help='tests per kind of t != mu, circuit and key')
    p.add_argument('--ct-reuse', type=int, default=100, help='tests per pair (c, c_t)')
    p.add_argument('--progress', action='store_true', help='print a line after every pair (c, c_t)')

    p = sub.add_parser('summary', help='tables for the paper and the responses from the result files')
    p.add_argument('--dir', default='results_1212', help='directory with the result files')
    p.add_argument('--out', default=None, help='output directory (default: --dir)')
    p.add_argument('--tag', default=None, help='suffix of the output files')
    p.add_argument('--fn-threshold', type=float, default=1e-6,
                   help='largest Theorem 2 bound for which a circuit counts as supported (default 1e-6)')
    p.add_argument('--Q', type=float, nargs='+', default=[1.0, 2.0 ** 10, 2.0 ** 20], help='numbers of tests Q')
    p.add_argument('--QH', type=float, nargs='+', default=[2.0 ** 64], help='numbers of hash queries Q_H')
    p.add_argument('--no-lwe', action='store_true', help='skip the LWE estimate')

    p = sub.add_parser('_probe')                   # child process of probe_gemm (not for direct use)
    p.add_argument('--device', default='cuda:0')
    p.add_argument('--layout', choices=['row', 'col'], required=True)
    p.add_argument('--kchunk', type=int, default=0)
    p.add_argument('--shapes', required=True)
    return ap


def main():
    ap = build_parser()
    args = ap.parse_args()
    if args.cmd is None:
        ap.print_help()
        return 2
    if args.cmd == '_probe' and torch is None:
        raise SystemExit('PyTorch is not installed')
    return {'selftest': run_selftest, 'bigcheck': run_bigcheck, 'timing': run_timing, 'depth': run_depth,
            'errors': run_errors, 'summary': run_summary, '_probe': run_probe}[args.cmd](args)


if __name__ == '__main__':
    sys.exit(main())
