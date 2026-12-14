# FHECET results summary

Generated 2026-12-12T18:33:09 from the files in `results_1212`. A circuit or depth counts as supported if every decryption was correct and the bound of Theorem 2, evaluated with the actual noise, is at most 1e-06.

## n = 1400, q = 2^32, kappa = 128

N = 44832, m = 45120, ell = 10, r = 1, lambda = 128, sigma = 3.2, B = 20.

### Security, stated separately (Reviewer 1, point 2)

| Item | Value |
|---|---|
| LWE (primal attack, core-SVP 2^(0.292 beta), ADPS16 condition, m = 45120 samples) | beta = 455, about 132.9 bits |
| Hash H | SHA-256 truncated to lambda = 128 bits; a wrong reference value is accepted with probability 2^-128 per test |
| Guessing the reference value (Lemma 9) | epsilon_guess = 2^-74.9 (kappa = 128, B_Delta = 2^11.4, the largest noise of fresh ciphertexts; no circuit meets the threshold) |
| Equality-test error | epsilon_FN <= 5.02e-03 (largest Theorem 2 bound with the actual noise; fresh ciphertexts; no circuit meets the threshold: fresh); measured false negatives 12/3000 (95% CI [0.0023, 0.007]); epsilon_FP <= 2^-74.9 |

Terms of the simulation bound of Theorem 4, Adv <= Q eps_FN + (Q_H + Q) Q eps_guess + Adv_cpa. "Guessing, bits" is log2(time/advantage) of the guessing term (Q_H hash queries take at least Q_H time, so Q_H cancels).

| Q (tests) | Q eps_FN | guessing, bits | log2((Q_H+Q) Q eps_guess), Q_H = 2^64 | kappa needed for 128-bit guessing |
|---|---|---|---|---|
| 2^0 | 5.02e-03 | 74.9 | -10.9 | 219 |
| 2^10 | 5.15e+00 | 64.9 | -0.9 | 236 |
| 2^20 | 5.27e+03 | 54.9 | 9.1 | 254 |

### Supported multiplicative depth (depth experiment, balanced products)

not run

### Error rates by circuit (errors experiment)

| circuit | case | failures / tests (95% CI) | bound | max log2 abs(e_Delta) | Dec correct | keys |
|---|---|---|---|---|---|---|
| fresh | FN (t = mu) | 12/3000 ([0.0023, 0.007]) | 5.02e-03 | 11.2 | 60/60 | 3 |
| fresh | FP (delta = random) | 0/600 ([0, 0.0064]) | 2^-74.9 | 11.2 | 12/12 | 3 |
| fresh | FP (delta = half) | 0/600 ([0, 0.0064]) | 2^-74.9 | 11.4 | 12/12 | 3 |
| fresh | FP (delta = one) | 0/600 ([0, 0.0064]) | 2^-74.9 | 11.2 | 12/12 | 3 |
| add | FN (t = mu) | 21/3000 ([0.0046, 0.011]) | 6.52e-03 | 11.6 | 60/60 | 3 |
| add | FP (delta = random) | 0/600 ([0, 0.0064]) | 2^-74.9 | 11.5 | 12/12 | 3 |
| add | FP (delta = half) | 0/600 ([0, 0.0064]) | 2^-74.9 | 11.5 | 12/12 | 3 |
| add | FP (delta = one) | 0/600 ([0, 0.0064]) | 2^-74.9 | 11.4 | 12/12 | 3 |
| mulconst | FN (t = mu) | 32/3000 ([0.0076, 0.015]) | 2.87e-02 | 13.2 | 60/60 | 3 |
| mulconst | FP (delta = random) | 0/600 ([0, 0.0064]) | 2^-74.9 | 13.2 | 12/12 | 3 |
| mulconst | FP (delta = half) | 0/600 ([0, 0.0064]) | 2^-74.9 | 13.2 | 12/12 | 3 |
| mulconst | FP (delta = one) | 0/600 ([0, 0.0064]) | 2^-74.9 | 13.3 | 12/12 | 3 |
| mul | FN (t = mu) | 2966/3000 ([0.98, 0.99]) | 1.00e+00 | 22.2 | 60/60 | 3 |
| mul | FP (delta = random) | 0/600 ([0, 0.0064]) | 2^-74.2 | 22.2 | 12/12 | 3 |
| mul | FP (delta = half) | 0/600 ([0, 0.0064]) | 2^-74.2 | 22.2 | 12/12 | 3 |
| mul | FP (delta = one) | 0/600 ([0, 0.0064]) | 2^-74.2 | 22.2 | 12/12 | 3 |

Supported circuits: none.

### Measured costs (timing experiment)

not run

## n = 1400, q = 2^32, kappa = 256

N = 44832, m = 45120, ell = 10, r = 1, lambda = 128, sigma = 3.2, B = 20.

### Security, stated separately (Reviewer 1, point 2)

| Item | Value |
|---|---|
| LWE (primal attack, core-SVP 2^(0.292 beta), ADPS16 condition, m = 45120 samples) | beta = 455, about 132.9 bits |
| Hash H | SHA-256 truncated to lambda = 128 bits; a wrong reference value is accepted with probability 2^-128 per test |
| Guessing the reference value (Lemma 9) | epsilon_guess = 2^-149.7 (kappa = 256, B_Delta = 2^11.5, the largest noise of fresh ciphertexts; no circuit meets the threshold) |
| Equality-test error | epsilon_FN <= 1.01e-02 (largest Theorem 2 bound with the actual noise; fresh ciphertexts; no circuit meets the threshold: fresh); measured false negatives 28/3000 (95% CI [0.0065, 0.013]); epsilon_FP <= 2^-128.0 |

Terms of the simulation bound of Theorem 4, Adv <= Q eps_FN + (Q_H + Q) Q eps_guess + Adv_cpa. "Guessing, bits" is log2(time/advantage) of the guessing term (Q_H hash queries take at least Q_H time, so Q_H cancels).

| Q (tests) | Q eps_FN | guessing, bits | log2((Q_H+Q) Q eps_guess), Q_H = 2^64 | kappa needed for 128-bit guessing |
|---|---|---|---|---|
| 2^0 | 1.01e-02 | 149.7 | -85.7 | 219 |
| 2^10 | 1.03e+01 | 139.7 | -75.7 | 236 |
| 2^20 | 1.05e+04 | 129.7 | -65.7 | 254 |

### Supported multiplicative depth (depth experiment, balanced products)

| depth | factors | Dec correct (keys) | max log2 abs(e_Delta) | Theorem 2 bound, actual noise (max) | a priori bound (Remark 2) | Dec guaranteed a priori | FN failures | FP failures |
|---|---|---|---|---|---|---|---|---|
| 0 | 1 | 3/3 | 11.1 | 9.94e-03 | 1.00e+00 | yes | 4/600 | 0/600 |
| 1 | 2 | 3/3 | 22.9 | 1.00e+00 | 1.00e+00 | no | 600/600 | 0/600 |
| 2 | 4 | 0/3 | 31.0 | 1.00e+00 | 1.00e+00 | no | 600/600 | 0/600 |

Supported depth (actual noise): none; guaranteed a priori by Remark 2: none.

### Error rates by circuit (errors experiment)

| circuit | case | failures / tests (95% CI) | bound | max log2 abs(e_Delta) | Dec correct | keys |
|---|---|---|---|---|---|---|
| fresh | FN (t = mu) | 28/3000 ([0.0065, 0.013]) | 1.01e-02 | 11.5 | 60/60 | 3 |
| fresh | FP (delta = random) | 0/600 ([0, 0.0064]) | 2^-128.0 | 11.2 | 12/12 | 3 |
| fresh | FP (delta = half) | 0/600 ([0, 0.0064]) | 2^-128.0 | 11.2 | 12/12 | 3 |
| fresh | FP (delta = one) | 0/600 ([0, 0.0064]) | 2^-128.0 | 11.2 | 12/12 | 3 |
| add | FN (t = mu) | 34/3000 ([0.0081, 0.016]) | 1.63e-02 | 11.9 | 60/60 | 3 |
| add | FP (delta = random) | 0/600 ([0, 0.0064]) | 2^-128.0 | 11.6 | 12/12 | 3 |
| add | FP (delta = half) | 0/600 ([0, 0.0064]) | 2^-128.0 | 11.7 | 12/12 | 3 |
| add | FP (delta = one) | 0/600 ([0, 0.0064]) | 2^-128.0 | 11.6 | 12/12 | 3 |
| mulconst | FN (t = mu) | 119/3000 ([0.033, 0.047]) | 1.34e-01 | 14.1 | 60/60 | 3 |
| mulconst | FP (delta = random) | 0/600 ([0, 0.0064]) | 2^-128.0 | 14.2 | 12/12 | 3 |
| mulconst | FP (delta = half) | 0/600 ([0, 0.0064]) | 2^-128.0 | 13.8 | 12/12 | 3 |
| mulconst | FP (delta = one) | 0/600 ([0, 0.0064]) | 2^-128.0 | 13.7 | 12/12 | 3 |
| mul | FN (t = mu) | 2700/3000 ([0.89, 0.91]) | 1.00e+00 | 23.5 | 60/60 | 3 |
| mul | FP (delta = random) | 0/600 ([0, 0.0064]) | 2^-128.0 | 23.5 | 12/12 | 3 |
| mul | FP (delta = half) | 0/600 ([0, 0.0064]) | 2^-128.0 | 23.5 | 12/12 | 3 |
| mul | FP (delta = one) | 0/600 ([0, 0.0064]) | 2^-128.0 | 23.5 | 12/12 | 3 |

Supported circuits: none.

### Measured costs (timing experiment)

From `timing_n1400_k256.json`: 5 measured repetitions, GPU NVIDIA RTX A6000, products int8 tensor cores (torch._int_mm), right factor column-major, inner dimension in one piece, 4096 columns per block.

| operation | median (ms) | mean (ms) | std (ms) |
|---|---|---|---|
| Setup | 47.008 | 46.922 | 0.428 |
| Enc | 145.311 | 145.273 | 0.237 |
| Dec | 0.229 | 0.283 | 0.106 |
| Add | 3.700 | 3.706 | 0.015 |
| Mul | 296.071 | 296.088 | 0.153 |
| MulConst | 53.197 | 53.405 | 0.468 |
| TestParmGen.masks_and_sigma | 4.428 | 4.486 | 0.177 |
| TestParmGen.reference_hash | 0.758 | 0.764 | 0.021 |
| TestParmGen.enc_t | 147.553 | 147.518 | 0.239 |
| TestParmGen.auth | 632.611 | 651.892 | 61.850 |
| TestParmGen.offline_steps_1_3 | 5.185 | 5.250 | 0.198 |
| TestParmGen.total | 785.377 | 804.660 | 62.111 |
| TestTrapGen.verify (one helper) | 568.791 | 577.630 | 24.762 |
| TestTrapGen.compute (one helper) | 6.587 | 6.593 | 0.016 |
| TestTrapGen (one helper) | 575.378 | 584.223 | 24.760 |
| TestTrapGen (all helpers, sequential) | 5753.775 | 5842.233 | 247.597 |
| Test | 0.219 | 0.221 | 0.017 |
| Baseline: user decrypts (Dec + compare) | 0.466 | 0.506 | 0.071 |
| Baseline: threshold decryption without smudging | 0.583 | 0.693 | 0.225 |

| communication | bytes | MB |
|---|---|---|
| ciphertext_c | 251238528 | 251.2 |
| Delta_helper_j (P_j, Sigma, c_t, id, tag) | 254287152 | 254.3 |
| Delta_CSP (id, h) | 32 | 0.0 |
| w_j | 1024 | 0.0 |
| offline user->helpers (all ell) | 2542871520 | 2542.9 |
| online CSP->helpers (all ell) | 2512385280 | 2512.4 |
| online helpers->CSP (all ell) | 10240 | 0.0 |
| baseline user-decrypt CSP->user | 179328 | 0.2 |
| baseline threshold-decrypt CSP->helpers (all ell) | 1793280 | 1.8 |
| baseline threshold-decrypt helpers->CSP (all ell) | 1280 | 0.0 |

Estimated online latency of one test at 1000 Mbit/s (helpers in parallel): 20.67 s.

Correctness checks: Dec correct (fresh) 5/5; Dec correct (Add) 5/5; Dec correct (Mul, mu_1 in {0,1}) 5/5; Dec correct (MulConst) 5/5; Test outcome for t = mu 5/5; Test outcome for t = mu + 1 5/5.

## n = 2900, q = 2^64, kappa = 256

N = 185664, m = 185956, ell = 10, r = 1, lambda = 128, sigma = 3.2, B = 20.

### Security, stated separately (Reviewer 1, point 2)

| Item | Value |
|---|---|
| LWE (primal attack, core-SVP 2^(0.292 beta), ADPS16 condition, m = 185956 samples) | beta = 450, about 131.4 bits |
| Hash H | SHA-256 truncated to lambda = 128 bits; a wrong reference value is accepted with probability 2^-128 per test |
| Guessing the reference value (Lemma 9) | epsilon_guess = 2^-149.8 (kappa = 256, B_Delta = 2^24.9, the largest noise of the supported circuits) |
| Equality-test error | epsilon_FN <= 3.04e-07 (largest Theorem 2 bound with the actual noise; the supported circuits: fresh, add, mulconst, depth 0, depth 1); measured false negatives 0/6600 (95% CI [0, 0.00058]); epsilon_FP <= 2^-128.0 |

Terms of the simulation bound of Theorem 4, Adv <= Q eps_FN + (Q_H + Q) Q eps_guess + Adv_cpa. "Guessing, bits" is log2(time/advantage) of the guessing term (Q_H hash queries take at least Q_H time, so Q_H cancels).

| Q (tests) | Q eps_FN | guessing, bits | log2((Q_H+Q) Q eps_guess), Q_H = 2^64 | kappa needed for 128-bit guessing |
|---|---|---|---|---|
| 2^0 | 3.04e-07 | 149.8 | -85.8 | 219 |
| 2^10 | 3.12e-04 | 139.8 | -75.8 | 236 |
| 2^20 | 3.19e-01 | 129.8 | -65.8 | 254 |

### Supported multiplicative depth (depth experiment, balanced products)

| depth | factors | Dec correct (keys) | max log2 abs(e_Delta) | Theorem 2 bound, actual noise (max) | a priori bound (Remark 2) | Dec guaranteed a priori | FN failures | FP failures |
|---|---|---|---|---|---|---|---|---|
| 0 | 1 | 3/3 | 12.3 | 9.58e-12 | 7.26e-08 | yes | 0/600 | 0/600 |
| 1 | 2 | 3/3 | 24.9 | 3.04e-07 | 6.74e-03 | yes | 0/600 | 0/600 |
| 2 | 4 | 3/3 | 41.4 | 2.82e-02 | 1.00e+00 | yes | 6/600 | 0/600 |
| 3 | 8 | 3/3 | 57.9 | 1.00e+00 | 1.00e+00 | no | 600/600 | 0/600 |

Supported depth (actual noise): 1; guaranteed a priori by Remark 2: 0.

### Error rates by circuit (errors experiment)

| circuit | case | failures / tests (95% CI) | bound | max log2 abs(e_Delta) | Dec correct | keys |
|---|---|---|---|---|---|---|
| fresh | FN (t = mu) | 0/1800 ([2.2e-19, 0.0021]) | 9.59e-12 | 12.4 | 18/18 | 3 |
| fresh | FP (delta = random) | 0/600 ([0, 0.0064]) | 2^-128.0 | 12.3 | 6/6 | 3 |
| fresh | FP (delta = half) | 0/600 ([0, 0.0064]) | 2^-128.0 | 12.3 | 6/6 | 3 |
| fresh | FP (delta = one) | 0/600 ([0, 0.0064]) | 2^-128.0 | 12.2 | 6/6 | 3 |
| add | FN (t = mu) | 0/1800 ([2.2e-19, 0.0021]) | 1.75e-11 | 12.9 | 18/18 | 3 |
| add | FP (delta = random) | 0/600 ([0, 0.0064]) | 2^-128.0 | 12.7 | 6/6 | 3 |
| add | FP (delta = half) | 0/600 ([0, 0.0064]) | 2^-128.0 | 12.8 | 6/6 | 3 |
| add | FP (delta = one) | 0/600 ([0, 0.0064]) | 2^-128.0 | 12.7 | 6/6 | 3 |
| mulconst | FN (t = mu) | 0/1800 ([2.2e-19, 0.0021]) | 3.11e-10 | 16.1 | 18/18 | 3 |
| mulconst | FP (delta = random) | 0/600 ([0, 0.0064]) | 2^-128.0 | 15.7 | 6/6 | 3 |
| mulconst | FP (delta = half) | 0/600 ([0, 0.0064]) | 2^-128.0 | 15.9 | 6/6 | 3 |
| mulconst | FP (delta = one) | 0/600 ([0, 0.0064]) | 2^-128.0 | 15.9 | 6/6 | 3 |
| mul | FN (t = mu) | 0/1800 ([2.2e-19, 0.0021]) | 1.20e-06 | 26.9 | 18/18 | 3 |
| mul | FP (delta = random) | 0/600 ([0, 0.0064]) | 2^-128.0 | 26.9 | 6/6 | 3 |
| mul | FP (delta = half) | 0/600 ([0, 0.0064]) | 2^-128.0 | 26.9 | 6/6 | 3 |
| mul | FP (delta = one) | 0/600 ([0, 0.0064]) | 2^-128.0 | 26.9 | 6/6 | 3 |

Supported circuits: fresh, add, mulconst.

### Measured costs (timing experiment)

From `timing_n2900_k256.json`: 5 measured repetitions, GPU NVIDIA RTX A6000, products int8 tensor cores (torch._int_mm), right factor column-major, inner dimension in one piece, 4096 columns per block.

| operation | median (ms) | mean (ms) | std (ms) |
|---|---|---|---|
| Setup | 572.327 | 572.184 | 0.493 |
| Enc | 12002.804 | 12003.043 | 13.083 |
| Dec | 1.333 | 1.318 | 0.042 |
| Add | 19.285 | 19.285 | 0.030 |
| Mul | 12800.292 | 12787.479 | 41.163 |
| MulConst | 820.522 | 820.473 | 0.092 |
| TestParmGen.masks_and_sigma | 4.276 | 4.276 | 0.018 |
| TestParmGen.reference_hash | 2.656 | 2.656 | 0.011 |
| TestParmGen.enc_t | 12096.609 | 12097.934 | 44.787 |
| TestParmGen.auth | 5930.938 | 5927.757 | 38.338 |
| TestParmGen.offline_steps_1_3 | 6.936 | 6.931 | 0.023 |
| TestParmGen.total | 18030.653 | 18032.623 | 12.423 |
| TestTrapGen.verify (one helper) | 4296.445 | 4551.320 | 575.577 |
| TestTrapGen.compute (one helper) | 40.658 | 40.672 | 0.042 |
| TestTrapGen (one helper) | 4337.123 | 4591.993 | 575.562 |
| TestTrapGen (all helpers, sequential) | 43371.226 | 45919.925 | 5755.621 |
| Test | 0.236 | 0.269 | 0.075 |
| Baseline: user decrypts (Dec + compare) | 1.595 | 1.702 | 0.320 |
| Baseline: threshold decryption without smudging | 3.906 | 4.001 | 0.260 |

| communication | bytes | MB |
|---|---|---|
| ciphertext_c | 4308890112 | 4308.9 |
| Delta_helper_j (P_j, Sigma, c_t, id, tag) | 4322257968 | 4322.3 |
| Delta_CSP (id, h) | 32 | 0.0 |
| w_j | 2048 | 0.0 |
| offline user->helpers (all ell) | 43222579680 | 43222.6 |
| online CSP->helpers (all ell) | 43088901120 | 43088.9 |
| online helpers->CSP (all ell) | 20480 | 0.0 |
| baseline user-decrypt CSP->user | 1485312 | 1.5 |
| baseline threshold-decrypt CSP->helpers (all ell) | 14853120 | 14.9 |
| baseline threshold-decrypt helpers->CSP (all ell) | 5120 | 0.0 |

Estimated online latency of one test at 1000 Mbit/s (helpers in parallel): 349.05 s.

Correctness checks: Dec correct (fresh) 5/5; Dec correct (Add) 5/5; Dec correct (Mul, mu_1 in {0,1}) 5/5; Dec correct (MulConst) 5/5; Test outcome for t = mu 5/5; Test outcome for t = mu + 1 5/5.

