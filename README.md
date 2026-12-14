# FHECET: Fully Homomorphic Encryption with Constant Equality Test

This repository contains the programs and the raw results of the experiments in the paper

> **Fully Homomorphic Encryption with Constant Equality Test: A Collaborative Approach**
> (submitted to *Applied Sciences*)

The programs are research prototypes in Python. They implement the construction of Section 4 of the paper, simulate the user, the CSP and the helpers one after another on one computer, and run the experiments of Section 6.

## Contents

| Path | Description |
|---|---|
| `src/fhecet_bench.py` | CPU implementation (NumPy) with a self-test and the timing and error-rate experiments of Sections 6.4 and 6.5 |
| `src/fhecet_bench_gpu.py` | GPU implementation (PyTorch) for the two configurations at 128-bit LWE security of Section 6.6 |
| `src/lwe_coresvp_estimate.py` | Core-SVP estimate of the primal attack on LWE (Sections 6.2 and 6.6) |
| `src/make_tables.py` | Writes the rows of Tables 2 to 5 from the results of a CPU run |
| `src/run_cpu.sh` | Runs all CPU experiments for n = 64 to 512 |
| `src/run_gpu.sh` | Runs all GPU experiments |
| `results/cpu_20261128/` | Output of `run_cpu.sh` (Tables 2 to 5 and the false-positive check of Section 6.5) |
| `results/cpu_n1400/` | CPU timing for n = 1400 and q = 2^32 (first column of Table 9) |
| `results/gpu_20261212/` | Output of `run_gpu.sh` (Tables 6 to 9). `summary_1212.md` collects the values of these tables, and `logs/` holds the console output of every step |

`fhecet_bench_gpu.py` imports `fhecet_bench.py`, which is the reference of its self-test, and `lwe_coresvp_estimate.py`, so the three files must stay in the same folder.

The measurements are in the CSV files. The JSON files record the parameters and the software and hardware environment of each run.

## Requirements

- CPU programs: Python 3 with NumPy; `make_tables.py` also needs pandas.
- GPU program: in addition, PyTorch with CUDA and an NVIDIA GPU. The large matrix products are split into 8-bit digits and computed exactly on the integer tensor cores (`torch._int_mm`); if no exact configuration is found, or with `--gemm fp32`, they are computed exactly in float32 instead.

The results were obtained on a server with two Intel Xeon Gold 6326 processors at 2.90 GHz (64 hardware threads in total), 188.5 GiB of memory and an NVIDIA RTX A6000 GPU with 48 GB of memory, running Linux 6.8, with

- CPU experiments: Python 3.12.3, NumPy 1.26.4 and OpenBLAS 0.3.26;
- GPU experiments: Python 3.12.3, NumPy 2.5.5 and PyTorch 2.15.0 with CUDA 13.2.

## Running the experiments

Run the commands in the folder `src`:

```bash
cd src
python3 fhecet_bench.py selftest            # checks every algorithm on small parameters
bash run_cpu.sh                             # CPU experiments, written to src/results/<date_time>/
python3 make_tables.py results/<date_time>  # rows of Tables 2 to 5, written to tables_body.tex
bash run_gpu.sh                             # GPU experiments, written to src/results_1212/
```

`QUICK=1 bash run_cpu.sh` runs a short version of the CPU experiments to check the installation. `run_gpu.sh` starts with the GPU self-test (`python3 fhecet_bench_gpu.py selftest`), which compares every GPU operation bit by bit with the CPU program, and stops if it fails. On the hardware above, `run_cpu.sh` took about 3 hours 20 minutes and `run_gpu.sh` about 3 hours 50 minutes. `python3 fhecet_bench.py --help` and `python3 fhecet_bench_gpu.py --help` list all sub-commands and options.

`python3 make_tables.py ../results/cpu_20261128` reproduces the rows of Tables 2 to 5 of the paper. The CPU timing for n = 1400 in `results/cpu_n1400` was produced with

```bash
python3 fhecet_bench.py timing --n 1400 --logq 32 --repeat 5 --warmup 1 --out results_n1400 --tag n1400
```

## Notes

- The programs are for experiments only: they use the pseudorandom generators of NumPy and PyTorch, which are not cryptographic, and make no attempt to resist side channels.
- The parameter sets with n ≤ 512 do not reach 128-bit security; they show how the costs scale with n and q (Section 6.2). Section 6.6 reports two configurations at 128-bit LWE security.
- The running times are those of research prototypes. As discussed in Section 7 of the paper, an optimized implementation would reduce the computation but not the communication.
- Section, remark and theorem numbers in the programs and in their output refer to the manuscript at the time of the experiments and may differ from those of the published paper.
- When the results were produced, `run_cpu.sh` was named `run_all.sh` and `run_gpu.sh` was named `run_1212.sh`; the latter name appears in `results/gpu_20261212/logs/status.txt`.
