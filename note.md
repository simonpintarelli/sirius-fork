# Stacked engine on a GH200 node: results

Machine: **starlex** (4 GH200 120GB in one node, 72 cores each), not Daint. Measured on 31 December 2026 and 1 January 2027.

| | commit | log |
|---|---|---|
| first measurement, code not changed | `246f8e94a` (`gh200-first-run`) | `run13.log`, not on this branch |
| last measurement | `6b77c55b1` (`gh200-work`) | `gh200_node.log` |

Same settings in both. Two differences outside of the engine: the first one used the programs of the spack build, the last one a CMake build; the last one had
`CUDA_DEVICE_MAX_CONNECTIONS=8` for MPS.

## Results by the size of the crystals, one GPU

SCF iterations only (no start, forces and stress). "sirius.scf" is its fastest way: 8, 8, 4 and 3 processes with MPS.

| atoms | SCF iterations per GPU-second: first | last | sirius.scf (last) | gain: first | last | SM active: first | last |
|---|---|---|---|---|---|---|---|
| 2-8 | 21.5 | 22.3 | 2.65 | 8.4 | 8.4 | 88% | 95% |
| 9-16 | 8.98 | 9.29 | 1.99 | 4.3 | 4.7 | 88% | 96% |
| 17-23 | 1.16 | 1.21 | 0.40 | 3.2 | 3.0 | 79% | 84% |
| 24-60 | 1.04 | 1.06 | 0.55 | 1.9 | 1.9 | 76% | 79% |

Complete calculations with start, forces and stress, for 8, 8, 6 and 5 SCF iterations:

| atoms | runs per hour: first | last | change | sirius.scf (last) | gain: first | last | SM active: first | last |
|---|---|---|---|---|---|---|---|---|
| 2-8 | 8813 | 9632 | +9% | 501 | 14.8 | 19.2 | 81% | 93% |
| 9-16 | 3844 | 4045 | +5% | 565 | 7.9 | 7.2 | 87% | 95% |
| 17-23 | 587 | 669 | +14% | 168 | 3.9 | 4.0 | 69% | 81% |
| 24-60 | 612 | 739 | +21% | 291 | 2.1 | 2.5 | 64% | 79% |

- Errors of the script for the engine: 2 to 13%; sirius.scf alone changed by up to 19% between the two measurements (17-23 atoms: 10% faster per SCF iteration), which changes the gains too.
  Compare the columns of the engine.
- Three small crystals up to convergence: 4921 -> 5132 per hour, 6.5 -> 7.1 times the rate of sirius.scf.
- Old and new engine in turn on one module, complete calculations, two runs of each: GPU-seconds for each crystal -7% at 2-8 atoms, -6% at 17-23, -15% at 24-60. This is the
  better measure of the changes. 9-16 atoms: only one by one: change 1 below -5% (complete), changes 2 and 3 together -2% (SCF iterations only).

## What was changed on `gh200-work`

1. **Forces and stress: the sum over bands is done on the device.** It was 57% of the host CPU time of complete calculations at 24-60 atoms (perf). Forces and stress take 1.1 instead of 9.7 s
   for each crystal there. Same formula. If the device has no memory for it, the host does it as before.
2. **Default `SIRIUS_STACKED_GEMM_TILE=mixed64x64`:** tensor cores for products with A^H, the ordinary kernel for all others. Products with A^H take half to two thirds of the time. For all
   products (`tensor64x64`) small crystals got 2 to 4% slower, with this choice no size does.
3. **Default `SIRIUS_STACKED_PRIORITY=1`:** the eigen-solver takes 15 to 20% less time above 16 atoms, the large kernels of the other stack get slower by nearly as much. With 2. together: -3% at 24-60
   atoms, -5% at 17-23 (SCF iterations). The part of the priority alone is within the error: 5.57 against 5.88 GPU-s in the first measurement, 4.87 against 4.82 (without it) in the last one.
4. Small: no `pow(x, 2)` in the kinetic stress; `gh200_stress.sh` does not stop any more if a crystal needs another number of SCF steps.

The algorithm (mixing, steps of the solver, tolerances, BFGS) was not changed.

## What did not work or brings nothing

| tried | result |
|---|---|
| own eigen-solver (`device-eig`, `SIRIUS_STACKED_EIG=own`) | tests pass; 1.5 times slower at 17-60 atoms, 7% slower at 9-16: not merged |
| small eigen-value problems on idle host cores | up to n = 512: 1.3 times slower at 24-60 atoms, no change at 9-16. A call has few matrices and waits for the largest one |
| no merging of batches, one stack | 7-8% and about 10% slower at 24-60 atoms: merging and two stacks stay |
| three stacks | no gain beyond the error at 17-60 atoms, one run each |
| open stack | no gain at 2-60 atoms within the error, slower at 17-23 in lists of 24 crystals; only the long list of light crystals gets faster. Not the default |
| `--min_stack`, fewer streams for products, more device memory | no gain |
| one host thread for each crystal (`--omp_threads=1`) at 24-60 atoms | complete: 60% slower before change 1, 8% after it |

**Why 24-60 atoms still gain least:** without forces and stress the device threads are busy 90 to 97% of the time, so the host is not the limit. About half of the device time is the eigen-solver: cuSOLVER makes very many launches of a few
microseconds, and only 2 to 3 large matrices come together in a batch. In a profile, 68% of the time exactly one kernel ran. A faster eigen-solver for few matrices with n = 300 to 1000 is what is left.

## Checks

- Energies, forces and stress agree with sirius.scf in all comparisons of both measurements by size (largest: 2e-8 Ha, 3e-9 Ha/bohr after the same iterations; 3e-10 Ha, 5e-8 Ha/bohr at convergence).
- Known exception, in both measurements: a few relaxations of LiF (3 of 16384 in the last one, open against normal stacks) stop in another basis set of plane waves, 4.9e-4 Ha away.
  sirius.scf confirms both ends at their final cells to 2e-8 Ha.
- `test_stacked_backend --backend=cuda`, 17 tests on the stand-in for CUDA, `gh200_stress.sh` (10944 results), `check_stream.py` accuracy (12 inputs), relax (3) and mixed: pass.
  test09 has no reference (sirius.scf does not converge), test32 needs pugixml, which this build does not have.

Exit code 1 of the last measurement, three reasons, none is a wrong result of the engine:

- `gh200_first_run.sh`: "heevd, mixed sizes, eigen-values / n" 1.5e-13, limit 1e-13, as in the first measurement. The reference solver of the test without SIRIUS is not accurate enough; with LAPACK
  the same test gives 3e-15. Not fixed: because of it this script skips its runs of sirius.stream.
- 16 processes of sirius.scf on one GPU stop with "SpFFT: GPU error". Repeated side by side: only with `CUDA_DEVICE_MAX_CONNECTIONS=8` (2 of 2 runs), not with 2 or without it. Do not set it for so
  many processes.
- Therefore the comparison of the whole node had no results of sirius.scf.

## Open

- **Normal band solver of SIRIUS** (`sirius::diagonalize`, not the engine): started from nearly converged wave-functions with a very small tolerance it can end with wrong energies and say "converged":
  1.7e-8 Ha at 1e-10, and in one case on the host 1.2 Ha for the last but one band at 1e-12 (verification/test01 in `test_stacked_bands`, fails in `246f8e94a` too). The stacked engine is right to 6e-11 there.
- At 17-23 atoms the lists of 24 to 28 crystals have a long tail, which is in the numbers above. Nothing was changed for it.
- `clang-format` was not available: new code was formatted by hand.
- The heading "private cells" in the GPU table of `gh200_node.log` is only a label of the script: no such cells were used, all crystals are those of `apps/stacked/larger_cells`.
