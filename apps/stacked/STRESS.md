# Stress test for the rare failure on a GPU

This branch is `stacked-engine` at `344496dc4` plus tools. The GPU kernels are the same as there, so failure rates can be
compared. The engine itself differs only in what happens around an error: host work space of the eigen-solver lives until
the solver is done also if a later launch throws, wave-functions are not taken for orthonormal after an error, and the failed
bands of a crystal are repeated once.

The failure: 256 crystals at once, 72 host threads, about 1400 band problems in the largest stack. `test01-136` stopped with
"failed to diagonalize the Hamiltonian matrix (k-point 0.5 0.5 0.5, spin 0)". The same list passed with 18 threads.

## Run it

Build `sirius.stream` as before, then on one module with all 72 cores:

    apps/stacked/gh200_stress.sh stress.log

It takes about 3 minutes (`STRESS_SECONDS`), compiles the test of the kernels itself and needs no arguments. `--help` lists
the settings, for example `GH200_CXX` for the host compiler of nvcc and `SIRIUS_STREAM` for the path of the program.

## Read it

- An error text now names the solver, the size, the batch, the stack, its info, and whether the matrix contained infinite
  numbers or NaNs when it arrived. These are the two cases that the old text did not separate.
- A failed matrix is solved again alone, in its stack and on the host, and it is saved in the folder `stress.matrices`.
  `test_stacked_backend --matrix=FILE` repeats it.
- `REPEATED after an error: N crystals`: the bands of these crystals failed once and were repeated alone. **Count them as
  failures.** The repeat hides the error in the result of the crystal; `"repeated"` in the output has the first reason.
- `EIGEN-SOLVER: N matrices were repeated one by one`: the batched solver failed and the solver for one matrix took over.

## Switches

- `SIRIUS_STACKED_CHECK=1` fills memory with NaN when it is released. More failures with it point to memory which is read
  after it was released or before it was written.
- `SIRIUS_STACKED_EIG=single|batched|jacobi` chooses the eigen-solver.
- `SIRIUS_STACKED_FFT=cufft` and `SIRIUS_STACKED_GEMM=cublas` replace our kernels by the libraries.
- `CUDA_LAUNCH_BLOCKING=1` and other values of `STRESS_THREADS` change the timing.

## What is known

With a stand-in for CUDA on the CPU, which delays queued work at random, fills released memory with NaN and checks that
host memory does not change before it is copied, about 6500 solutions in random stacks of up to 280 crystals were
identical bit by bit to each crystal alone. The stand-in does not run cuSOLVER and has not the timing of a GPU.
Nothing of this branch has run on a GPU yet, only the code it starts from.
