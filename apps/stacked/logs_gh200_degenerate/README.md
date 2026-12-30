Logs of the search for "failed to diagonalize the Hamiltonian matrix" on one node with 4 GH200, CUDA 13.4.1, gcc 14.4.0.
All runs of the stream: 72 host threads, one GPU each, lists made as in `gh200_first_run.sh`.

| code | crystals per run | runs with a failure | failed crystals |
|---|---|---|---|
| before | 256 | 0 of 37 | 0 |
| before | 1024 | 3 of 16 | 4 |
| before, with prints (`diag1024`) | 1024 | 1 of 2 | 1 |
| fixed, with prints (`after1024-diag`) | 1024 | 0 of 16 | 0 |
| fixed | 1024 | 0 of 24 | 0 |

- `rejected_before.txt`: what the check of `heevd()` refused before the fix. Pass 1 is the second attempt; `DIAG FAIL` is the failed crystal.
- `m1_n64_lda80.bin`: the matrix of that crystal (complex double, column major, 80 rows, 64 columns, upper triangle counts).
  `solve_dumped.cpp`, `.txt`: both solvers of cuSOLVER return two degenerate values in the wrong order by 2.2e-16, info = 0,
  residual and orthogonality are good.
- `degenerate_stress.cpp`, `.txt`: how often this happens for matrices with degenerate levels.
- `first_run_before.log`, `first_run_after.log`: `gh200_first_run.sh`, complete.
- Not solved: `XsyevBatched` returns info > 0 for a few extended matrices (n = 34 in 48, n = 68 in 80); `Xsyevd` does it too for
  the extended matrix, but not for the original one, so the second attempt helps. A matrix whose size is not extended was never
  seen with info > 0.
