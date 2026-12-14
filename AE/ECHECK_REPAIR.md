# ECCheck coding repair

The submission-based working tree selectively includes the correctness fixes
from `e6ac219e` for ECCheck save, SW and HW1. Fabric transport and CPU-profiler
integration are not part of this port. HW2 was not evaluated by this repair.

- Use logical four-rig groups (`k=2`) on both native constructors.
- Generate actual RS parity rows and initialize ISA-L scalar tables with the
  exact `k=1, rows=1` shape used by worker calls, including GFNI dispatch.
- Decode HW1 with inverse coefficients; keep the failed rig's retained parity
  separate from the recovered data and restore its partner copy on Step6.
- Preserve pooled inputs until all consumers finish, keep persistent receive
  storage out of scratch pools, and publish worker state before notification.
- Order D2H behind the GPU producer stream.

New files carry coding layout `rs2-parity-v3`. Older ECCheck checkpoints are
rejected because their parity may already be wrong; generate a fresh checkpoint.

After compiling `eccheck_native` on Linux, run:

```bash
python3 AE/tests/test_eccheck_hw_recovery.py
```

This is a CPU/TCP correctness test, using global ranks 3/11/19/27 of a
world-size-32 layout and two logical-rig mappings. It independently checks
parity, file round trips, SW, five successive HW1 byte recoveries, unequal
lengths/zero tails, buffer ownership and old-layout rejection. It does not run
a training workload or perform exhaustive GPU-model byte validation.

The Seoul 10B retest is indexed under
`AE/results/seoul-10b-eccheck-fix-20261212/INDEX.md`. All five GPU SW and HW1
cycles completed with successful optimizer updates. CSV uses the shared
`core-pipeline-v1` protocol and contains no setup/allocation/I/O timing columns.
