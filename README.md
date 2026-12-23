# Benchmarking MTK against CasADi for kite modelling

## Input

https://github.com/1-Bart-1/symawe-casadi/pull/8

## Goal

Create a small MWE that highlights the performance difference (or at least one aspect of it).

The PR compares a CasADi model compiled to C against SymbolicAWEModels.jl on a kite model. Its own
small example, a chain of point masses, compares CasADi against a hand-written Julia kernel and not
against ModelingToolkit (MTK). This repo adds the MTK version of that chain, so that all three can be
compared on the same system.

## The test problem

A chain of N point masses hangs from a fixed anchor and is released level. Spring k joins mass k-1 to
mass k, so there are N springs and 6N states. Every mass is 0.1 kg and every spring has rest length 1 m,
stiffness 1e4 N/m and damping 50 Ns/m. The chain is flown for 5 s with absolute and relative tolerance
1e-6, starting with a step of 1e-4 s. Each mass only interacts with its neighbours, so the Jacobian is
sparse and banded.

| variant | what it is |
|---|---|
| `casadi` | the PR's `chain.py`, unchanged: CasADi compiled to C, with the PR's own Rodas5P and block LU (the package compiles only the kernels in use, see [vendor/README.md](vendor/README.md)) |
| `julia_kernel` | the PR's `chain.jl`, unchanged: a hand-written kernel, ForwardDiff, KLU and the same Rodas5P |
| `julia_kernel_block` | the same, with the block LU in place of KLU and the states read without bounds checks (`bin/bench.py` changes a copy; see [Block LU](#block-lu)) |
| `julia_kernel_fbdf`, `julia_kernel_fbdf_block` | `julia_kernel/chain_julia_kernel.jl`: the same kernel, Jacobian and state reading, with FBDF from OrdinaryDiffEq in place of its own Rodas5P, with KLU or the block LU (see [Julia kernel with FBDF](#julia-kernel-with-fbdf)) |
| `mtk_rodas5p` | `mtk/chain_mtk.jl`: ModelingToolkit 11.48.0, `mtkcompile`, sparse analytic Jacobian, Rodas5P and KLU from OrdinaryDiffEq |
| `mtk_fbdf` | the same MTK model solved with FBDF (the solver SymbolicAWEModels.jl uses) and KLU |
| `casadi_jl_rodas5p`, `casadi_jl_fbdf` | `casadi_jl/chain_julia_casadi.jl`: the link kernel of `chain.py` in CasADi's native Julia bindings ([CasADiNative.jl](https://github.com/casadi/CasADiNative.jl) 0.2.0, CasADi 3.8.2, no Python), mapped over the links and compiled to C; Rodas5P or FBDF and KLU from OrdinaryDiffEq, as for MTK. Julia 1.13.5 (see [CasADi from Julia](#casadi-from-julia)) |
| `casadi_jl_rodas5p_block`, `casadi_jl_fbdf_block` | the same, with a block LU written in Julia in place of KLU (see [Block LU](#block-lu)) |
| `mtk_rodas5p_block`, `mtk_fbdf_block` | the MTK model with the same block LU in place of KLU |
| `mtk_fbdf_fd` | the MTK model without a generated Jacobian (`jac = false`): FBDF computes it by sparse finite differences on MTK's sparsity pattern, with KLU (see [MTK without a generated Jacobian](#mtk-without-a-generated-jacobian)) |
| `mtk_fbdf_fd_block` | the same, with the block LU in place of KLU |
| `mtk_array`, `mtk_array_klu` | a hand-written Julia kernel inside an MTK wrapper, its sparse Jacobian from ForwardDiff, as a DAE with `DNordsieckBDF`, and block LU or KLU (see [Array kernel in an MTK wrapper](#array-kernel-in-an-mtk-wrapper)); not comparable with the other `mtk_*` rows |

All runs use one core and one thread, and each run is a separate process.

CasADi from Julia runs on Julia 1.13.5, since CasADiNative.jl does not support 1.14 yet. The other
Julia variants run on Julia 1.14 (the `1.14+opt` juliaup channel; 1.14.0-rc1 for the three-round
sweep of the main results, 1.14.0-beta2 for the earlier one-round sweeps), with the manifests
resolved on 1.13.5. They were first run on 1.13.5 as well ([docs/results.md](docs/results.md));
on 1.14.0-beta2 ([docs/julia-1.14/](docs/julia-1.14/table.md)) the steady state is the same (for example
104 against 102 µs per step for MTK with FBDF at N = 320, with the same steps), the Julia kernel
compiles slightly faster (1.7–3.1 against 2.3–3.1 s) and MTK with the generated Jacobian about
1.8 times faster (87 against 158 s with FBDF at N = 320, code cache off).

### Array kernel in an MTK wrapper

`mtk/chain_mtk_array.jl` (from [PR #1](https://github.com/ufechner7/mtk-casadi-bench/pull/1))
writes the chain as a DAE and solves it with `DNordsieckBDF`:

    julia --project=mtk mtk/chain_mtk_array.jl [masses] [block|klu]

MTK fuses the derivative terms of both array equations into the residual output with
`fuse_broadcasts = true`. The registered Julia acceleration function computes
each link pull independently, then takes adjacent differences in the same result
buffer. Each link's Jacobian comes from ForwardDiff and is
added into a nearest-neighbour pattern built from the chain topology. The tests in
`mtk/test_chain_mtk_array.jl` check the kernel against the same force balance written as
symbolic broadcasts over shifted slices, kept as array equations by `complete`. MTK generates no
Jacobian, so these runs do not measure what the other `mtk_*` variants measure, and their compile time
does not grow with N. `mtk_array` (block LU) is in the plot and the tables of [Results](#results).

`mtk/chain_mtk_link.jl` is a sketch of the same model with the link written once in symbols, as
`chain.py` writes it for CasADi. Symbolics generates the link's pull and its 3×6 Jacobian.
The sketch shares the chain topology and block solver. It retains the original streaming
force loop and default broadcast lowering. See [docs/symbolic-link/](docs/symbolic-link/README.md)
for its first timings and a comparison with CasADi. It is not in `bin/bench` yet.

## Results

The six variants of the plot were run in three rounds, interleaved, N = 5 to 1280 masses
(`bin/bench --fresh`, the default sweep, on 21 December 2026), on Julia 1.14.0-rc1 (CasADi from
Julia on 1.13.5). The plot and the tables below show the medians of the three; the full tables,
with the smallest and largest of the three rounds next to each median, are in
[docs/six-variants/table.md](docs/six-variants/table.md). The `casadi` rows were re-run in three
rounds the same day, after the vendored `symawe_casadi` was changed to compile only the kernels a
model uses, and replace those of the first run. At N = 2560, CasADi and the array kernel are from
one more round, run on 22 December 2026 with the same setup
([docs/six-variants/results-2560.csv](docs/six-variants/results-2560.csv)); the other variants
there are from the earlier one-round sweeps. This sweep ran with the 30 s cap on
build and first solve (`COMPILE_TIMEOUT`), so MTK without a generated Jacobian stopped at
N = 1280; its numbers there are from the earlier three-round sweep of the first five variants
([docs/three-rounds/](docs/three-rounds/table.md), run without that cap), whose flight times
agree with this one within 2 % for the other variants. The numbers in
[What it shows](#what-it-shows) are from that earlier sweep. The rows for N = 2560 and the sections
further down (MTK without a generated Jacobian, ...; not Block LU, which has a three-round sweep
of its own, and Julia kernel with FBDF up to N = 1280, which uses it)
are from earlier sweeps of one round each on Julia 1.14.0-beta2 and 1.13.5, N = 5 to 1280 and 2560 for the first five variants
([docs/results.md](docs/results.md) on Julia 1.13.5, [docs/julia-1.14/](docs/julia-1.14/table.md),
and [docs/plot.png](docs/plot.png) up to N = 2560); their flight times for the same variant and N
differ from the medians by 0–4 %, and by 7 % for the Julia kernel with the block LU at N = 20.

![Time per step, flight time and compile cost against N](docs/six-variants/plot.png)

The plot shows six variants: the PR's CasADi, the Julia kernel with the block LU (on Julia 1.14,
see [Block LU](#block-lu)), the same kernel with FBDF and the block LU (on Julia 1.14, see
[Julia kernel with FBDF](#julia-kernel-with-fbdf)), CasADi from Julia with FBDF and the block LU (on Julia 1.13.5, see
[CasADi from Julia](#casadi-from-julia)), and MTK with FBDF without a generated Jacobian and
with the block LU (`mtk_fbdf_fd_block` on Julia 1.14, the fastest MTK variant, and with
`mtk_fbdf_fd` the only ones that run at every N, see
[MTK without a generated Jacobian](#mtk-without-a-generated-jacobian)), and the array kernel in an
MTK wrapper with `DNordsieckBDF` and the block LU (`mtk_array` on Julia 1.14, see
[Array kernel in an MTK wrapper](#array-kernel-in-an-mtk-wrapper)). All other variants are in the
tables of [docs/julia-1.14/](docs/julia-1.14/table.md). The tables below have the same six
variants and the same numbers as the plot, so they mix Julia versions the same way: the Julia kernel and
MTK are from Julia 1.14, the rest from Julia 1.13.5. The MTK variants with a generated Jacobian
(Rodas5P and FBDF), CasADi from Julia with KLU and the other block-LU variants are in
[docs/julia-1.14/](docs/julia-1.14/table.md) and in [Block LU](#block-lu), as is the Julia kernel with
KLU; MTK without a generated Jacobian with KLU is in
[MTK without a generated Jacobian](#mtk-without-a-generated-jacobian).

All variants that use OrdinaryDiffEq (MTK and CasADi from Julia) run with a workaround for
[LinearSolve.jl#1596](https://github.com/SciML/LinearSolve.jl/issues/1596) (see
[LinearSolve workaround](#linearsolve-workaround)). All their runs were repeated with it,
except MTK at N = 1280: those runs hit the 30 minute cap while compiling, which the workaround does
not change, so their timeout rows are from the earlier sweep. MTK with FBDF at N = 1280 was run once
more on Julia 1.14 with the workaround, and it still timed out.

Julia 1.14 keeps the machine code it compiles in a cache on disk, shared by all sessions
(`~/.julia/cache/v1.14/objcache-lmdb1`), so a run that repeats an earlier one loads its code
instead of compiling it. `bin/bench.py` treats it as CasADi's kernel cache: round 1 runs with an
empty cache, the later rounds share one per variant (`output/results/cache/julia/<variant>`), the
`cache` column says which, and the compile tables count the runs with an empty cache only, so the
compile costs are those of a first run. In the three-round sweep that is round 1, and round 2 at
N = 5. The earlier one-round sweeps switched the cache off (`JULIA_OBJCACHE=0`, which still does). The Julia kernel and MTK without
a generated Jacobian were re-run that way for all N, and MTK with the generated Jacobian and the
block LU for N = 5 to 320; the MTK runs with the generated Jacobian and KLU on Julia 1.14 were not,
so their compile costs are with the cache on (in [docs/julia-1.14/](docs/julia-1.14/table.md)).

**Flight time** (steps × time per step, in seconds, for one 5 s flight):

| N | states | CasADi [s] | Julia kernel, block LU [s] | Julia kernel, FBDF, block LU [s] | CasADi from Julia, FBDF, block LU [s] | MTK, FBDF, no generated Jacobian, block LU [s] | Array kernel, DNordsieckBDF, block LU [s] |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 20 | 120 | 0.0113 | 0.00977 | 0.00461 | 0.00490 | 0.00451 | 0.00561 |
| 80 | 480 | 0.0412 | 0.0373 | 0.0161 | 0.0171 | 0.0161 | 0.0186 |
| 320 | 1,920 | 0.119 | 0.108 | 0.0577 | 0.0628 | 0.0631 | 0.0602 |
| 1280 | 7,680 | 0.457 | 0.427 | 0.271 | 0.302 | 0.320 | 0.260 |
| 2560 | 15,360 | 0.833 | 0.771 | 0.554 | 0.621 | 0.631 | 0.490 |

From N = 20 on, the three rounds of each flight time lie within 2 % of each other for 17 of the 23
values and within 4.1 % for all but one, the Julia kernel with the block LU at N = 1280 (8.8 %;
see [Caveats](#caveats)).

**Compile cost** (build + first solve, in seconds; with an empty kernel or code cache):

| N | CasADi [s] | Julia kernel, block LU [s] | Julia kernel, FBDF, block LU [s] | CasADi from Julia, FBDF, block LU [s] | MTK, FBDF, no generated Jacobian, block LU [s] | Array kernel, DNordsieckBDF, block LU [s] |
|---:|---:|---:|---:|---:|---:|---:|
| 20 | 0.91 | 2.0 | 2.9 | 4.4 | 5.3 | 2.8 |
| 80 | 0.94 | 2.0 | 2.9 | 4.5 | 6.0 | 2.8 |
| 320 | 1.0 | 2.1 | 3.0 | 4.5 | 9.7 | 3.0 |
| 1280 | 1.4 | 2.4 | 3.2 | 4.8 | 46.7 | 3.6 |
| 2560 | 1.9 | 2.8 | 3.6 | 5.2 | 212 | 4.1 |

CasADi's build is nearly all compiling C: the link kernel, its Jacobian and the PR's driver,
0.9 s. The PR's `symawe_casadi` compiled the 26 kernels of its kite model as well, which none of
the chain uses, and took 7.6–8.1 s (in the first run of this sweep and in
[docs/three-rounds/](docs/three-rounds/table.md); 8.9 s at N = 2560, against 1.9 s now); the vendored copy now
compiles only the kernels a model uses (see [vendor/README.md](vendor/README.md)), with the same
steps and tip. CasADi from Julia compiles only the link kernel too, but takes 1.5 s for its build
and 3 s for its first solve, which compiles the OrdinaryDiffEq code.

**Build + first solve with warm caches** (in seconds; round 3 of the same sweep, when each variant
had run at the same N twice before, so CasADi's kernel cache and Julia 1.14's code cache hold its
code):

| N | CasADi [s] | Julia kernel, block LU [s] | Julia kernel, FBDF, block LU [s] | CasADi from Julia, FBDF, block LU [s] | MTK, FBDF, no generated Jacobian, block LU [s] | Array kernel, DNordsieckBDF, block LU [s] |
|---:|---:|---:|---:|---:|---:|---:|
| 20 | 0.02 | 0.78 | 1.1 | 4.5 (no cache) | 2.1 | 0.94 |
| 80 | 0.05 | 0.80 | 1.1 | 4.5 (no cache) | 2.6 | 0.99 |
| 320 | 0.14 | 0.88 | 1.2 | 4.5 (no cache) | 4.9 | 1.1 |
| 1280 | 0.54 | 1.2 | 1.4 | 4.8 (no cache) | 17.6 | 1.6 |

With a warm cache CasADi's build takes 6–90 ms, and the rest is the first flight itself, which
needs no compiling. The Julia variants gain less: the cache cuts their cost by 2.0–2.7 times,
but they still take 0.8 s or more. CasADi from Julia runs on Julia 1.13, which has no such cache,
so it compiles fully every time. MTK gains only once the same N has run before, since it
generates new code for every N: in round 2 at N = 1280, with only the code of the smaller N
cached, it took 44 s, against 47 s cold and 17.6 s here.

What the compile cost includes: every run is a new process, so it is not a warm Julia session
(and Revise plays no part). The clock starts after the packages are loaded. **Build** is the setup
of the model and the solver: for MTK `mtkcompile` and `ODEProblem`, for CasADi building the
kernels and compiling them to C. **First solve** is the first 5 s flight, which compiles the
solver and model code that this problem needs and that the packages' precompiled images do not
hold. Not included are starting Julia or Python (about 0.1 s and 0.01 s) and loading the
packages (`using` and `import`), which add, measured the same way on one core:

| | MTK | CasADi from Julia | Julia kernel | Julia kernel with FBDF | CasADi (Python) |
|---|---:|---:|---:|---:|---:|
| start and load the packages [s] | 2.5 | 2.7 | 0.6 | 0.8 | 0.1 |

In a session that has already solved the model once, a second solve compiles nothing. After
changing N, the Julia kernel compiles nothing either, since N is only a value at run time, while
MTK generates and compiles new code for the new model.

### What it shows

The flight times above are at the same tolerance (1e-6), not at the same accuracy. At that
tolerance the PR's Rodas5P is 8–21 times more accurate than FBDF from N = 80 on, so the
comparisons below between Rodas5P and FBDF or `DNordsieckBDF` favour the latter. At the same
accuracy CasADi's lead or deficit is different; see [Work-precision](#work-precision).

- **The array kernel in an MTK wrapper is the fastest at N = 1280 and 2560.** With `DNordsieckBDF`
  and the block LU it flies in 0.260 s at N = 1280, against 0.271 s for the Julia kernel with FBDF
  and 0.457 s for the PR's CasADi, and in 0.490 s at N = 2560, against 0.554 and 0.833 s (one
  round each). It takes more steps than FBDF (1624 against 1345) but each is cheaper (160 against
  202 µs at N = 1280). At N = 320 it is 4 % slower than the Julia kernel with FBDF, at N = 20 and 80 16–22 % slower. It compiles in 2.8–3.6 s up to N = 1280 and 4.1 s at N = 2560, nearly flat in
  N, since MTK generates no Jacobian for it (see
  [Array kernel in an MTK wrapper](#array-kernel-in-an-mtk-wrapper)).
- **The Julia kernel with FBDF and the block LU is the fastest from N = 320 on.** The PR's kernel,
  given to OrdinaryDiffEq's FBDF in place of its own Rodas5P, has a flight time 2.0 times lower
  than the PR's CasADi at N = 320, 1.7 times at N = 1280 and 1.5 times at N = 2560 (0.554 against
  0.852 s), and 8–11 % lower than CasADi from Julia with the same solver from N = 80 on, more than
  the spread of the rounds. It compiles in 3–4 s.
  See [Julia kernel with FBDF](#julia-kernel-with-fbdf).
- **With a block LU, the OrdinaryDiffEq solvers are the fastest.** FBDF with the block LU in place
  of KLU has the lowest flight time at every N, with CasADi from Julia and with MTK without a
  generated Jacobian alike: 2.2–2.4 times lower than the PR's CasADi at N = 20, 1.9 times at N = 320,
  1.4–1.5 times at N = 1280 and 1.35–1.37 times at N = 2560 (0.621 and 0.631 against 0.852 s). FBDF takes
  more steps than the PR's Rodas5P (1353 against 536 at N = 2560), but each costs less than a third
  as much (459 against 1590 µs). See [Block LU](#block-lu).
- **The model code is not where most of the time goes.** With the same solver and linear algebra,
  MTK's generated right-hand side and CasADi's compiled kernels cost the same per step (51.5 against
  51.5 µs at N = 320 with FBDF and the block LU; the flight times are equal too, 0.0627 against
  0.0628 s, with overlapping rounds). The Julia kernel's right-hand side is cheaper, which makes
  its step about 9 % cheaper (47.0 µs). The larger differences come from the
  integrator and the linear algebra around them.
- **The Julia kernel, with two changes, beats the PR's CasADi with the same algorithm.** Both run
  the same Rodas5P and take the same steps. The PR's `chain.jl` with KLU is about 1.6 times slower
  than the PR's CasADi at every N. With the block LU and without bounds checks when the right-hand
  side reads the states, it is 8–12 % faster from N = 20 on (0.108 against 0.117 s at N = 320, 0.771 against 0.852 s
  at N = 2560). See [Block LU](#block-lu).
- **With KLU, the OrdinaryDiffEq solvers are level with or slower than the PR's CasADi:** MTK with
  FBDF 0.124 against 0.117 s at N = 320, CasADi from Julia with FBDF 0.592 against 0.457 s at
  N = 1280. Part of that was LinearSolve dropping the stored zeros of the matrix, which cost
  22–39 % per step and is switched off here (see [LinearSolve workaround](#linearsolve-workaround)).
  With KLU, FBDF is faster than Rodas5P on MTK (by 1.7 times at N = 320): its steps are cheaper
  (102 against 335 µs) though it takes more of them (1216 against 629).
- **Compile cost is the largest difference, and it is MTK's.** CasADi costs 0.9–1.4 s once it
  compiles only the kernels in use (8–9 s with all the PR's kernels), CasADi from Julia 4–5 s and
  the Julia kernel 2–3 s, all nearly flat in N. MTK grows faster than
  N. With the generated Jacobian it took 16 s at N = 20 and 164 s at N = 320 on Julia 1.13.5
  (86–90 s at N = 320 on Julia 1.14), and more than the 30 minute cap at N = 1280 on both, nearly all of it compiling the Jacobian in the first
  solve; reported as [ModelingToolkit.jl#5581](https://github.com/SciML/ModelingToolkit.jl/issues/5581).
  Without it, with finite differences, MTK runs at every N, but compiles in 9 s at N = 320, 47 s
  at N = 1280 and 200 s at N = 2560 (Julia 1.14), more than CasADi from N = 320 on (see
  [MTK without a generated Jacobian](#mtk-without-a-generated-jacobian)).
- **Julia 1.14 caches compiled code on disk.** A run that repeats an earlier one loads its code
  and compiles several times faster (MTK without a generated Jacobian, with the block LU, at
  N = 1280: 18 s in round 3, when the same N had run before, against 47 s in round 1, and 44 s in
  round 2, whose cache held only the code for the smaller N; with the generated Jacobian and KLU at
  N = 320: 21–24 s against 87 s). All compile costs here are with an empty cache or the cache off,
  except those of the Julia 1.14 MTK runs with the generated Jacobian and KLU in
  [docs/julia-1.14/](docs/julia-1.14/table.md).
- **Missing numbers:** MTK with the generated Jacobian has no steady-state numbers at N = 1280 and
  above, because those runs timed out while compiling.

### Work-precision

The tolerance is not the accuracy: at the same tolerance, solvers of different order and step
control reach different errors. So each variant was flown at the tolerances 1e-2 to 1e-9 (in steps
of about half a decade; at N = 80 also 3e-10 and 1e-10), and its flight time plotted against the
error it reached:

![Work-precision: flight time against the largest position error at t = 5 s, N = 20 to 2560](docs/work-precision/work_precision.png)

The error is the largest difference of any position coordinate of any mass at t = 5 s from a
reference: Rodas5P from OrdinaryDiffEq with the Julia kernel at tolerance 1e-12 (it agrees with
FBDF at 1e-11 to about 4e-9 m at the tip at N = 20). Not the tip alone: a wave along the chain
travels about 1580 masses in 5 s (1 m × √(k/m) = 316 m/s), so from N = 320 on the tip is still in
free fall at t = 5 s, which every solver gets nearly exact. Four variants were flown, those of the
main plot without `julia_kernel_block` (the same Rodas5P and steps as `casadi`) and
`mtk_fbdf_fd_block` (the same FBDF and steps as `julia_kernel_fbdf_block`). Each flight time is
steps × time per step, the fastest of 3 flights after the first (20 in the main sweep), one run
per point, on Julia 1.14.0-rc1 (CasADi from Julia on 1.13.5).

Largest position error at tolerance 1e-6, and flight time [s] at the same error, interpolated
log-log between the two runs around it (all of it in
[docs/work-precision/](docs/work-precision/work_precision.md)):

| N | error at tol 1e-6: CasADi / Julia kernel, FBDF / Array kernel, DNordsieckBDF [m] | error | CasADi | Julia kernel, FBDF, block LU | CasADi from Julia, FBDF, block LU | Array kernel, DNordsieckBDF, block LU |
|---:|---|---:|---:|---:|---:|---:|
| 20 | 5.6e-5 / 5.7e-5 / 6.2e-4 | 1e-3 | 0.0068 | 0.0039 | 0.0039 | 0.0048 |
| | | 1e-6 | 0.0258 | 0.0084 | 0.0097 | 0.0093 |
| 80 | 1.7e-4 / 1.4e-3 / 2.5e-3 | 1e-3 | 0.0288 | 0.0173 | 0.0184 | 0.0261 |
| | | 1e-6 | 0.122 | 0.0716 | 0.078 | 0.0761 |
| 320 | 1.3e-5 / 1.2e-4 / 1.2e-4 | 1e-3 | 0.0458 | 0.0385 | 0.0401 | 0.0675 |
| | | 1e-6 | 0.223 | 0.181 | 0.200 | 0.135 |
| 1280 | 7.7e-6 / 1.6e-4 / 9.8e-5 | 1e-3 | 0.190 | 0.181 | 0.193 | 0.213 |
| | | 1e-6 | 0.766 | 0.831 | 0.904 | 0.542 |
| 2560 | 1.1e-5 / 1.9e-4 / 2.1e-4 | 1e-3 | 0.387 | 0.369 | 0.400 | 0.437 |
| | | 1e-4 | 0.537 | 0.861 | 0.702 | 0.548 |
| | | 1e-6 | 1.56 | 1.87 | 1.85 | 1.19 |

- **At tolerance 1e-6 the PR's Rodas5P is the most accurate.** From N = 80 on its error is 8–21
  times smaller than FBDF's (7.7e-6 against 1.6e-4 m at N = 1280); at N = 20 they are equal. The
  main tables compare the variants at that tolerance, which favours FBDF and `DNordsieckBDF`.
- **For the small chains, FBDF stays faster at the same error.** At N = 20 the Julia kernel with
  FBDF is 1.7–3.1 times faster than the PR's CasADi for errors of 1e-3 to 1e-6, at N = 80 1.7–1.9
  times.
- **From N = 320 on, the difference mostly goes away.** At an error of 1e-3 the PR's CasADi and
  the FBDF variants are within 20 % of each other (0.387 against 0.369 s at N = 2560). At N = 1280
  and 2560 CasADi is the fastest at the loosest errors (1e-2) and, at N = 2560, between 1e-4 and
  1e-6 faster than FBDF by 1.2–1.6 times. The main table's 1.5 times in favour of FBDF at N = 2560
  is the difference in accuracy, not in speed.
- **`DNordsieckBDF` gains most at tight errors.** Its error at tolerance 1e-6 is like FBDF's from
  N = 320 on (10 times larger than FBDF's at N = 20), but its cost grows least as the error
  shrinks: at an error of 1e-6 it is the fastest from N = 320 on, 1.3–1.65 times faster than the
  PR's CasADi (1.19 against 1.56 s at N = 2560).
- **The points are noisy at loose tolerances.** There the step counts do not fall steadily as
  the tolerance grows (rejected steps, and the starting step of 1e-4 s), so a looser tolerance
  can take longer; the curves are not monotonic above an error of about 1e-3. Each point is one
  run; the spread of the main sweep's rounds (2–4 %) applies to the time per step, not to this.

To run it (about 35 minutes; the positions of each run go to `output/work-precision/states/`):

```bash
.venv/bin/python scripts/work_precision.py run    # N = 20 80 320 1280 2560, tolerances 1e-2 to 1e-9
N=80 TOLS="3e-10 1e-10" .venv/bin/python scripts/work_precision.py run   # the tightest at N = 80
.venv/bin/python scripts/work_precision.py plot   # output/work-precision/work_precision.png, .md, errors.csv
```

### LinearSolve workaround

About 44 % of the stored entries of the solvers' matrix `W = I/(γh) - J` are exactly zero: the
couplings to the y direction, since the chain moves in the x-z plane. LinearSolve 5.21.1 drops
stored zeros by default (`NonstructuralZeros.Auto`), and redoes the KLU symbolic analysis each time
one of them turns nonzero, 330 times in one Rodas5P flight at N = 1280. OrdinaryDiffEq gives no way
to set this option, so `mtk/chain_mtk.jl` and `casadi_jl/chain_julia_casadi.jl` switch it off on
the solver's linear cache after `init` (`LINSOLVE_REDUCTION=auto` keeps the default). The step
counts and solutions are unchanged. Reported upstream:
[LinearSolve.jl#1596](https://github.com/SciML/LinearSolve.jl/issues/1596), with the MTK numbers
in [a comment](https://github.com/SciML/LinearSolve.jl/issues/1596#issuecomment-7871394890).

| time per step [µs] | LinearSolve default | workaround |
|---|---:|---:|
| MTK, Rodas5P, N = 320 | 429 | 335 |
| MTK, FBDF, N = 320 | 142 | 102 |
| CasADi from Julia, Rodas5P, N = 1280 | 2142 | 1318 |
| CasADi from Julia, FBDF, N = 1280 | 584 | 443 |

### CasADi from Julia

`casadi_jl/chain_julia_casadi.jl` writes the same link kernel as `chain.py` with CasADi's native
Julia bindings, without Python. CasADi maps it over the links and generates C for the right-hand
side and the kernel Jacobians, and Julia integrates the result with the same OrdinaryDiffEq solvers
and KLU as the MTK variants. So it has CasADi's model building, but MTK's solver. One round on
Julia 1.13.5 (CasADiNative.jl does not support 1.14 yet), same settings. Its flight times and
compile costs are in the main tables above; the full tables are in
[docs/results.md](docs/results.md).

- **Same steps as MTK:** with Rodas5P the step counts and tips are the same as MTK's at every N
  where MTK finished (for example 629 steps at N = 320). With FBDF they are the same at N = 80 and
  320 and differ by about 1 % at N = 5 and 20 (973 against 960 steps at N = 20).
- **Steady state is level with MTK** (102 against 102 µs per step with FBDF at N = 320, 315
  against 335 with Rodas5P), because most of each step is spent in the solver and KLU, not in the
  model. With KLU it is slower than the PR's CasADi variant, which has its own Rodas5P and block
  LU: 0.59 against 0.46 s of flight time at N = 1280 with FBDF. With the block LU it is faster.
- **Slower with KLU, faster with the right solver and the two fixes.** Both evaluate the same
  CasADi C kernels, so the difference is the integrator and the linear algebra around them. With
  the LinearSolve workaround, the block LU and FBDF, CasADi from Julia has a lower flight time than
  the PR's CasADi at every N: 0.303 against 0.456 s at N = 1280, 0.063 against 0.117 s at
  N = 320 (see [Block LU](#block-lu)). With KLU it is slower: with Rodas5P at N = 1280 they take
  about the same number of steps (564 against 590), but a step costs 1318 against 774 µs. A profile
  of that case puts about 70 % of a step in the linear solve: the KLU solves (40 %; Rodas5P solves 8
  times per step), the refactorization (21 %) and KLU's pivot-growth and scaling checks (about 12 %).
  The CasADi kernels take about 19 %. The PR's `factorization.py` plans the LU once on the pattern,
  as small dense blocks in one array, and `driver.c` factors `I/(γh) - J` by dense block products
  alone, with no pivoting or search, and runs Rodas5P in C without allocating per step. Without the
  [LinearSolve workaround](#linearsolve-workaround) the gap was larger (2142 µs per step), with about
  half of the time in LinearSolve's handling of the stored zeros. With a [block LU](#block-lu) in
  place of KLU the Rodas5P step costs 647 µs, less than in the PR's driver, so with Rodas5P it
  is faster too (0.365 against 0.457 s).
- **Compile cost stays flat:** 4–5 s from N = 20 to N = 1280, of which about 1.5 s is the build
  (CasADi plus the C compiler) and the rest the first solve. MTK on Julia 1.14 is cheaper only at
  N = 20 (2.6 against 3.6 s with FBDF). At N = 1280, where MTK took more than
  30 minutes, it gives the first numbers for the OrdinaryDiffEq solvers.
- **The kernel has to be mapped.** Writing the whole chain as one flat expression instead gives C
  code that grows with N: 2.9 MB and 32 s of compiling at N = 320.

### Block LU

The `*_block` variants replace KLU with a block LU: the factorization in `common/block_factors.jl`
(about 110 lines), wrapped as a LinearSolve algorithm in `common/block_lu.jl` for the MTK and
CasADi-from-Julia scripts, and called directly from the Julia kernel's own Rodas5P in
`julia_kernel_block`. Each point's 6 states form a node, and each link only couples neighbouring
points, so the solvers' matrix is block tridiagonal with dense 6 × 6 blocks. Which stored entry
goes into which block is planned once. Each new matrix is then factored by block Gaussian
elimination along the chain (StaticArrays blocks, one 6 × 6 inverse and three block products per
point), without pivoting between nodes, as the PR's `driver.c` does. Each 6 × 6 block is inverted
by its 3 × 3 blocks, also without pivoting: the positions' block is a multiple of the identity.
The solves reuse the factors until the solver passes a new matrix. They are bound by the chain of
6 × 6 products from node to node, each waiting for the one before, not by the number of
operations. So the factorization also stores each inverse times the block to the next node, which
leaves one product per node on that chain in the back substitution, not two, and each product adds
up the block's columns in a tree, 4 operations deep instead of 6. This makes a solve 25 % faster
(16 against 21 µs at N = 1280) and the FBDF step 8–10 % faster, for every block-LU variant. The MTK script reads where
`mtkcompile` put each point's states, so the block LU needs no change to the model. The table and
the numbers below are the medians of three interleaved rounds on Julia 1.14.0-rc1 (CasADi from
Julia on 1.13.5), with KLU on the same version ([docs/block-lu/](docs/block-lu/table.md), with the
smallest and largest of the rounds). Between the rounds the flight times differ by under 2 % for
37 of the 44 variant and N, and by at most 5.5 % (the Julia kernel with the block LU at N = 80). The table leaves out MTK with the generated Jacobian (`mtk_rodas5p_block`,
`mtk_fbdf_block`): it compiles too slowly to be of use (about 90 s at N = 320, and more than the
30 minute cap at N = 1280; see [What it shows](#what-it-shows)), and its steady state is that of MTK
without it.

Flight time [s], with KLU → with the block LU:

| | N = 20 | N = 80 | N = 320 | N = 1280 |
|---|---:|---:|---:|---:|
| CasADi from Julia, Rodas5P | 0.0208 → 0.0108 | 0.0779 → 0.0392 | 0.198 → 0.0976 | 0.752 → 0.365 |
| CasADi from Julia, FBDF | 0.00924 → 0.00490 | 0.0340 → 0.0172 | 0.123 → 0.0630 | 0.594 → 0.306 |
| MTK, FBDF, no generated Jacobian | 0.00855 → 0.00451 | 0.0326 → 0.0159 | 0.129 → 0.0632 | 0.593 → 0.319 |
| Julia kernel (its own Rodas5P), see below | 0.0171 → 0.00977 | 0.0658 → 0.0382 | 0.187 → 0.109 | 0.718 → 0.418 |
| Julia kernel, FBDF, see [Julia kernel with FBDF](#julia-kernel-with-fbdf) | 0.00854 → 0.00461 | 0.0309 → 0.0159 | 0.118 → 0.0579 | 0.555 → 0.272 |
| CasADi (PR), for comparison | 0.0112 | 0.0409 | 0.118 | 0.453 |

- **Rodas5P:** the same steps and tips as with KLU. With CasADi from Julia a step costs 2.1 times
  less (647 against 1333 µs at N = 1280), less than in the PR's driver (767 µs), so the flight
  time is 0.365 against 0.453 s. The first version of the block LU inverted each 6 × 6 block with
  StaticArrays' `inv`, which pivots (about 200 ns); by its 3 × 3 blocks it takes 25 ns, which cut
  the Rodas5P step from 892 to 671 µs, and the faster solves to 647 µs.
- **FBDF:** a step costs 1.9 times less (229 against 445 µs at N = 1280; 254 µs before the faster
  solves). FBDF factors only when
  it updates its matrix, so it gains less from the faster inverse. It takes slightly different
  steps at small N with the block LU (960 against 973 at N = 20), because its Newton iterations
  see different rounding. Its flight time is 1.5 times lower than the PR's CasADi at N = 1280 and
  1.9 times at N = 320; only the Julia kernel with FBDF, and up to N = 320 MTK with the block LU,
  are as fast or faster.
- **MTK gains as much.** With the block LU, MTK without a generated Jacobian takes about the same
  steps as CasADi from Julia, and a step costs about the same: 51.9 against 51.7 µs with FBDF at
  N = 320, down from 105 µs with KLU (242 against 445 µs at N = 1280). So with this solver too the
  model is not where the time goes. MTK's compile cost does not change (9.4 against 9.1 s at
  N = 320, 48 against 47 s at N = 1280), since it is in compiling the first solve, not in the
  linear solver.
- **Compile cost** of CasADi from Julia is 4.5–5.4 s with the block LU from N = 20 to 1280, against
  3.6–4.9 s with KLU, of which 1.5 s is the build. It stays flat in N.
- **Only for chains.** The block LU relies on the block tridiagonal structure of this test problem
  and on diagonal blocks that dominate, so it needs no pivoting. The PR's planner handles any
  network of nodes. A kite model with a bridle would need that general plan.
- **The Julia kernel, with two changes, is faster than the PR's CasADi.** `julia_kernel_block`
  takes the same steps and reaches the same tips as the PR's `chain.jl`, at 709 against 1217 µs
  per step at N = 1280 (0.418 against 0.718 s of flight time), and 173 against 296 µs at N = 320;
  the PR's CasADi takes 767 and 187 µs. Two changes, made by `bin/bench.py` in a copy, and the
  faster solves of the block LU (741 → 711 µs):
  - **The block LU** in place of KLU: 1234 → 906 µs at N = 1280. The kernel calls KLU directly,
    without LinearSolve, so it never had the cost of the reduction.
  - **No bounds checks when the right-hand side reads the states:** 906 → 741 µs. `point` reads a
    point's three states with an `SVector` of indices, `x[index(i, offset)]`, and that indexing
    keeps its bounds checks even under `@inbounds`; they cost 2/3 of each right-hand side (32
    against 11 µs at N = 1280, 7 per Rodas5P step). Reading the three states one by one
    (`SVector(x[j + 1], x[j + 2], x[j + 3])`), with `@propagate_inbounds` on `point` and
    `inputs` and `@inbounds` on the loop over the links in `rate!`, removes them. `@inbounds`
    alone, or `@inline`, changes nothing. JET's `report_opt` finds no runtime dispatch in the
    per-step functions, with or without the change.

  Most of a step at N = 1280 is now the ForwardDiff Jacobian (about 230 µs, called once per
  step), the 8 solves (170 µs before the faster solves, about 30 µs less since) and the block
  factorization (146 µs).
- **Reported upstream** as a comparison on
  [LinearSolve.jl#1596](https://github.com/SciML/LinearSolve.jl/issues/1596), in
  [a comment](https://github.com/SciML/LinearSolve.jl/issues/1596#issuecomment-7872003301) with
  the µs per step for KLU, KLU without the reduction, and the block LU, and
  [a follow-up](https://github.com/SciML/LinearSolve.jl/issues/1596#issuecomment-7872407461) with
  the numbers for the faster 6 × 6 inverse.

### Julia kernel with FBDF

`julia_kernel/chain_julia_kernel.jl` takes the kernel of the PR's `chain.jl` unchanged (`link`, its
ForwardDiff Jacobian, the wiring and the planning of the sparse pattern), with the states read
without bounds checks as in `julia_kernel_block`, and passes the right-hand side and the Jacobian
to OrdinaryDiffEq through an `ODEFunction` (`jac`, `jac_prototype`), as
`casadi_jl/chain_julia_casadi.jl` does with CasADi's kernels. Its own environment (`julia_kernel/`)
has the same versions as `mtk/`. `julia_kernel_fbdf_block` uses FBDF and the block LU,
`julia_kernel_fbdf` FBDF and KLU (with the [LinearSolve workaround](#linearsolve-workaround)); the
script also takes `rodas5p` and `rodas5p_block`. N = 20 to 1280 are the medians of the three-round
sweep of [Block LU](#block-lu) on Julia 1.14.0-rc1 ([docs/block-lu/](docs/block-lu/table.md));
N = 2560 is one round on Julia 1.14.0-beta2, code cache off.

| N | Julia kernel, FBDF, block LU: steps, µs per step, flight time [s] | CasADi from Julia, FBDF, block LU | CasADi (PR) |
|---:|---|---|---|
| 20 | 960, 4.8, 0.00461 | 960, 5.1, 0.00490 | 888, 12.6, 0.0112 |
| 320 | 1219, 47.5, 0.0579 | 1219, 51.7, 0.0630 | 631, 187, 0.118 |
| 1280 | 1345, 202, 0.272 | 1338, 229, 0.306 | 590, 767, 0.453 |
| 2560 (one round) | 1309, 423, 0.554 | 1353, 459, 0.621 | 536, 1590, 0.852 |

- **The lowest flight time from N = 320 on.** At N = 80 MTK with FBDF and the block LU (without a
  generated Jacobian) is level with it (0.0159 s), and at N = 20 it is 2 % faster (0.00451
  against 0.00461 s, in two of the three rounds).
- **The same steps as CasADi from Julia** up to N = 320; at N = 1280 they differ by 0.5 % (1345
  against 1338) through rounding. MTK, which computes the Jacobian by finite differences, takes
  0–3 % different ones.
- **With KLU it is level with the PR's CasADi at N = 320 and slower above** (0.117 against 0.118 s
  at N = 320, 0.554 against 0.453 s at N = 1280, 1.07 against 0.852 s at N = 2560), but faster
  than CasADi from Julia and MTK with KLU (97 against 101 and 105 µs per step at N = 320, 408
  against 445 µs at N = 1280). The block LU makes its step 1.9–2.0 times cheaper (408 → 202 µs at
  N = 1280, 790 → 423 µs at N = 2560).
- **A step costs 6–12 % less than with CasADi from Julia,** from the right-hand side: 11 against
  16 µs at N = 1280, called 3.6 times per step. (The two run on different Julia versions, 1.14 and
  1.13.5.) The ForwardDiff Jacobian costs 224 µs at N = 1280, but FBDF computes only 23 of them in
  a flight and factors 53 times, so a step is mostly the right-hand side, the solves and the
  integrator's own vector operations. With OrdinaryDiffEq's Rodas5P, which needs the Jacobian every
  step, a step costs 760 µs (one run at N = 1280, not in the sweep), about as much as with the
  kernel's own Rodas5P (709 µs).
- **Compile cost 2.9–3.2 s** from N = 20 to 1280 (3.6 s at N = 2560), flat in N: about 0.9 s more
  than with its own Rodas5P, for compiling
  OrdinaryDiffEq's FBDF for this problem, and 1.5 s less than CasADi from Julia, which also
  generates and compiles C. Loading the packages takes 0.8 s, against 0.6 s.
- **No longer self-contained:** it needs OrdinaryDiffEqBDF and LinearSolve, and the block LU of
  `common/`. The script is 125 lines, against 192 for `chain.jl` with its own Rodas5P.

### Where MTK's compile time goes

The first calls of MTK's generated right-hand side and Jacobian were timed on their own, each N in
a new process, before the first FBDF solve (Julia 1.14, `mtkcompile` and
`ODEProblem(...; jac = true, sparse = true)` as in `mtk/chain_mtk.jl`), with Julia 1.14's code
cache on: N = 80, 320 and 640 had been run before, so their times may be partly loaded from it.
The sizes are those of the generated code as text.

| N | nonzeros of J | RHS code | Jacobian code | first RHS call [s] | first Jacobian call [s] | rest of the first solve [s] |
|---:|---:|---:|---:|---:|---:|---:|
| 20 | 1,164 | 0.17 MB | 1.7 MB | 0.08 | 0.25 | 0.8 |
| 80 | 4,764 | 0.72 MB | 7.0 MB | 0.6 | 1.5 | 0.9 |
| 160 | 9,564 | 1.4 MB | 14 MB | 1.4 | 17.3 | 1.2 |
| 320 | 19,164 | 2.9 MB | 29 MB | 3.2 | 11.1 | 1.0 |
| 640 | 38,364 | 6.0 MB | 58 MB | 6.3 | 35.7 | 1.3 |

- **The Jacobian is the cost.** Its generated code is about 1,500 characters per nonzero, ten
  times the size of the right-hand side at every N (572,000 lines at N = 640). Compiling it takes
  most of the first solve; the rest of the solver compiles in about 1 s at every N. Without it,
  see [MTK without a generated Jacobian](#mtk-without-a-generated-jacobian).
- **The code grows linearly with N, its compile time faster**, and not smoothly: 17 s at N = 160,
  run there for the first time, but 11 s at N = 320, which had been run before. Once compiled, both functions are fast (16 and 99 µs at N = 640).
- **The first run at an N is the slow one: Julia 1.14's code cache.** One MTK FBDF run at N = 640
  took 337 s for its first solve; three later runs took 39–41 s. Without a generated Jacobian, the
  first run at N = 2560 took 182 s and the next two 25 and 20 s, and at N = 2000, run there for
  the first time, 64 s and then 15 s. The first run compiles and stores the code in the cache, the
  later ones load it; with `JULIA_OBJCACHE=0` every run compiles (176–178 s at N = 2560).
- **Not a memory-layout problem.** Per step, MTK costs the same as CasADi from Julia with its own
  state layout (52.2 µs on Julia 1.14 against 52.4 µs on Julia 1.13.5 at N = 320 with FBDF and the
  block LU), so the generated code runs
  well; only compiling it is slow.

### MTK without a generated Jacobian

With `jac = false` (and still `sparse = true`, so MTK passes the sparsity pattern), MTK generates
only the right-hand side, and the solver has to compute the Jacobian itself. FBDF, KLU with the
LinearSolve workaround. The first two rows are one run each on Julia 1.14.0-beta2 with its code
cache on. In the last two, N = 1280 is from the three-round sweep of [Block LU](#block-lu) on Julia
1.14.0-rc1 (build and first solve from round 1, with an empty code cache; µs per step and flight
time the medians), and N = 640 one round on 1.14.0-beta2 with the cache off:

| N = 640 / N = 1280 | build [s] | first solve [s] | µs per step | flight time [s] |
|---|---:|---:|---:|---:|
| generated Jacobian (`jac = true`) | 16.1 / – | 40.1 / > 1800 in total | 221 / – | 0.31 / timeout |
| ForwardDiff, sparse with colouring | 5.5 / 10.2 | 42.8 / 206 | 233 / 456 | 0.32 / 0.61 |
| finite differences (`mtk_fbdf_fd`) | 7.0 / 11.8 | 8.7 / 35.7 | 223 / 445 | 0.32 / 0.59 |
| finite differences, block LU (`mtk_fbdf_fd_block`) | 6.6 / 11.9 | 9.2 / 36.2 | 116 / 242 | 0.16 / 0.32 |

- **Compiling the generated code for dual numbers costs as much as the generated Jacobian.**
  ForwardDiff calls the right-hand side with dual numbers, so its 6 MB of generated code (at
  N = 640) is compiled a second time, for those. With finite differences it is only compiled for
  `Float64`: MTK compiles in 47 s in total at N = 1280 with the cache off, where it took more than
  30 minutes with the generated Jacobian. It still grows faster than N: 9 s at N = 320, 200 s at
  N = 2560, most of it in the first solve (176 s), so compiling the generated right-hand side
  alone becomes the cost. `mtk_fbdf_fd` was run for all N (see
  [docs/julia-1.14/](docs/julia-1.14/table.md)).
- **The steady state hardly changes.** FBDF needs only 20–60 Jacobians per flight, so the way they
  are computed hardly matters: 445 µs per step at N = 1280 (0.593 s of flight time), against
  445 µs for CasADi from Julia with KLU and 767 µs for the PR's CasADi. The tips agree with the
  other variants to about 1e-6, the tolerance.
- **With the block LU, MTK is faster than the PR's CasADi at every N.** In place of KLU, it costs
  242 µs per step at N = 1280 (0.319 s of flight time, against 0.453 s for the PR's CasADi), and
  compiles in 48.2 s, about the same as with KLU (47.4 s). Only CasADi from Julia with FBDF and the
  block LU (0.306 s) and the Julia kernel with FBDF and the block LU (0.272 s) are faster. At N = 2560 the two are close (0.631 and 0.621 s, against 0.852 s).
- **The colouring works.** Each finite-difference Jacobian costs about 19 calls of the
  right-hand side (18 colours plus the base point), at N = 20 as at N = 80, counted with a
  wrapper around the right-hand side. The solver statistics claim 6N + 1 calls per Jacobian
  (181,769 in a flight at N = 1280): OrdinaryDiffEq counts them from `f.sparsity`, which MTK
  leaves at `nothing`, not from the pattern given to `AutoSparse`. So the statistics are wrong;
  the calls are not made. Rodas5P with finite differences was not run: it fails at the first step
  with a `PreparationMismatchError` in the time gradient.

### Code size

Lines of code (without blank and comment lines, counted with `tokei`; docstrings count as code)
of the five variants in the plot. The chain scripts also hold the timing and output of the
benchmark.

| | CasADi | Julia kernel, block LU | Julia kernel, FBDF, block LU | CasADi from Julia, FBDF, block LU | MTK, FBDF, no generated Jacobian, block LU |
|---|---:|---:|---:|---:|---:|
| chain script | 54 | 192 | 125 | 155 | 78 |
| block LU (`common/`) | – | 88 | 107 | 107 | 107 |
| **written for the chain** | **54** | **280** | **232** | **262** | **185** |
| the PR's package it runs through | 1,702 | – | – | – | – |
| code generated at run time | C for one link, fixed size | none | none | C for one link, fixed size | the right-hand side for every link, about 9 KB per mass |

- **The Julia kernel is self-contained.** Its 192 lines include its own Rodas5P and the planning
  of the sparse Jacobian; it only uses ForwardDiff, KLU and StaticArrays. The block LU and the
  change that reads the states without bounds checks are applied by `bin/bench.py` to a copy.
- **The PR's CasADi keeps the script shortest** by putting the work in its package: the parts the
  chain runs through are 1,114 lines of Python (`kernels.py`, `network.py`, `simulate.py`,
  `compiled.py`, `codegen.py`, `elimination.py`, `factorization.py`) and 588 lines of C
  (`driver.c`: its Rodas5P and block LU). Not counted are `components.py` and `vortex.py`, which
  `kernels.py` imports for the kite. Its compiled kernel library is 414 KB, the same at every N.
- **The Julia kernel with FBDF, CasADi from Julia and MTK take their integrators from OrdinaryDiffEq** and their linear solver
  from LinearSolve, with the block LU plugged in as a LinearSolve algorithm.
- **CasADi from Julia uses none of the PR's package.** It loads CasADi through CasADiNative.jl,
  without Python, and does in its 155 lines what the package does for `chain.py`: it writes the
  link kernel as a CasADi function, maps it over the links, generates and compiles the C code,
  and adds the link Jacobians into the sparse Jacobian through index arrays planned once.
- **MTK needs the least code written, but it is the only variant whose generated code grows with
  N:** 0.17 MB at N = 20, 2.9 MB at N = 320 and 6.0 MB at N = 640 for the right-hand side (see
  [Where MTK's compile time goes](#where-mtks-compile-time-goes)). That is why its compile cost
  grows to 212 s at N = 2560, while the other four compile a fixed amount of code.

### Saddle form

The chain is one-dimensional: each mass has two neighbours and the Jacobian is block tridiagonal.
[saddle/](saddle/) is a closer match to a kite's structure: a 2D mesh, the saddle form of
SymbolicAWEModels.jl ([examples/saddle_form.jl](https://github.com/OpenSourceAWE/SymbolicAWEModels.jl/blob/main/examples/saddle_form.jl)),
generated for any grid size g by [saddle/mesh.jl](saddle/mesh.jl). It has g × g corner nodes on a
10 m square and a centre node in each cell, joined to the four corners of its cell by springs. The
boundary corners are fixed on the saddle z = 5 (u + v - 2uv), with u = x/10 and v = y/10, and the
free nodes start flat at z = 2.5 m and relax for 5 s. The parameters are those of the
original: 1 kg per node, springs of unit stiffness 24 N and unit damping 1 Ns, divided by each
spring's rest length l0 (so 24 N / l0 [N/m] and 1 Ns / l0 [Ns/m]), 1 Ns/m of world-frame damping
and no gravity. For g = 4 the mesh is that of `saddle_gridsize4.yaml`. The tolerance is 1e-6, as
for the chain, and the block LU does not apply, so all variants use KLU.

**Rest length.** Set by the environment variable `SADDLE_REST`, for all saddle variants and
`bin/bench`:

- `prestretch` (the default): l0 = 0.98 times each spring's length at the start, a 2 % pre-stretch,
  as in the first version of `saddle_form.jl` (August 2025). With rest lengths close to the
  springs' lengths, our spring law (stiffness 24 N / l0) and that of SymbolicAWEModels.jl before
  its PR #557 (24 N / len, with len the current length) nearly agree: at g = 4, SymbolicAWEModels.jl (FBDF,
  1e-6) gives a maximum and mean displacement of 0.1955 and 0.0732 m, ours 0.1956 and 0.0732 m,
  and the probe node agrees to 1.2e-4 m.
- `example`: l0 = 0.01 m for every spring, as the current `examples/saddle_form.jl`. The springs
  start 180 to 430 times longer than their rest length (g = 3 to 5), so they are stiff (2400 N/m)
  and the problem is stiff. With these rest lengths the two spring laws differ by that factor:
  SymbolicAWEModels.jl gives a mean displacement of 0.516 m at g = 4, ours 0.428 m. Our mesh flown
  with its law gives 0.516 m too, so the difference is the law, not the code. The results below
  up to [the pre-stretch](#saddle-form-with-the-pre-stretch) were measured with these rest
  lengths, before the pre-stretch was the default.

| variant | what it is |
|---|---|
| kernel, KLU | `saddle/saddle_kernel.jl`: a hand-written spring kernel, its Jacobian from ForwardDiff, as `julia_kernel/chain_julia_kernel.jl` |
| kernel, Schur complement | the same, with KLU on the Schur complement of the positions (`saddle/schur_klu.jl`, see below) |
| CasADi from Julia, KLU or Schur complement | `saddle/saddle_casadi.jl`: the spring kernel in CasADiNative.jl, mapped over the springs and compiled to C with its Jacobian, as `casadi_jl/chain_julia_casadi.jl`; Julia 1.13, in the `casadi_jl` project |
| MTK | `saddle/saddle_mtk.jl`: `mtkcompile`, no generated Jacobian: sparse finite differences on MTK's pattern, as `mtk_fbdf_fd` |
| MTK, DAE | the same system as MTK's `DAEProblem` (residual du - f(u)), solved with `DNordsieckBDF` and KLU; the diagonal of ∂F/∂(du) is added to MTK's pattern, which covers ∂F/∂u only |
| CasADi from Julia, YAML mesh | `saddle/saddle_from_yaml.jl`: the same as `saddle/saddle_casadi.jl`, with the mesh read from `saddle/data/saddle_gridsize<g>.yaml` (copied from SymbolicAWEModels.jl; g = 3, 4 and 5 only), run with the option `bench`, which keeps the rest lengths, tolerance and duration of the other saddle rows |
| MTK array, YAML mesh | `saddle/saddle_from_yaml_mtk.jl`: the same files and options as `saddle/saddle_from_yaml.jl`, with the array version of MTK instead of CasADi, as `mtk/chain_mtk_array.jl`: two array equations whose right-hand side is a registered Julia kernel that walks the springs, its Jacobian from ForwardDiff per spring; Julia 1.14, in the `saddle` project |

**The YAML mode.** Without `bench`, `saddle/saddle_from_yaml.jl` flies the model of
SymbolicAWEModels.jl's `examples/saddle_form.jl`, with every value from the files in
[saddle/data/](saddle/data/) (copies of its `data/saddle_form/`): the unit stiffness and damping
divided by the rest length of a spring, as SymbolicAWEModels.jl does since its PR #557 (before,
it divided them by the current length); the air drag of the springs
(`cd_tether`) and their mass (`rho_tether`), half on each end; and `world_frame_damping` as a
damping per unit mass [1/s]. The tolerances (0.01) and `sample_freq` (20 Hz) come from
`settings.yaml`. Like `next_step!` of SymbolicAWEModels.jl, which calls
`step!(integrator, 1/sample_freq, true)`, the solver stops at every sample (`tstops` every
1/`sample_freq`). At g = 4 (FBDF, one run, not pinned to a core; SymbolicAWEModels.jl at
1cdde456 and `saddle_from_yaml_mtk.jl` on Julia 1.14.0-rc1, `saddle_from_yaml.jl` on 1.13.5):

| `prestretch` | | steps | node 5 at t = 5 s [m] | flight of 5 s |
|---|---|---|---|---|
| `false` (rest length 0.01 m) | SymbolicAWEModels.jl | 992, 87 rejected | [1.666468, 1.666468, 1.388717] | 16.6 ms |
| | `saddle_from_yaml.jl` | 929, 65 rejected | [1.666470737, 1.666470737, 1.388716334] | 7.2 ms |
| | `saddle_from_yaml_mtk.jl` | 951, 65 rejected | [1.666468861, 1.666468861, 1.388724568] | 6.1 ms |
| `true` (0.98 times the start length) | SymbolicAWEModels.jl | 100, 0 rejected | [1.72884, 1.72884, 2.32534] | 1.09 ms |
| | `saddle_from_yaml.jl` | 100, 0 rejected | [1.728839664, 1.728839664, 2.32533965] | 0.34 ms |
| | `saddle_from_yaml_mtk.jl` | 100, 0 rejected | [1.728839664, 1.728839664, 2.32533965] | 0.30 ms |

With the rest length of 0.01 m, the springs are stiff (2400 N/m), and so is the problem: the three
take different steps, as the rounding of sums taken in a different order changes the step size
control, but end within 8e-6 m of each other, well within the tolerance of 0.01. With
`prestretch: true` they take the same steps. `saddle_from_yaml_mtk.jl` and `saddle_from_yaml.jl`
agree to all nine digits there, and also with `bench` (g = 3 to 5, FBDF and Rodas5P).
SymbolicAWEModels.jl's time is the best of five flights, each of a freshly built model loaded from
its cache.

MTK with the generated Jacobian is left out: at g = 10 it took 52 s for build and first solve
(6.6 + 45.7 s), against 5.6 s without, for the same time per step.

**With `SADDLE_REST=example`.** One run each with FBDF, by hand (not with `bin/bench`, not
pinned to a core), on Julia 1.14.0-rc1
with the code cache on, and CasADi from Julia on Julia 1.13.5 (no code cache). The kernel's build
and first solve are with its code already in the cache (about 2.9 s at g = 4 with an empty one).

**Time per step** [µs]:

| g | states | springs | kernel, KLU | kernel, Schur | CasADi from Julia, KLU | CasADi from Julia, Schur | MTK |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 4 | 78 | 36 | 3.9 | 3.2 | 4.4 | 3.7 | 3.8 |
| 10 | 870 | 324 | 48.0 | 38.3 | 53.2 | 42.0 | 48.4 |
| 20 | 4,110 | 1,444 | 378 | 271 | 365 | 274 | 379 |
| 40 | 17,790 | 6,084 | 2,395 | 1,526 | 2,707 | 1,737 | 2,650 |

**Flight time** [s] (steps × time per step, for one 5 s flight):

| g | states | kernel, KLU | kernel, Schur | CasADi from Julia, KLU | CasADi from Julia, Schur | MTK |
|---:|---:|---:|---:|---:|---:|---:|
| 4 | 78 | 0.026 | 0.021 | 0.029 | 0.024 | 0.025 |
| 10 | 870 | 0.231 | 0.185 | 0.250 | 0.198 | 0.228 |
| 20 | 4,110 | 1.68 | 1.21 | 1.63 | 1.22 | 1.70 |
| 40 | 17,790 | 9.51 | 6.07 | 10.8 | 6.90 | 10.5 |

**Build + first solve** [s] (KLU / Schur complement):

| g | kernel | CasADi from Julia | MTK |
|---:|---:|---:|---:|
| 4 | 1.1 / 1.2 | 4.4 / 5.0 | 3.1 |
| 10 | 1.3 / 1.4 | 4.6 / 5.1 | 5.6 |
| 20 | 2.7 / 2.4 | 6.0 / 6.2 | 26.6 |
| 40 | 11.0 / 7.6 | 15.3 / 12.1 | 321 (57 + 263) |

All agree on the final positions to 1e-7 m or better and on the step counts to 3 % (3972, 3978,
3976, 3974 and 3971 steps at g = 40). The kernel with KLU is as fast per step as MTK without a
generated Jacobian up to g = 20 and 10 % faster at g = 40; with the Schur complement it is 16–42 %
faster than MTK. CasADi from Julia is within 16 % of the kernel with the same linear solver (and
slightly faster with KLU at g = 20). MTK's compile cost grows with the size of the model, to more
than 5 minutes at g = 40, while the kernel's and CasADi's do not: the kernel's code is the same
for every g, and CasADi's generated C has one copy of the spring kernel, mapped over the springs,
so its build (generating and compiling the C) stays at 2.2–2.3 s; what grows is the first solve.

**Tuning the kernel.** A profile of one flight at g = 20 with KLU on the whole matrix: 64 % of the
time in KLU's triangular solves (about 2.5 per step, 108 µs each), 21 % in the right-hand side,
under 3 % in the 25 factorizations and the one Jacobian of the flight, the rest in FBDF itself.
Two changes:

1. The right-hand side adds each spring's force component by component (36 → 15 µs per call at
   g = 20): indexing with an SVector of indices keeps its bounds checks under `@inbounds`, as in
   the chain's `julia_kernel_block`. This is in both kernel variants.
2. `saddle/schur_klu.jl`, a linear solver for LinearSolve: with the state ordered as all positions,
   then all velocities, the rows of W = M/(γh) - J for the positions are two diagonals (positions
   move at the velocities), so the positions can be eliminated exactly and KLU factors the Schur
   complement S - R P⁻¹ Q, half the size of W with about half its stored entries. Its factors have
   118,326 entries at g = 20 against 200,752 for W, and a solve takes 73 µs against 108.

The time per step still grows faster than the number of states (6.3 times for KLU and 5.6 times
for the Schur complement from g = 20 to 40, for 4.3 times the states): that is the fill-in of a
direct solver on a 2D mesh, where the chain's block LU stays linear in N. It is about as small as
it gets: a nested-dissection ordering (METIS) in place of KLU's AMD shrinks the factors of the
Schur complement by only 6 %, and neither UMFPACK nor CHOLMOD (on its symmetric part) solves
faster than KLU.

### Saddle form with the pre-stretch

With the default `SADDLE_REST=prestretch` (rest lengths 0.98 times the start lengths, see
[Saddle form](#saddle-form)), one round of `bin/bench` on Julia 1.14.0-rc1 (CasADi from Julia on
1.13.5), pinned to one core, with an empty code cache
([docs/saddle-prestretch/](docs/saddle-prestretch/table.md), all ten variants):

![Saddle form with the pre-stretch: time per step, flight time and compile cost against the grid size g](docs/saddle-prestretch/saddle_plot.png)

**Flight time** [s] (steps × time per step, for one 5 s flight):

| g | states | steps FBDF / Rodas5P | kernel, FBDF, KLU | kernel, FBDF, Schur | CasADi, FBDF, KLU | CasADi, FBDF, Schur | MTK, FBDF | kernel, Rodas5P, Schur | CasADi, Rodas5P, Schur |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 4 | 78 | 106 / 33 | 0.00046 | 0.00041 | 0.00054 | 0.00048 | 0.00054 | 0.00058 | 0.00056 |
| 10 | 870 | 123 / 44 | 0.0083 | 0.0067 | 0.0090 | 0.0076 | 0.0100 | 0.0124 | 0.0124 |
| 20 | 4,110 | 131 / 49 | 0.083 | 0.067 | 0.086 | 0.078 | timeout | 0.132 | 0.139 |
| 40 | 17,790 | 128 / 56 | 1.16 | 0.85 | 1.20 | 0.99 | – | 1.46 | 1.70 |

**Build + first solve** [s], FBDF (KLU / Schur complement):

| g | kernel | CasADi from Julia | MTK |
|---:|---:|---:|---:|
| 4 | 2.9 / 3.2 | 4.4 / 4.9 | 5.2 |
| 10 | 2.9 / 3.2 | 4.4 / 4.9 | 8.8 |
| 20 | 2.9 / 3.3 | 4.4 / 5.1 | > 30 (timeout) |
| 40 | 4.2 / 4.2 | 5.7 / 6.3 | – |

- **Not stiff any more.** The springs are soft (24 N / l0 is 7 to 10 N/m at g = 4), so FBDF takes
  106 to 131 steps from g = 4 to 40, against about 4,000 to 6,700 with `SADDLE_REST=example`, and
  its flight time drops by 57 times at g = 4 down to 8 times at g = 40 (kernel, KLU; 0.0067
  against 0.185 s at g = 10 with the kernel and the Schur complement). All variants take the same
  steps and reach the same final positions.
- **The linear solver is most of the cost.** With so few steps a large part of them refactors the
  matrix, so a step costs more than with `example` (514 against 271 µs at g = 20 with the kernel
  and the Schur complement), and it grows with the fill-in of the 2D mesh: 6.6 ms at g = 40. The
  Schur complement saves 9 % (g = 4) to 27 % (g = 40) with FBDF, and 40 % with Rodas5P at g = 40.
- **FBDF is still faster than Rodas5P,** but by less: Rodas5P takes 2.3 to 3.2 times fewer steps at
  4 to 6 times the cost per step (with the Schur complement 1.4 to 2.0 times slower in all).
- **CasADi from Julia is 3 to 19 % slower than the kernel** with the same linear solver, and MTK
  about 20 % with KLU. MTK's compile cost still grows with the mesh: it hit the 30 s
  `COMPILE_TIMEOUT` at g = 20, and was skipped at g = 40.

**Against SymbolicAWEModels.jl.** With `prestretch: true`, the YAML mode of
`saddle/saddle_from_yaml.jl` and SymbolicAWEModels.jl's `examples/saddle_form.jl` take the same
100 steps to the same final positions, but the flight of 5 s is 2.7 to 4.3 times faster with
CasADi from Julia (0.41 against 1.43 ms at g = 4), and a run takes 13 s in all, against 115 s for
g = 3 to 5 in SymbolicAWEModels.jl with its model cache present (168 s without it).
With its precompile workload on, which is off by default, these are 52 and 68 s. See
[docs/saddle-yaml-vs-sam/](docs/saddle-yaml-vs-sam/README.md) and the script
[saddle/sam_saddle_bench.jl](saddle/sam_saddle_bench.jl). Those runs used the spring law before PR #557.
With it, and with empty caches (no model cache, no code cache, one process per grid size, Julia
1.14), `saddle/saddle_from_yaml_mtk.jl` builds and flies the first time in 3.8 s against 50 to 55
s, a whole process takes 8 s against 55 to 60 s, and the flight is 2.7 to 4.5 times faster (0.30
against 1.09 ms at g = 4); see
[the array version of MTK](docs/saddle-yaml-vs-sam/README.md#the-array-version-of-mtk).

### Caveats

- **Three rounds for the main results, one for the rest.** The six variants of the plot ran in
  three interleaved rounds on Julia 1.14.0-rc1 (load average 0.2–3.5 on a 32-thread machine;
  the load included CasADi's parallel C compiles, which ran on the run's one pinned core and did
  not overlap the other runs; the re-run of `casadi` compiles one file at a time there). In that sweep, one round of the Julia kernel with the block LU at
  N = 1280 was 8.8 % slower than the other two, which the median leaves out. The rest of this
  item is about the earlier five-variant sweep.
  Each time per step is already the minimum of 20 repeats within a run; between the rounds the
  flight times differ by at most 4.6 % from N = 20 on, and by under 2 % for 14 of the 20 variant
  and N. The exception is one round of the Julia kernel with the block LU at N = 80 (49.9 against
  42.0 and 42.7 µs per step, 19 %), which the median leaves out; that variant is the noisiest
  (up to 4.6 % otherwise). So differences of 5 % or more are real, and ties are ties: CasADi from
  Julia and MTK, both with FBDF and the block LU, have the same flight time at N = 320 (0.0628 and
  0.0627 s, rounds 0.0619–0.0631 and 0.0626–0.0627 s). An earlier three-round sweep on
  1.14.0-beta2 gave the same flight times within 2.2 %; there MTK took 1400 steps at N = 1280, on rc1
  1320. The other variants, and N = 2560, are from one round each,
  with no estimate of their noise; ratios close to 1 there are not significant.
- **Step counts differ.** At tolerance 1e-6 OrdinaryDiffEq and the PR's solver choose different
  steps, so the tips only agree to about 1e-4 (they agree to about 1e-8 at tolerance 1e-9). This is why
  flight time is reported next to the time per step.
- **The compile tables show the cold case.** Every run starts a new process, so it pays the
  compile cost again, apart from what an on-disk cache saves; Julia's startup and package loading
  are not counted (see the note under the compile table). CasADi caches its compiled kernels on
  disk, and Julia 1.14 the machine code it compiles. The three-round sweeps measure both: round 1
  starts with empty caches, the later rounds reuse them (the `cache` column). The compile tables
  count only the runs with an empty cache, so they show the cost of a first run. With warm caches,
  in round 3 of the main sweep, build and first solve together take 0.01–0.54 s for CasADi (the
  first solve is most of it), 0.8–1.2 s for the Julia kernel with the block LU, 1.1–1.4 s for the
  Julia kernel with FBDF, and 2.0–4.7 s for MTK up to N = 320 and 17.6 s at N = 1280. CasADi
  from Julia runs on Julia 1.13, which has no such cache, so it compiles fully in every run
  (4.4–4.8 s). For MTK a run only gains from the cache once the same N has run before, since it
  generates new code for every N. The earlier one-round sweeps had Julia's cache off, except the
  1.14 MTK runs with the generated Jacobian and KLU, which were made before the driver turned it
  off.
- **MTK as configured here.** The MTK settings are the ones a user would write by default
  (`mtkcompile`, `jac = true, sparse = true`, KLU), not a tuned configuration. The MTK version
  (11.48.0, the latest release at the time) may differ from the one SymbolicAWEModels.jl uses.
- **A chain, not a kite.** The PR's headline numbers are for a V3 kite with a vortex-step model. This
  chain only tests the integration core (the right-hand side, the Jacobian and the sparse
  factorization). It says nothing about the wing model or about SymbolicAWEModels.jl's features.

## Running it

```bash
uv venv .venv   # or: python3 -m venv .venv
uv pip install --python .venv/bin/python -e vendor/symawe-casadi matplotlib   # or: .venv/bin/pip install ...
bin/install   # the Julia environments from the default manifests (casadi_jl on Julia 1.13, the rest on 1.14+opt)

bin/bench --help               # options and settings
ROUNDS=1 bin/bench --fresh     # the six variants of the plot (output/results/results.csv), with live progress
ROUNDS=1 VARIANTS="julia_kernel mtk_rodas5p mtk_fbdf" bin/bench   # add the KLU ones with a generated Jacobian
ROUNDS=1 VARIANTS="casadi_jl_rodas5p casadi_jl_fbdf casadi_jl_rodas5p_block" bin/bench   # the other casadi_jl variants
ROUNDS=1 N="5 20 80 320" VARIANTS="mtk_rodas5p_block mtk_fbdf_block" bin/bench   # the MTK block-LU ones
ROUNDS=1 N="5 20 80 320 640 1280" VARIANTS="mtk_fbdf_fd" bin/bench   # MTK without a generated Jacobian, KLU
.venv/bin/python scripts/table.py   # output/results/table.md, plot.png and (saddle) saddle_plot.png
.venv/bin/python scripts/work_precision.py run && .venv/bin/python scripts/work_precision.py plot   # see Work-precision
```

A C compiler is needed for CasADi. The sweep writes one row per run to `output/results/results.csv` as it
goes. A run is stopped if it has not finished its build and first solve 30 s after it started
(`COMPILE_TIMEOUT`, counted with Julia's start-up and package loading); each run is capped at
an hour in all (`TIMEOUT`); a variant that hits a cap is
skipped at that N and the larger ones, in all later rounds. With the 30 s cap, MTK at N = 1280
(46.7 s for build and first solve in the earlier sweep) stops; set `COMPILE_TIMEOUT=1800` to run it as before. The progress shows two lines per run, one when it starts and one with its
result, each with the run count and the elapsed time:

```
[1/2 0:00:00] round 1 N=5     casadi_jl_rodas5p running ...
[1/2 0:00:07] round 1 N=5     casadi_jl_rodas5p ok           6.4 us/step  build    1.54 s  first    2.58 s  load 0.2
```

The default sweep runs the six variants of the plot, `casadi`, `julia_kernel_block`,
`julia_kernel_fbdf_block`, `casadi_jl_fbdf_block`, `mtk_fbdf_fd_block` and `mtk_array`. The Julia variants run on
`julia +1.14+opt`, except the `casadi_jl_*` ones, which need Julia 1.13 and run on `julia +1.13`
(`JULIA_CHANNEL` and `CASADI_JL_CHANNEL` change them). Without
`--fresh`, the rows of later sweeps are appended to the existing `output/results/results.csv`. `scripts/table.py`
shows every variant that is in the CSV, so it then gives all fifteen side by side. The plot shows
six of them (set in `ALL_VARIANTS` in `scripts/table.py`); the others are in the tables only.

Each variant can also be run on its own, for example
`julia --project=mtk mtk/chain_mtk.jl 20 fbdf` (or `fbdf_fd`, `fbdf_block`) or
`julia +1.13 --project=casadi_jl casadi_jl/chain_julia_casadi.jl 20 fbdf` (or `fbdf_block`; set
`TOL=1e-9` for a tighter tolerance, and `LINSOLVE_REDUCTION=auto` for LinearSolve's default handling of stored zeros,
without the [workaround](#linearsolve-workaround)). The MTK variants run with the default `julia`;
set `JULIAUP_CHANNEL=1.13` to run them on Julia 1.13.

The [saddle form](#saddle-form) is not in the default sweep. Its variants, `saddle_kernel_fbdf`,
`saddle_kernel_fbdf_schur`, `saddle_mtk_fbdf`, `saddle_kernel_rodas5p`,
`saddle_kernel_rodas5p_schur`, `saddle_mtk_rodas5p`, `saddle_mtk_dnordsieck` and `saddle_casadi_fbdf`,
`saddle_casadi_fbdf_schur`, `saddle_casadi_rodas5p` and `saddle_casadi_rodas5p_schur` (on Julia
1.13, as the `casadi_jl` variants), and `saddle_yaml_fbdf`, `saddle_yaml_fbdf_schur`,
`saddle_yaml_rodas5p` and `saddle_yaml_rodas5p_schur` (the same with the mesh of a YAML file, for
the grid sizes that have one, 3 to 5; the others are skipped), run when named in `VARIANTS`,
for the grid sizes in `GRID` (default 4 10 20 40) instead of `N`; their `n` column in
`results.csv` is the grid size, and `scripts/table.py` gives them tables of their own, not in the
plot. In the sweep, or each on its own:

```bash
julia --project=saddle -e 'using Pkg; Pkg.instantiate()'
ROUNDS=1 VARIANTS="saddle_kernel_fbdf saddle_mtk_fbdf" bin/bench   # grid sizes 4 to 40
julia --project=saddle saddle/saddle_kernel.jl 20 fbdf   # grid size 20; or fbdf_schur, rodas5p, rodas5p_schur
julia --project=saddle saddle/saddle_mtk.jl 20 fbdf      # or rodas5p
julia +1.13 --project=casadi_jl saddle/saddle_casadi.jl 20 fbdf   # or fbdf_schur, rodas5p, rodas5p_schur
julia +1.13 --project=casadi_jl saddle/saddle_from_yaml.jl saddle/data/saddle_gridsize4.yaml fbdf   # the mesh and all parameters from the SymbolicAWEModels files in saddle/data (params of the mesh file, settings.yaml); stops at every 1/sample_freq, as SymbolicAWEModels; add bench for SADDLE_REST, TOL and 5 s without the stops, as bin/bench.py does
julia --project=saddle saddle/saddle_from_yaml_mtk.jl saddle/data/saddle_gridsize4.yaml fbdf   # the same with the array version of MTK instead of CasADi; the same arguments
bin/bench_vs_sam   # saddle_from_yaml_mtk.jl against SymbolicAWEModels.jl (../SymbolicAWEModels, or SAM=<checkout>) with empty caches, g = 3 to 5, 3 rounds; see bin/bench_vs_sam --help
```

## Layout

```
PLAN.md                          the plan this repo followed
mtk/chain_mtk.jl                 the MTK chain (Project.toml and Manifest-v1.14.toml.default pin the versions)
casadi_jl/chain_julia_casadi.jl  the chain with CasADi's native Julia bindings (Julia 1.13)
julia_kernel/chain_julia_kernel.jl  the PR's Julia kernel with OrdinaryDiffEq's solvers
saddle/                          a 2D example: the saddle form of SymbolicAWEModels.jl (see Saddle form)
common/block_factors.jl          the block LU: the factorization and the solves
common/block_lu.jl               the block LU as a LinearSolve algorithm, used by the three scripts
vendor/symawe-casadi/            files from the PR, with one change (see vendor/README.md)
bin/bench, bin/bench.py          the sweep: interleaved runs, one subprocess each
bin/bench_vs_sam                 saddle_from_yaml_mtk.jl against SymbolicAWEModels.jl, empty caches
scripts/table.py                 results.csv to table and plot (only the variants in the CSV)
docs/                            the plot, tables and results.csv of the sweeps reported above
output/                          sweep output (not in git): results/ and older runs in results.old-*/
```

Tested with Julia 1.13.5 (the Julia variants also on 1.14.0-beta2 and 1.14.0-rc1), CasADi 3.8.2, CasADiNative.jl
0.2.0 and Python 3.14.
