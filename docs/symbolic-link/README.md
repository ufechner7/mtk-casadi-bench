# A symbolic link kernel for MTK

`mtk/chain_mtk_link.jl` writes one link in symbols, as CasADi's `chain.py` does.
It shares the chain topology and block solver with `mtk/chain_mtk_array.jl`.
Run the sketch with the following command.

    julia --project=mtk mtk/chain_mtk_link.jl [masses] [block|klu]

It is not in `bin/bench` and has no tests yet.

## How CasADi does it

`vendor/symawe-casadi/scripts/kernel_mwe/chain.py` writes one kernel, `link(pos_a, pos_b, vel_a,
vel_b)`, in CasADi symbols. It returns the pull on point a. Its inputs are four 3-vectors, so it
has 12 inputs and 3 outputs, whatever N is. `kernels.py` takes the 3×12 Jacobian of that one
kernel with `ca.jacobian`, and CasADi compiles the kernel and its Jacobian to C once.

The chain itself is data, not symbols. A `Network` holds fields (`pos`, `vel`, `force`, …) and
stages that fill them in: `copy` moves the states into fields, `apply(link, n, …)` evaluates the
kernel over all n links with the index arrays `src = 0…n−1` and `dst = 1…n` (adding the pull to
`force[src]` and subtracting it from `force[dst]`), and `combine` multiplies by a constant sparse
matrix (`force / MASS` → `d.vel`). The C driver (`driver.c`) evaluates the kernel in SIMD blocks
of four, assembles the global sparse Jacobian from the 3×12 blocks with the same index arrays,
and integrates with its own Rodas5P and a block LU planned from the network.

So the physics is symbolic, but the symbolic part is only as large as one link, and its build
time does not grow with N.

The pull depends only on the relative position `pos_b − pos_a` and the relative velocity
`vel_b − vel_a`, so the pos_a columns of the 3×12 Jacobian are the negatives of the pos_b
columns, and the same for velocity. CasADi's kernel interface differentiates with respect to
whatever inputs a kernel declares, so it computes this redundant half too. For a kernel this
small that costs little.

## Comparison of the approaches

| | Physics written as | Jacobian | Scaling in N |
|---|---|---|---|
| `casadi` | symbolic, one link kernel | symbolic for one link, compiled to C; assembled with index arrays | wiring is data; build time nearly flat |
| `julia_kernel*`, `mtk_array` | plain Julia link function | ForwardDiff for one link, assembled by hand | nearly flat |
| `mtk_fbdf` and the other `mtk_*` | symbolic, whole chain | symbolic for the whole system after `mtkcompile` | build time grows strongly with N |
| `chain_slices_system` (in `mtk/test_chain_mtk_array.jl`) | symbolic array broadcasts over the whole chain | none of its own (MTK would scalarise to make one) | not measured |
| `mtk_link` (this sketch) | symbolic, one link (Symbolics) | symbolic for one link; assembled by hand | nearly flat |

## The sketch

- **One symbolic link.** The pull per unit mass is a Symbolics expression of six inputs, the
  relative position and velocity, not CasADi's twelve, so the redundant half is never formed.
- **Its Jacobian is generated.** `Symbolics.jacobian` gives the 3×6 block, and `build_function`
  (with `cse = true`) turns the pull and the block into Julia functions that take an `SVector` and
  return an `SVector` and an `SMatrix{3, 6}`. This runs once when the file is loaded, and does not
  depend on N.
- The sketch shares the sparse pattern, slot tables and block LU with `mtk/chain_mtk_array.jl`.
  It keeps the original streaming loop over generated link pulls and the default broadcast
  lowering. The array benchmark uses two passes and enables broadcast fusion.

This is CasADi's design in Julia: symbolic physics for one link, the wiring as data.

## First runs

One core, Julia 1.14+opt, `DNordsieckBDF` with the block LU, one run each (not the three-round
sweep of the main results):

| N | steps, link / array | µs per step, link / array | flight time, link / array [s] | link: symbolic link + build + first solve [s] | array: build + first solve [s] |
|---:|---:|---:|---:|---:|---:|
| 20 | 1069 / 1069 | 5.40 / 5.34 | 0.0058 / 0.0057 | 0.77 + 0.58 + 2.15 | 0.28 + 2.03 |
| 320 | 1626 / 1626 | 39.3 / 36.9 | 0.064 / 0.060 | 0.41 + 0.27 + 2.02 | 0.27 + 2.13 |
| 1280 | 1619 / 1624 | 162.9 / 161.3 | 0.264 / 0.262 | 0.40 + 0.39 + 2.59 | 0.47 + 2.26 |

The tips of the two agree to about 1e-8. The generated link code is as fast as ForwardDiff's;
building the symbolic link adds 0.4–0.8 s once, independent of N.

## Limits

- **MTK still does not see the physics.** The link is symbolic in Symbolics, not in MTK: the MTK
  `System` still gets `D(velocity) ~ link_acceleration(position, velocity)` with
  `link_acceleration` a registered function. To put the link's equations into MTK itself, MTK
  would have to map a symbolic function over index arrays without scalarising, which as far as we
  know it cannot.
- **Not benchmarked properly.** The numbers above are single runs; the variant is not in
  `bin/bench`, and no test checks it against `chain_slices_system` yet.
