# The chain of mtk/chain_mtk.jl as a DAE, solved with DNordsieckBDF and the block LU or KLU.
#
#     julia --project=mtk mtk/chain_mtk_array.jl [masses] [block|klu]
#
# This is a hand-written Julia kernel inside an MTK wrapper, with a sparse ForwardDiff Jacobian.
# MTK gets two array equations, D(position) ~ velocity and D(velocity) ~ acceleration(position,
# velocity), where acceleration is a registered Julia function that evaluates each pull once. MTK
# does not see inside it. The Jacobian is pull_jacobian below, the ForwardDiff Jacobian of one
# link's pull, assembled into a nearest-neighbour pattern built from the chain topology; MTK
# generates no Jacobian. So these runs do not measure MTK's symbolic Jacobian generation, as the
# mtk_* variants of mtk/chain_mtk.jl do. The tests (mtk/test_chain_mtk_array.jl) check the kernel
# against the same equations written as symbolic broadcasts.

using LinearAlgebra: dot, norm
using ForwardDiff
using SparseArrays: sparse, nonzeros, rowvals, nzrange
using StaticArrays: SVector
using ModelingToolkit, OrdinaryDiffEqBDF, KLU
using ModelingToolkit: t_nounits as t, D_nounits as D
using ModelingToolkit.Symbolics: @register_array_symbolic
using ModelingToolkit.Symbolics.SymbolicUtils: Unknown
include(joinpath(@__DIR__, "..", "common", "block_lu.jl"))

const REST, STIFFNESS, DAMPING, MASS = 1.0, 1.0e4, 50.0, 0.1
const GRAVITY = -9.81
const FLIGHT = (0.0, 5.0)

function link_geometry(delta, velocity)
    length = norm(delta)
    unit = delta / length
    rate = dot(velocity, unit)
    tension = STIFFNESS * (length - REST) + DAMPING * rate
    return length, unit, tension
end

function acceleration(position, velocity)
    n = size(position, 1)
    # Round only the final acceleration when two large pulls nearly cancel.
    T = promote_type(eltype(position), eltype(velocity), typeof(MASS))
    result = similar(position, T)
    p = SVector(position[1, 1], position[1, 2], position[1, 3])
    v = SVector(velocity[1, 1], velocity[1, 2], velocity[1, 3])
    _, unit, tension = link_geometry(p, v)
    result[1, 1], result[1, 2], result[1, 3] = (tension / MASS) * unit
    # Independent pulls first, then take adjacent differences in the same buffer.
    @inbounds @simd ivdep for k in 2:n
        x = position[k, 1] - position[k - 1, 1]
        y = position[k, 2] - position[k - 1, 2]
        z = position[k, 3] - position[k - 1, 3]
        vx = velocity[k, 1] - velocity[k - 1, 1]
        vy = velocity[k, 2] - velocity[k - 1, 2]
        vz = velocity[k, 3] - velocity[k - 1, 3]
        _, direction, t = link_geometry(SVector(x, y, z), SVector(vx, vy, vz))
        result[k, 1], result[k, 2], result[k, 3] = (t / MASS) * direction
    end
    @inbounds for d in 1:3
        for k in 1:(n - 1)
            result[k, d] = result[k + 1, d] - result[k, d]
        end
        result[n, d] = -result[n, d]
    end
    @inbounds @simd for i in 1:n
        result[i, 3] += GRAVITY
    end
    return T === eltype(position) ? result : copyto!(similar(position), result)
end

"""The size of a matrix, symbolic or not; an error if its shape is not known, which the code made
by @register_array_symbolic allows for."""
matrix_size(x) = size(x)::NTuple{2, Int}
matrix_size(::Unknown) = throw(ArgumentError("the size of the matrix must be known"))

@register_array_symbolic acceleration(position::AbstractMatrix, velocity::AbstractMatrix) begin
    size = matrix_size(position)
    eltype = promote_type(eltype(position), eltype(velocity))
    ndims = 2
end

function chain_kernel_system(n)
    n >= 1 || throw(ArgumentError("the chain must have at least one mass"))
    @variables position(t)[1:n, 1:3] velocity(t)[1:n, 1:3]
    eqs = [D(position) ~ velocity, D(velocity) ~ acceleration(position, velocity)]
    @named chain = System(eqs, t, [position, velocity], [])
    return complete(chain)
end

function chain_pattern(nodes)
    n = size(nodes, 2)
    rows = collect(1:6n)
    cols = copy(rows)
    for k in 1:n
        for axis in 1:3
            push!(rows, nodes[axis, k])
            push!(cols, nodes[axis + 3, k])
        end
        for j in max(1, k - 1):min(n, k + 1), col in nodes[:, j], row in nodes[4:6, k]
            push!(rows, row)
            push!(cols, col)
        end
    end
    pattern = sparse(rows, cols, 0.0, 6n, 6n)
    slot(row, col) = pattern.colptr[col] - 1 + searchsortedfirst(
        view(rowvals(pattern), nzrange(pattern, col)), row
    )
    diagonal = slot.(1:6n, 1:6n)
    kinematic = [slot(nodes[d, k], nodes[d + 3, k]) for d in 1:3, k in 1:n]
    # The four 3×6 blocks of a link's contribution, omitting the fixed anchor.
    slots = zeros(Int, 3, 6, 2, 2, n)
    for k in 1:n, (si, i) in enumerate((k - 1, k)), (sj, j) in enumerate((k - 1, k))
        min(i, j) == 0 && continue
        for row in 1:3, col in 1:6
            slots[row, col, si, sj, k] = slot(nodes[row + 3, i], nodes[col, j])
        end
    end
    return pattern, ChainJacobian(diagonal, kinematic, slots)
end

struct ChainJacobian
    diagonal::Vector{Int}
    kinematic::Matrix{Int}
    slots::Array{Int, 5}
end

# The pull of one link per unit mass, from its relative position and velocity (six inputs).
@inline function link_pull(inputs)
    _, unit, tension = link_geometry(inputs[SVector(1, 2, 3)], inputs[SVector(4, 5, 6)])
    return (tension / MASS) * unit
end

# The 3×6 Jacobian of link_pull with respect to the relative position and velocity, by ForwardDiff.
@inline pull_jacobian(delta, velocity) = ForwardDiff.jacobian(link_pull, vcat(delta, velocity))

@inline function components(u, n, k, offset)
    return @inbounds SVector(u[k + offset], u[k + offset + n], u[k + offset + 2n])
end

function (jac::ChainJacobian)(J, du, u, p, gamma, t)
    n = size(jac.slots, 5)
    values = nonzeros(J)
    fill!(values, 0.0)
    @inbounds for slot in jac.diagonal
        values[slot] = -gamma
    end
    @inbounds for slot in jac.kinematic
        values[slot] = 1.0
    end
    pos = vel = zero(SVector{3, Float64})
    @inbounds for k in 1:n
        next_pos = components(u, n, k, 0)
        next_vel = components(u, n, k, 3n)
        block = pull_jacobian(next_pos - pos, next_vel - vel)
        for col in 1:6, row in 1:3
            value = block[row, col]
            if k > 1
                values[jac.slots[row, col, 1, 1, k]] -= value
                values[jac.slots[row, col, 1, 2, k]] += value
                values[jac.slots[row, col, 2, 1, k]] += value
            end
            values[jac.slots[row, col, 2, 2, k]] -= value
        end
        pos, vel = next_pos, next_vel
    end
    return nothing
end

function derivative_jacobian!(J, diagonal)
    values = nonzeros(J)
    fill!(values, 0.0)
    @inbounds for slot in diagonal
        values[slot] = -1.0
    end
    return nothing
end

# `system` builds the System for n masses; the tests pass their symbolic reference here.
function chain_array_problem(n; system = chain_kernel_system)
    sys = system(n)
    nodes = [k + (field - 1) * n for field in 1:6, k in 1:n]
    proto, jac = chain_pattern(nodes)
    # Fuse the derivative terms into the two output views. The registered link
    # kernel still evaluates once and the symbolic reference uses its usual lowering.
    residual = DAEFunction{true}(sys; fuse_broadcasts = system === chain_kernel_system)
    jac_u = (J, du, u, p, t) -> jac(J, du, u, p, 0.0, t)
    jac_du = (J, du, u, p, t) -> derivative_jacobian!(J, jac.diagonal)
    f = DAEFunction{true}(residual.f; jac, jac_u, jac_du, jac_prototype = proto, sys, observed = residual.observed)
    u0, du0 = zeros(6n), zeros(6n)
    u0[1:n] .= REST .* (1:n)
    du0[(5n + 1):6n] .= GRAVITY
    p = ModelingToolkit.MTKParameters(sys, [])
    return DAEProblem(f, du0, u0, FLIGHT, p; differential_vars = trues(6n)), nodes
end

function fly(prob, alg; tol = 1.0e-6, kwargs...)
    return solve(prob, alg; abstol = tol, reltol = tol, dt = 1.0e-4, save_everystep = false, kwargs...)
end

function benchmark(n, backend; tol = 1.0e-6, repeats = 20)
    build = @timed chain_array_problem(n)
    prob, nodes = build.value
    linsolve = backend == "block" ? BlockLU(nodes) :
        backend == "klu" ? KLUFactorization() : error("linear solver must be block or klu")
    alg = DNordsieckBDF(; linsolve)
    first = @timed fly(prob, alg; tol)
    sol = first.value
    SciMLBase.successful_retcode(sol) || error("flight failed at t = $(sol.t[end]): $(sol.retcode)")
    flight = minimum(@elapsed(fly(prob, alg; tol)) for _ in 1:repeats)
    tip = sol.u[end][nodes[1:3, end]]
    if haskey(ENV, "STATE_FILE")  # the positions of all masses at t = 5 s, one line each (work precision)
        open(ENV["STATE_FILE"], "w") do io
            foreach(k -> println(io, join(sol.u[end][nodes[1:3, k]], " ")), axes(nodes, 2))
        end
    end
    residual = similar(prob.u0)
    f = prob.f
    f(residual, prob.du0, prob.u0, prob.p, 0.0)
    residual_bytes = @allocated f(residual, prob.du0, prob.u0, prob.p, 0.0)
    residual_us = 1.0e6 * minimum(@elapsed(f(residual, prob.du0, prob.u0, prob.p, 0.0)) for _ in 1:20)
    steps, rejected = sol.stats.naccept, sol.stats.nreject
    println("$n masses ($(backend == "block" ? "mtk_array" : "mtk_array_$backend")): $steps steps, $rejected rejected")
    println("tip at t = 5 s: ", tip)
    println("build ", round(build.time; digits = 6), " s, first solve ", round(first.time; digits = 6), " s")
    println(round(1.0e6 * flight / steps; digits = 3), " us per step")
    return println(
        (;
            n, backend, eqs = length(equations(prob.f.sys)), build = build.time,
            build_compile = build.compile_time, first = first.time, first_compile = first.compile_time,
            flight, steps = sol.stats.naccept, rejects = sol.stats.nreject, jac = sol.stats.njacs,
            linear_solves = sol.stats.nsolve, residual_us, residual_bytes, tip,
        )
    )
end

if abspath(PROGRAM_FILE) == @__FILE__
    n = isempty(ARGS) ? 20 : parse(Int, ARGS[1])
    backend = length(ARGS) < 2 ? "block" : ARGS[2]
    tol = parse(Float64, get(ENV, "TOL", "1e-6"))
    repeats = parse(Int, get(ENV, "REPEATS", "20"))
    benchmark(n, backend; tol, repeats)
end
