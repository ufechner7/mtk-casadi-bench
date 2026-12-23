# A sketch: the chain of mtk/chain_mtk_array.jl with the link written once in symbols, as
# chain.py writes it for CasADi.
#
#     julia --project=mtk mtk/chain_mtk_link.jl [masses] [block|klu]
#
# The physics of one link (its pull per unit mass from the relative position and velocity, six
# inputs) is a Symbolics expression. Symbolics differentiates it to its 3×6 Jacobian and
# build_function turns both into Julia functions on SVectors. Only that one link is symbolic: the
# wiring, sparse pattern and block solver are shared with chain_mtk_array.jl. The sketch keeps
# the streaming force loop and default broadcast lowering. The symbolic work is independent
# of the number of masses. MTK sees the acceleration as a registered array function.

include(joinpath(@__DIR__, "chain_mtk_array.jl"))
using ModelingToolkit.Symbolics: Symbolics, @variables, build_function

# The symbolic link, built and turned into functions once, at load: its time is reported with the
# build below.
const LINK_BUILD = @timed begin
    @variables delta[1:3] rate[1:3]
    inputs = [collect(delta); collect(rate)]
    d, w = inputs[1:3], inputs[4:6]
    len = sqrt(sum(d .^ 2))
    unit = d ./ len
    tension = STIFFNESS * (len - REST) + DAMPING * sum(w .* unit)
    pull = (tension / MASS) .* unit
    jacobian = Symbolics.jacobian(pull, inputs)
    # out-of-place: on an SVector input they return an SVector and an SMatrix{3, 6}
    pull_f = build_function(pull, inputs; expression = Val(false), cse = true)[1]
    jacobian_f = build_function(jacobian, inputs; expression = Val(false), cse = true)[1]
    (; pull_f, jacobian_f)
end
const SYMBOLIC_PULL = LINK_BUILD.value.pull_f
const SYMBOLIC_JACOBIAN = LINK_BUILD.value.jacobian_f

@inline symbolic_pull(delta, velocity) = SYMBOLIC_PULL(vcat(delta, velocity))
@inline symbolic_jacobian(delta, velocity) = SYMBOLIC_JACOBIAN(vcat(delta, velocity))

# Stream the generated pulls, carrying the previous one to the next mass.
function link_acceleration(position, velocity)
    n = size(position, 1)
    result = similar(position)
    prev_pos = prev_vel = zero(SVector{3, eltype(result)})
    prev_pull = zero(prev_pos)
    @inbounds for k in 1:n
        pos = SVector(position[k, 1], position[k, 2], position[k, 3])
        vel = SVector(velocity[k, 1], velocity[k, 2], velocity[k, 3])
        pull = symbolic_pull(pos - prev_pos, vel - prev_vel)
        if k > 1
            acc = pull - prev_pull
            result[k - 1, 1], result[k - 1, 2], result[k - 1, 3] = acc[1], acc[2], acc[3] + GRAVITY
        end
        prev_pos, prev_vel, prev_pull = pos, vel, pull
    end
    @inbounds result[n, 1], result[n, 2], result[n, 3] = -prev_pull[1], -prev_pull[2], GRAVITY - prev_pull[3]
    return result
end

@register_array_symbolic link_acceleration(position::AbstractMatrix, velocity::AbstractMatrix) begin
    size = matrix_size(position)
    eltype = promote_type(eltype(position), eltype(velocity))
    ndims = 2
end

function chain_link_system(n)
    n >= 1 || throw(ArgumentError("the chain must have at least one mass"))
    @variables position(t)[1:n, 1:3] velocity(t)[1:n, 1:3]
    eqs = [D(position) ~ velocity, D(velocity) ~ link_acceleration(position, velocity)]
    @named chain = System(eqs, t, [position, velocity], [])
    return complete(chain)
end

# chain_mtk_array.jl's ChainJacobian, with the generated 3×6 block in place of ForwardDiff's.
struct LinkJacobian
    chain::ChainJacobian
end

function (link::LinkJacobian)(J, du, u, p, gamma, t)
    jac = link.chain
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
        block = symbolic_jacobian(next_pos - pos, next_vel - vel)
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

function chain_link_problem(n)
    sys = chain_link_system(n)
    nodes = [k + (field - 1) * n for field in 1:6, k in 1:n]
    proto, chain = chain_pattern(nodes)
    jac = LinkJacobian(chain)
    residual = DAEFunction{true}(sys)
    jac_u = (J, du, u, p, t) -> jac(J, du, u, p, 0.0, t)
    jac_du = (J, du, u, p, t) -> derivative_jacobian!(J, chain.diagonal)
    f = DAEFunction{true}(residual.f; jac, jac_u, jac_du, jac_prototype = proto, sys, observed = residual.observed)
    u0, du0 = zeros(6n), zeros(6n)
    u0[1:n] .= REST .* (1:n)
    du0[(5n + 1):6n] .= GRAVITY
    p = ModelingToolkit.MTKParameters(sys, [])
    return DAEProblem(f, du0, u0, FLIGHT, p; differential_vars = trues(6n)), nodes
end

function link_benchmark(n, backend; tol = 1.0e-6, repeats = 20)
    build = @timed chain_link_problem(n)
    prob, nodes = build.value
    linsolve = backend == "block" ? BlockLU(nodes) :
        backend == "klu" ? KLUFactorization() : error("linear solver must be block or klu")
    alg = DNordsieckBDF(; linsolve)
    first = @timed fly(prob, alg; tol)
    sol = first.value
    SciMLBase.successful_retcode(sol) || error("flight failed at t = $(sol.t[end]): $(sol.retcode)")
    flight = minimum(@elapsed(fly(prob, alg; tol)) for _ in 1:repeats)
    steps, rejected = sol.stats.naccept, sol.stats.nreject
    println("$n masses ($(backend == "block" ? "mtk_link" : "mtk_link_$backend")): $steps steps, $rejected rejected")
    println("tip at t = 5 s: ", sol.u[end][nodes[1:3, end]])
    println("symbolic link ", round(LINK_BUILD.time; digits = 6), " s, build ", round(build.time; digits = 6),
            " s, first solve ", round(first.time; digits = 6), " s")
    return println(round(1.0e6 * flight / steps; digits = 3), " us per step, flight ", round(flight; digits = 6), " s")
end

if abspath(PROGRAM_FILE) == @__FILE__
    n = isempty(ARGS) ? 20 : parse(Int, ARGS[1])
    backend = length(ARGS) < 2 ? "block" : ARGS[2]
    tol = parse(Float64, get(ENV, "TOL", "1e-6"))
    link_benchmark(n, backend; tol)
end
