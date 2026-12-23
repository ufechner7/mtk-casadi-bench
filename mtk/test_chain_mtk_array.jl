using Test, FiniteDiff, Random
include("chain_mtk_array.jl")

# The reference: the same equations as symbolic broadcasts over shifted slices of the link forces,
# kept as array equations by complete (no scalarisation).
function chain_slices_system(n)
    n >= 1 || throw(ArgumentError("the chain must have at least one mass"))
    @variables x(t)[1:n] y(t)[1:n] z(t)[1:n] vx(t)[1:n] vy(t)[1:n] vz(t)[1:n]
    r = (x, y, z)
    v = (vx, vy, vz)
    a = (0.0, 0.0, GRAVITY)
    len = sqrt(sum(q[1]^2 for q in r))
    rate = sum(q[1] * w[1] for (q, w) in zip(r, v)) / len
    anchor = map(q -> (STIFFNESS * (len - REST) + DAMPING * rate) * q[1] / (len * MASS), r)
    eqs = Equation[D(q) ~ w for (q, w) in zip(r, v)]
    if n == 1
        append!(eqs, (D(w[1]) ~ g - p for (w, g, p) in zip(v, a, anchor)))
    else
        dx = map(q -> q[2:n] .- q[1:(n - 1)], r)
        dv = map(w -> w[2:n] .- w[1:(n - 1)], v)
        lengths = sqrt.(dx[1] .^ 2 .+ dx[2] .^ 2 .+ dx[3] .^ 2)
        rates = (dv[1] .* dx[1] .+ dv[2] .* dx[2] .+ dv[3] .* dx[3]) ./ lengths
        forces = (STIFFNESS .* (lengths .- REST) .+ DAMPING .* rates) ./ (MASS .* lengths)
        pull = map(q -> forces .* q, dx)
        for (w, g, p, link) in zip(v, a, anchor, pull)
            push!(eqs, D(w[1]) ~ g - p + link[1])
            if n > 2
                push!(eqs, D(w[2:(n - 1)]) ~ g .- link[1:(n - 2)] .+ link[2:(n - 1)])
            end
            push!(eqs, D(w[n]) ~ g - link[n - 1])
        end
    end
    # Residual rows and unknowns use the same order, so dF/d(du) = -I.
    @named chain = System(eqs, t, collect(Iterators.flatten((r..., v...))), [])
    return complete(chain)
end

@testset "Array chain residual and Newton matrix" begin
    rng = MersenneTwister(29)
    for n in (1, 2, 4, 20)
        prob, _ = chain_array_problem(n)
        slices, _ = chain_array_problem(n; system = chain_slices_system)
        u = prob.u0 + rand(rng, 6n) / 5
        du = prob.du0 + rand(rng, 6n)
        F, Fslices = zeros(6n), zeros(6n)
        prob.f(F, prob.du0, prob.u0, prob.p, 0.0)
        @test iszero(F)
        prob.f(F, du, u, prob.p, 0.0)
        slices.f(Fslices, du, u, slices.p, 0.0)
        @test F ≈ Fslices rtol = 1.0e-12 atol = 1.0e-10
        J, Ju, Jdu = (copy(prob.f.jac_prototype) for _ in 1:3)
        gamma = 0.123
        prob.f.jac(J, du, u, prob.p, gamma, 0.0)
        prob.f.jac_u(Ju, du, u, prob.p, 0.0)
        prob.f.jac_du(Jdu, du, u, prob.p, 0.0)
        @test J ≈ Ju + gamma * Jdu
        reference = FiniteDiff.finite_difference_jacobian(u, Val(:central)) do w
            # Differentiate the original symbolic equations along the BDF Newton direction.
            slices.f(Fslices, du + gamma * (w - u), w, slices.p, 0.0)
            return copy(Fslices)
        end
        @test isapprox(J, reference; rtol = 1.0e-8)
        @test length(equations(prob.f.sys)) == 2
    end
end

@testset "Block LU handles changing Newton matrix sparsity" begin
    prob, nodes = chain_array_problem(4)
    W = copy(prob.f.jac_prototype)
    prob.f.jac(W, prob.du0, prob.u0, prob.p, 1.0e4, 0.0)
    rhs = collect(1.0:length(prob.u0))
    cache = init(LinearProblem(W, rhs), BlockLU(nodes))
    for matrix in (W, dropzeros(W), W)
        cache.A = matrix
        solution = solve!(cache)
        @test matrix * solution.u ≈ rhs
    end

    # A full DAE flight also exercises the layout change in the integrator itself.
    block = fly(prob, DNordsieckBDF(linsolve = BlockLU(nodes)))
    klu = fly(prob, DNordsieckBDF(linsolve = KLUFactorization()))
    @test SciMLBase.successful_retcode(block)
    @test SciMLBase.successful_retcode(klu)
    @test block.u[end] ≈ klu.u[end] rtol = 1.0e-5
end

@testset "Generated residual fuses the derivative terms" begin
    n = 320
    prob, _ = chain_array_problem(n)
    rng = MersenneTwister(32)
    u = prob.u0 + randn(rng, 6n) / 10
    du = randn(rng, 6n)
    expected, actual = similar(u), similar(u)
    original = DAEFunction{true}(prob.f.sys; fuse_broadcasts = false)
    original(expected, du, u, prob.p, 0.0)
    prob.f(actual, du, u, prob.p, 0.0)
    @test actual == expected
    # The link kernel allocates one n×3 matrix. Allow another matrix for overhead.
    @test (@allocated prob.f(actual, du, u, prob.p, 0.0)) < sizeof(u)
end

@testset "Two-pass acceleration agrees with scattering each spring force" begin
    rng = MersenneTwister(78)
    for n in (1, 2, 7, 9, 20, 80, 320, 1280)
        p, v = randn(rng, n, 3), randn(rng, n, 3)
        expected = zeros(n, 3)
        previous = zero(SVector{6, Float64})
        for i in 1:n
            current = SVector(p[i, 1], p[i, 2], p[i, 3], v[i, 1], v[i, 2], v[i, 3])
            force = link_pull(current - previous)
            expected[i, :] .-= force
            if i > 1
                expected[i - 1, :] .+= force
            end
            previous = current
        end
        expected[:, 3] .+= GRAVITY
        @test acceleration(p, v) ≈ expected
    end
end

@testset "Small damping survives cancellation of Float32 pulls" begin
    p = Float32[1.5 0 0; 3 0 0]
    v = zeros(Float32, 2, 3)
    v[2, 1] = 1.0f-6
    expected = (DAMPING / MASS) * v[2, 1]
    a = acceleration(p, v)
    @test eltype(a) === Float32
    @test a[1, 1] ≈ expected rtol = eps(Float32)
    prob, _ = chain_array_problem(2)
    u = [vec(p); vec(v)]
    F = similar(u)
    prob.f(F, zero(u), u, prob.p, 0.0f0)
    @test F[7] ≈ expected rtol = eps(Float32)
end
