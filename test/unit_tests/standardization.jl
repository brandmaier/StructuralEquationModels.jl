using StructuralEquationModels, Test, LinearAlgebra, FiniteDiff, Random

const SEM = StructuralEquationModels

using StructuralEquationModels:
    standardized_ram_matrices, standardized_values, implied_covariance_full, endogenous_mask

Random.seed!(96372)

############################################################################################
# base model: latent f1 with 3 indicators (first loading fixed to 1),
# observed outcome y regressed on f1, meanstructure
############################################################################################

model_vars = [:x1, :x2, :x3, :y, :f1]
A = [
    0 0 0 0 1.0
    0 0 0 0 :l2
    0 0 0 0 :l3
    0 0 0 0 :b
    0 0 0 0 0
]
S = [
    :t1 0 0 0 0
    0 :t2 0 0 0
    0 0 :t3 0 0
    0 0 0 :t4 0
    0 0 0 0 :psi
]
F = [
    1.0 0 0 0 0
    0 1 0 0 0
    0 0 1 0 0
    0 0 0 1 0
]
M = [:m1, :m2, :m3, :m4, 0]
param_labels = [:l2, :l3, :b, :t1, :t2, :t3, :t4, :psi, :m1, :m2, :m3, :m4]
ram = RAMMatrices(; A, S, F, M, param_labels, vars = model_vars)

θ = [0.8, 1.2, 0.5, 0.3, 0.4, 0.5, 0.6, 2.0, 1.0, 2.0, 3.0, 4.0]
#    l2   l3   b    t1   t2   t3   t4   psi  m1   m2   m3   m4
ψ = θ[8]
var_x1 = 1^2 * ψ + θ[4]
var_x2 = θ[1]^2 * ψ + θ[5]
var_x3 = θ[2]^2 * ψ + θ[6]
var_y = θ[3]^2 * ψ + θ[7]

@testset "standardized_ram_matrices" begin
    mats = standardized_ram_matrices(ram, θ)
    @test diag(mats.C) ≈ [var_x1, var_x2, var_x3, var_y, ψ]
    # overload on the implied type forwards to its ram_matrices
    @test implied_covariance_full(RAM(ram), θ) ≈ mats.C
    @test mats.sd ≈ sqrt.([var_x1, var_x2, var_x3, var_y, ψ])
    # loadings: λ * sd(f1) / sd(indicator), including the fixed loading
    @test mats.A[1, 5] ≈ 1.0 * sqrt(ψ) / sqrt(var_x1)
    @test mats.A[2, 5] ≈ θ[1] * sqrt(ψ) / sqrt(var_x2)
    # regression
    @test mats.A[4, 5] ≈ θ[3] * sqrt(ψ) / sqrt(var_y)
    # residual variances / exogenous variance
    @test mats.S[2, 2] ≈ θ[5] / var_x2
    @test mats.S[5, 5] ≈ 1.0
    # intercepts
    @test mats.M ≈ [
        1.0 / sqrt(var_x1),
        2.0 / sqrt(var_x2),
        3.0 / sqrt(var_x3),
        4.0 / sqrt(var_y),
        0.0,
    ]
end

@testset "standardized_ram_matrices (latents only)" begin
    mats = standardized_ram_matrices(ram, θ; std_vars = [:f1])
    @test mats.A[2, 5] ≈ θ[1] * sqrt(ψ)
    @test mats.S[2, 2] ≈ θ[5]
    @test mats.S[5, 5] ≈ 1.0
    @test mats.M[2] ≈ 2.0
    # unknown variable names are rejected
    @test_throws ArgumentError standardized_ram_matrices(ram, θ; std_vars = [:nonsense])
end

@testset "correlation invariant (cov_std = false)" begin
    mats = standardized_ram_matrices(ram, θ)
    mats_nc = standardized_ram_matrices(ram, θ; cov_std = false)
    C_std = implied_covariance_full(mats_nc.A, mats_nc.S)
    @test C_std ≈ mats.C ./ (mats.sd .* mats.sd') atol = 1e-12
    # std_vars: latent variances are 1, observed scale kept
    mats_lv = standardized_ram_matrices(ram, θ; std_vars = [:f1], cov_std = false)
    C_lv = implied_covariance_full(mats_lv.A, mats_lv.S)
    @test C_lv[5, 5] ≈ 1.0
    @test diag(C_lv)[1:4] ≈ diag(mats.C)[1:4]
end

@testset "cov_std convention for residual covariances" begin
    # two observed outcomes with a residual covariance, regressed on observed x
    vars2 = [:x, :y1, :y2]
    ram2 = RAMMatrices(;
        A = [
            0 0 0
            :b1 0 0
            :b2 0 0
        ],
        S = [
            :vx 0 0
            0 :t1 :c
            0 :c :t2
        ],
        F = [
            1.0 0 0
            0 1 0
            0 0 1
        ],
        param_labels = [:b1, :b2, :vx, :t1, :t2, :c],
        vars = vars2,
    )
    θ2 = [0.5, 0.7, 1.5, 0.8, 0.9, 0.3]
    var_y1 = 0.5^2 * 1.5 + 0.8
    var_y2 = 0.7^2 * 1.5 + 0.9
    mats = standardized_ram_matrices(ram2, θ2) # cov_std = true
    @test mats.S[2, 3] ≈ 0.3 / sqrt(0.8 * 0.9) # residual correlation
    mats_nc = standardized_ram_matrices(ram2, θ2; cov_std = false)
    @test mats_nc.S[2, 3] ≈ 0.3 / sqrt(var_y1 * var_y2)
    @test !(mats.S[2, 3] ≈ mats_nc.S[2, 3])
    # for the exogenous x both conventions coincide (S[x,x] == C[x,x])
    @test mats.S[1, 1] ≈ mats_nc.S[1, 1] ≈ 1.0
end

@testset "standardized_values" begin
    partable = ParameterTable(ram)
    vals = standardized_values(partable, ram, θ)
    @test length(vals) == length(partable)
    @test all(isfinite, vals)
    # fixed rows get standardized values too
    fixed_loading =
        findfirst(r -> !r.free && (r.relation == :→) && (r.from == :f1), collect(partable))
    @test !isnothing(fixed_loading)
    @test vals[fixed_loading] ≈ sqrt(ψ) / sqrt(var_x1)
    # pure function of θ: finite-difference Jacobian is well-defined (delta-method ready)
    J = FiniteDiff.finite_difference_jacobian(θ -> standardized_values(partable, ram, θ), θ)
    @test all(isfinite, J)
end

@testset "endogenous_mask" begin
    @test endogenous_mask(ram) == [true, true, true, true, false]

    # a path fixed to zero does not make its target endogenous
    graph = @StenoGraph begin
        x → fixed(0) * y
        x ↔ x
        y ↔ y
    end
    pt0 = ParameterTable(graph, observed_vars = [:x, :y], latent_vars = Symbol[])
    ram0 = RAMMatrices(pt0)
    mask0 = endogenous_mask(ram0)
    @test all(.!mask0)
    # ... but a path fixed to a nonzero value does
    graph1 = @StenoGraph begin
        x → fixed(0.5) * y
        x ↔ x
        y ↔ y
    end
    pt1 = ParameterTable(graph1, observed_vars = [:x, :y], latent_vars = Symbol[])
    ram1 = RAMMatrices(pt1)
    y_ind = findfirst(==(:y), vars(ram1))
    x_ind = findfirst(==(:x), vars(ram1))
    @test endogenous_mask(ram1)[y_ind]
    @test !endogenous_mask(ram1)[x_ind]
end

@testset "explained_variance core" begin
    varnames, r2 = SEM.explained_variance(ram, θ)
    @test varnames == model_vars
    @test r2[5] == 0.0 # exogenous latent: exactly zero
    @test r2[1] ≈ 1 - θ[4] / var_x1
    @test r2[2] ≈ 1 - θ[5] / var_x2
    @test r2[4] ≈ 1 - θ[7] / var_y

    # Heywood: negative latent variance
    θ_h = copy(θ)
    θ_h[8] = -0.5
    mats_h = standardized_ram_matrices(ram, θ_h)
    @test isnan(mats_h.sd[5])
    _, r2_h = SEM.explained_variance(ram, θ_h)
    @test ismissing(r2_h[1]) # negative implied total variance
    @test r2_h[2] ≈ 1 - θ[5] / (θ[1]^2 * -0.5 + θ[5]) # negative R² is kept (as in lavaan)
    @test r2_h[5] == 0.0

    # Heywood: negative residual variance -> R² > 1 -> missing (as in lavaan)
    θ_r = copy(θ)
    θ_r[7] = -0.1
    _, r2_r = SEM.explained_variance(ram, θ_r)
    @test ismissing(r2_r[4])
    @test r2_r[2] ≈ 1 - θ[5] / var_x2
end

@testset "no meanstructure and error paths" begin
    ram_nomean = RAMMatrices(; A, S, F, param_labels = param_labels[1:8], vars = model_vars)
    θ_nomean = θ[1:8]
    mats = standardized_ram_matrices(ram_nomean, θ_nomean)
    @test isnothing(mats.M)
    @test mats.A[2, 5] ≈ θ[1] * sqrt(ψ) / sqrt(var_x2)

    # partable with mean rows, but model without meanstructure
    partable_mean = ParameterTable(ram)
    @test_throws ArgumentError standardized_values(partable_mean, ram_nomean, θ_nomean)
end

############################################################################################
# SemFit-level API (no optimization: SemFit is constructed directly at given θ)
############################################################################################

function dummy_data(ram, θ, n)
    mats = standardized_ram_matrices(ram, θ) # only for C
    Σ = mats.C[1:4, 1:4] # observed block (observed vars come first here)
    L = cholesky(Symmetric(Σ)).L
    return randn(n, 4) * L'
end

@testset "update_std! / explained_variance on SemFit" begin
    data = dummy_data(ram, θ, 50)
    observed = SemObservedData(specification = ram, data = data)
    model = Sem(specification = ram, observed = observed)
    fit = SemFit(0.0, θ, θ, model, nothing)

    partable = ParameterTable(ram)
    update_estimate!(partable, fit)
    @test update_std!(partable, fit) === partable
    @test haskey(partable.columns, :standardized)
    vals = standardized_values(partable, ram, θ)
    @test partable.columns[:standardized] ≈ vals
    # standardized variable subset (std.lv) with a custom column name
    update_std!(partable, fit; std_vars = [:f1], column = :std_lv)
    @test partable.columns[:std_lv] ≈
          standardized_values(partable, ram, θ; std_vars = [:f1])

    df = explained_variance(fit)
    @test propertynames(df) == [:variable, :R2]
    @test size(df, 1) == length(model_vars)
    @test df.variable == model_vars
    @test df.R2[5] == 0.0
    @test df.R2[2] ≈ 1 - θ[5] / var_x2
end

@testset "multigroup update_std! / explained_variance" begin
    data_g1 = dummy_data(ram, θ, 40)
    data_g2 = dummy_data(ram, θ, 60)
    model = Sem(
        :g1 => SemML(SemObservedData(specification = ram, data = data_g1), RAM(ram)),
        :g2 => SemML(SemObservedData(specification = ram, data = data_g2), RAM(ram)),
    )
    fit = SemFit(0.0, θ, θ, model, nothing)

    partables = EnsembleParameterTable(Dict(:g1 => ram, :g2 => ram))
    @test update_std!(partables, fit) === partables
    for table in values(partables.tables)
        @test table.columns[:standardized] ≈ standardized_values(table, ram, θ)
    end

    df = explained_variance(fit)
    @test propertynames(df) == [:group, :variable, :R2]
    @test size(df, 1) == 2 * length(model_vars)
    @test Set(df.group) == Set([:g1, :g2])

    # single-group method on a multigroup model must fail with a clear error
    partable = ParameterTable(ram)
    @test_throws ErrorException update_std!(partable, fit)
end
