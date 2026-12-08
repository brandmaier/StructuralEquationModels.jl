############################################################################################
### models w.o. meanstructure
############################################################################################

semoptimizer = SemOptimizer(engine = opt_engine)

model_ml = Sem(specification = spec, data = dat)
@test SEM.param_labels(model_ml) == SEM.param_labels(spec)

model_ml_cov = Sem(
    specification = spec,
    observed = SemObservedCovariance,
    obs_cov = cov(Matrix(dat)),
    observed_vars = Symbol.(names(dat)),
    nsamples = 75,
)

model_ls_sym =
    Sem(specification = spec, data = dat, implied = RAMSymbolic, vech = true, loss = SemWLS)

model_ml_sym = Sem(specification = spec, data = dat, implied = RAMSymbolic)

model_ml_ridge = Sem(
    specification = spec,
    data = dat,
    loss = (SemML, SemRidge),
    α_ridge = 0.001,
    which_ridge = 16:20,
)

model_ml_const = Sem(
    specification = spec,
    data = dat,
    loss = (SemML, SemConstant),
    constant_loss = 3.465,
)

model_ml_weighted =
    Sem(SemML(SemObservedData(data = dat), RAMSymbolic(spec)) => nsamples(model_ml))

############################################################################################
### test gradients
############################################################################################

models = Dict(
    "ml" => model_ml,
    "ml_cov" => model_ml_cov,
    "ls_sym" => model_ls_sym,
    "ridge" => model_ml_ridge,
    "ml_const" => model_ml_const,
    "ml_sym" => model_ml_sym,
    "ml_weighted" => model_ml_weighted,
)

@testset "$(id)_gradient" for (id, model) in pairs(models)
    test_gradient(model, start_test; rtol = 1e-9)
end

############################################################################################
### test solution
############################################################################################

@testset "$(id)_solution" for id in ["ml", "ml_cov", "ls_sym", "ml_sym", "ml_const"]
    model = models[id]
    solution = fit(semoptimizer, model)
    sol_name = Symbol("parameter_estimates_", replace(id, r"_.+$" => ""))
    update_estimate!(partable, solution)
    test_estimates(partable, solution_lav[sol_name]; atol = 1e-2)
end

@testset "ridge_solution" begin
    solution_ridge = fit(semoptimizer, model_ml_ridge)
    solution_ml = fit(semoptimizer, model_ml)
    # solution_ridge_id = fit(model_ridge_id)
    @test abs(solution_ridge.minimum - solution_ml.minimum) < 1
end

# test constant objective value
@testset "constant_objective_and_gradient" begin
    @test (objective!(model_ml_const, start_test) - 3.465) ≈
          objective!(model_ml, start_test)
    grad = similar(start_test)
    grad2 = similar(start_test)
    gradient!(grad, model_ml_const, start_test)
    gradient!(grad2, model_ml, start_test)
    @test grad ≈ grad2
end

@testset "ml_solution_weighted" begin
    solution_ml = fit(semoptimizer, model_ml)
    solution_ml_weighted = fit(semoptimizer, model_ml_weighted)
    @test solution(solution_ml) ≈ solution(solution_ml_weighted) rtol = 1e-3
    @test nsamples(model_ml) * StructuralEquationModels.minimum(solution_ml) ≈
          StructuralEquationModels.minimum(solution_ml_weighted) rtol = 1e-6
end

############################################################################################
### test fit assessment
############################################################################################

@testset "fitmeasures/se_ml" begin
    solution_ml = fit(semoptimizer, model_ml)
    test_fitmeasures(solution_ml, solution_lav[:fitmeasures_ml]; atol = 1e-3)

    update_se_hessian!(partable, solution_ml)
    test_estimates(
        partable,
        solution_lav[:parameter_estimates_ml];
        atol = 1e-3,
        col = :se,
        lav_col = :se,
    )

    update_std!(partable, solution_ml; column = :std_all)
    update_std!(
        partable,
        solution_ml;
        std_vars = SEM.latent_vars(partable),
        column = :std_lv,
    )
    test_estimates_rows(
        partable,
        solution_lav[:parameter_estimates_ml];
        atol = 1e-3,
        col = :std_all,
        lav_col = :std_all,
    )
    test_estimates_rows(
        partable,
        solution_lav[:parameter_estimates_ml];
        atol = 1e-3,
        col = :std_lv,
        lav_col = :std_lv,
    )
    test_explained_variance(solution_ml, solution_lav[:parameter_estimates_ml]; atol = 1e-3)

    # implied statistics at the solution match the pure recomputation
    ram = SEM.ram_matrices(sem_term(model_ml))
    F = Matrix(ram.F)
    stats = implied_statistics!(solution_ml)
    @test stats.cov ≈ F * SEM.implied_covariance_full(ram, solution(solution_ml)) * F'
    @test stats.mean == zeros(size(F, 1))
    # the model + params method gives the same result
    @test implied_statistics!(model_ml, solution(solution_ml)) == stats
    # returned arrays are copies: unaffected by later evaluations of the model
    cov_backup = copy(stats.cov)
    objective!(model_ml, 2 .* solution(solution_ml))
    @test stats.cov == cov_backup

    # standardized values compose with bootstrap resampling
    std_boot = @suppress bootstrap(
        solution_ml,
        fit -> SEM.standardized_values(
            partable,
            SEM.ram_matrices(sem_term(fit.model)),
            solution(fit),
        );
        n_boot = 5,
    )
    @test any(std_boot.converged_mask)
    @test all(
        length(s) == length(partable) for s in std_boot.samples[std_boot.converged_mask]
    )

    test_bootstrap(solution_ml)
    smoketest_CI_z(solution_ml, partable)
end

@testset "fitmeasures/se_ls" begin
    solution_ls = fit(semoptimizer, model_ls_sym)
    test_fitmeasures(solution_ls, solution_lav[:fitmeasures_ls]; atol = 1e-3)

    @suppress update_se_hessian!(partable, solution_ls)
    test_estimates(
        partable,
        solution_lav[:parameter_estimates_ls];
        atol = 1e-2,
        col = :se,
        lav_col = :se,
    )

    # implied statistics with vech-ed symbolic implied covariance
    ram_ls = SEM.ram_matrices(sem_term(model_ls_sym))
    F_ls = Matrix(ram_ls.F)
    stats_ls = implied_statistics!(solution_ls)
    @test stats_ls.cov ≈
          F_ls * SEM.implied_covariance_full(ram_ls, solution(solution_ls)) * F_ls'
    @test stats_ls.mean == zeros(size(F_ls, 1))
    # rand works with the vech-ed implied covariance
    @test size(rand(solution_ls, 10)) == (10, size(F_ls, 1))

    test_bootstrap(solution_ls; compare_bs = false)
    smoketest_CI_z(solution_ls, partable)
end

############################################################################################
### data simulation
############################################################################################

@testset "data_simulation_wo_mean" begin
    # parameters to recover
    params = start_simple(
        model_ml;
        start_loadings = 0.5,
        start_regressions = 0.5,
        start_variances_observed = 0.5,
        start_variances_latent = 1.0,
        start_covariances_observed = 0.2,
    )
    # set seed for simulation
    Random.seed!(83472834)
    # simulate data
    model_ml_new = replace_observed(model_ml, rand(model_ml, params, 1_000_000))
    model_ml_sym_new = replace_observed(model_ml_sym, rand(model_ml_sym, params, 1_000_000))
    # fit models
    fit_ml = fit(semoptimizer, model_ml_new)
    sol_ml = solution(fit_ml)
    sol_ml_sym = solution(fit(semoptimizer, model_ml_sym_new))
    # check solution
    @test maximum(abs.(sol_ml - params)) < 0.01
    @test maximum(abs.(sol_ml_sym - params)) < 0.01
    # rand(fit, n) samples at the parameter estimates
    Random.seed!(2305)
    samples_fit = rand(fit_ml, 10)
    Random.seed!(2305)
    @test samples_fit == rand(StructuralEquationModels.model(fit_ml), sol_ml, 10)
end

############################################################################################
### test hessians
############################################################################################

if opt_engine == :Optim
    using Optim, LineSearches

    model_ls = Sem(
        data = dat,
        specification = spec,
        observed = SemObservedData,
        implied = RAMSymbolic(spec, vech = true, hessian = true),
        loss = SemWLS,
    )

    model_ml = Sem(
        data = dat,
        specification = spec,
        observed = SemObservedData,
        implied = RAMSymbolic(spec, hessian = true),
        loss = SemML,
    )

    @testset "ml_hessians" begin
        test_hessian(model_ml, start_test; atol = 1e-4)
    end

    @testset "ls_hessians" begin
        test_hessian(model_ls, start_test; atol = 1e-4)
    end

    @testset "ml_solution_hessian" begin
        solution = fit(
            SemOptimizer(
                engine = :Optim,
                algorithm = Newton(linesearch = BackTracking(order = 3)),
            ),
            model_ml,
        )
        update_estimate!(partable, solution)
        test_estimates(partable, solution_lav[:parameter_estimates_ml]; atol = 1e-2)
    end

    @testset "ls_solution_hessian" begin
        solution = fit(
            SemOptimizer(
                engine = :Optim,
                algorithm = Newton(
                    linesearch = BackTracking(order = 3),
                    alphaguess = InitialHagerZhang(),
                ),
            ),
            model_ls,
        )
        update_estimate!(partable, solution)
        test_estimates(
            partable,
            solution_lav[:parameter_estimates_ls];
            atol = 0.002,
            rtol = 0.0,
            skip = true,
        )
    end
end

############################################################################################
### meanstructure
############################################################################################

# models
model_ls = Sem(
    specification = spec_mean,
    data = dat,
    implied = RAMSymbolic,
    vech = true,
    loss = SemWLS,
    meanstructure = true,
)

model_ml = Sem(specification = spec_mean, data = dat, meanstructure = true)

model_ml_cov = Sem(
    specification = spec_mean,
    observed = SemObservedCovariance,
    obs_cov = cov(Matrix(dat)),
    obs_mean = vcat(mean(Matrix(dat), dims = 1)...),
    observed_vars = Symbol.(names(dat)),
    meanstructure = true,
    nsamples = 75,
)

model_ml_sym =
    Sem(specification = spec_mean, data = dat, implied = RAMSymbolic, meanstructure = true)

############################################################################################
### test gradients
############################################################################################

models = Dict(
    "ml" => model_ml,
    "ml_cov" => model_ml_cov,
    "ls_sym" => model_ls,
    "ml_sym" => model_ml_sym,
)

@testset "$(id)_gradient_mean" for (id, model) in pairs(models)
    test_gradient(model, start_test_mean; rtol = 1e-9)
end

############################################################################################
### test solution
############################################################################################

@testset "$(id)_solution_mean" for (id, model) in pairs(models)
    solution = fit(semoptimizer, model, start_val = start_test_mean)
    update_estimate!(partable_mean, solution)
    sol_name = Symbol("parameter_estimates_", replace(id, r"_.+$" => ""), "_mean")
    test_estimates(partable_mean, solution_lav[sol_name]; atol = 1e-2)
end

############################################################################################
### test fit assessment
############################################################################################

@testset "fitmeasures/se_ml_mean" begin
    solution_ml = fit(semoptimizer, model_ml)
    test_fitmeasures(solution_ml, solution_lav[:fitmeasures_ml_mean]; atol = 0.002)

    update_se_hessian!(partable_mean, solution_ml)
    test_estimates(
        partable_mean,
        solution_lav[:parameter_estimates_ml_mean];
        atol = 0.002,
        col = :se,
        lav_col = :se,
    )

    update_std!(partable_mean, solution_ml; column = :std_all)
    update_std!(
        partable_mean,
        solution_ml;
        std_vars = SEM.latent_vars(partable_mean),
        column = :std_lv,
    )
    test_estimates_rows(
        partable_mean,
        solution_lav[:parameter_estimates_ml_mean];
        atol = 1e-2,
        col = :std_all,
        lav_col = :std_all,
    )
    test_estimates_rows(
        partable_mean,
        solution_lav[:parameter_estimates_ml_mean];
        atol = 1e-2,
        col = :std_lv,
        lav_col = :std_lv,
    )
    test_explained_variance(
        solution_ml,
        solution_lav[:parameter_estimates_ml_mean];
        atol = 1e-2,
    )

    # implied statistics of a model with meanstructure
    ram = SEM.ram_matrices(sem_term(model_ml))
    F = Matrix(ram.F)
    θ = solution(solution_ml)
    stats = implied_statistics!(solution_ml)
    @test stats.cov ≈ F * SEM.implied_covariance_full(ram, θ) * F'
    A = SEM.materialize(Float64, ram.A, θ)
    M = SEM.materialize(Float64, ram.M, θ)
    @test stats.mean ≈ F * ((one(A) - A) \ M)

    test_bootstrap(solution_ml)
    smoketest_CI_z(solution_ml, partable_mean)
end

@testset "fitmeasures/se_ls_mean" begin
    solution_ls = fit(semoptimizer, model_ls)
    test_fitmeasures(solution_ls, solution_lav[:fitmeasures_ls_mean]; atol = 1e-3)

    @suppress update_se_hessian!(partable_mean, solution_ls)
    test_estimates(
        partable_mean,
        solution_lav[:parameter_estimates_ls_mean];
        atol = 1e-2,
        col = :se,
        lav_col = :se,
    )

    test_bootstrap(solution_ls, compare_bs = false)
    # smoketest_bootstrap(solution_ls)
    smoketest_CI_z(solution_ls, partable_mean)
end

############################################################################################
### data simulation
############################################################################################

@testset "data_simulation_with_mean" begin
    # parameters to recover
    params = start_simple(
        model_ml;
        start_loadings = 0.5,
        start_regressions = 0.5,
        start_variances_observed = 0.5,
        start_variances_latent = 1.0,
        start_covariances_observed = 0.2,
        start_means = 0.5,
    )
    # set seed for simulation
    Random.seed!(83472834)
    # simulate data
    model_ml_new = replace_observed(model_ml, rand(model_ml, params, 1_000_000))
    model_ml_sym_new = replace_observed(model_ml_sym, rand(model_ml_sym, params, 1_000_000))
    # fit models
    sol_ml = solution(fit(semoptimizer, model_ml_new))
    sol_ml_sym = solution(fit(semoptimizer, model_ml_sym_new))
    # check solution
    @test maximum(abs.(sol_ml - params)) < 0.01
    @test maximum(abs.(sol_ml_sym - params)) < 0.01
end

############################################################################################
### fiml
############################################################################################

# models
model_ml = Sem(
    specification = spec_mean,
    data = dat_missing,
    observed = SemObservedMissing,
    loss = SemFIML,
    meanstructure = true,
)

model_ml_sym = Sem(
    specification = spec_mean,
    data = dat_missing,
    observed = SemObservedMissing,
    implied = RAMSymbolic,
    loss = SemFIML,
    meanstructure = true,
)

if !ismissing(spec_varonly)
    model_varonly = Sem(
        specification = spec_varonly,
        data = dat_missing,
        observed = SemObservedMissing,
        loss = SemFIML,
        meanstructure = true,
    )
else
    model_varonly = nothing
end

############################################################################################
### test gradients
############################################################################################

@testset "fiml_gradient" begin
    test_gradient(model_ml, start_test_mean; atol = 1e-6)
end

@testset "fiml_gradient_symbolic" begin
    test_gradient(model_ml_sym, start_test_mean; atol = 1e-6)
end

############################################################################################
### test solution
############################################################################################

@testset "fiml_solution" begin
    solution = fit(semoptimizer, model_ml)
    update_estimate!(partable_mean, solution)
    test_estimates(partable_mean, solution_lav[:parameter_estimates_fiml]; atol = 1e-2)
end

@testset "fiml_solution_symbolic" begin
    solution = fit(semoptimizer, model_ml_sym, start_val = start_test_mean)
    update_estimate!(partable_mean, solution)
    test_estimates(partable_mean, solution_lav[:parameter_estimates_fiml]; atol = 1e-2)
end

############################################################################################
### test fit measures
############################################################################################

@testset "fitmeasures/se_fiml" begin
    solution_ml = fit(semoptimizer, model_ml)
    solution_varonly =
        !isnothing(model_varonly) ? fit(semoptimizer, model_varonly) : nothing
    test_fitmeasures(
        solution_ml,
        solution_lav[:fitmeasures_fiml];
        fitted_baseline = solution_varonly,
        fitmeasures = !isnothing(solution_varonly) ? SEM.DEFAULT_FIT_MEASURES :
                      filter(!=(CFI), SEM.DEFAULT_FIT_MEASURES),
        atol = 1e-3,
    )

    update_se_hessian!(partable_mean, solution_ml)
    test_estimates(
        partable_mean,
        solution_lav[:parameter_estimates_fiml];
        atol = 0.002,
        col = :se,
        lav_col = :se,
    )

    update_std!(partable_mean, solution_ml; column = :std_all)
    update_std!(
        partable_mean,
        solution_ml;
        std_vars = SEM.latent_vars(partable_mean),
        column = :std_lv,
    )
    test_estimates_rows(
        partable_mean,
        solution_lav[:parameter_estimates_fiml];
        atol = 1e-2,
        col = :std_all,
        lav_col = :std_all,
    )
    test_estimates_rows(
        partable_mean,
        solution_lav[:parameter_estimates_fiml];
        atol = 1e-2,
        col = :std_lv,
        lav_col = :std_lv,
    )
    test_explained_variance(
        solution_ml,
        solution_lav[:parameter_estimates_fiml];
        atol = 1e-2,
    )

    # test_bootstrap(solution_ml) # too much compute
    smoketest_bootstrap(solution_ml)
    smoketest_CI_z(solution_ml, partable_mean)
end
