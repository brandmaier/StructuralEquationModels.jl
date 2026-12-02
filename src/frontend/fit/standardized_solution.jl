"""
    update_std!(partable::AbstractParameterTable, fit::SemFit;
                std_vars = nothing, column::Symbol = :standardized,
                cov_std::Bool = true)

Write the standardized solution to the `column` column of `partable`.

By default, the completely standardized solution is written to the `:standardized` column.
If `std_vars` is a vector of variable names, only these variables are standardized,
e.g. for standardizing only latent variables:

    update_std!(partable, fit; std_vars = latent_vars(partable), column = :std_lv)

If `cov_std = true`, residual covariances of standardized variables are divided by the 
respective residual standard deviations, i.e. reported as residual correlations; 
with `cov_std = false` they are divided by the model-implied standard deviations of the 
variables.
Heywood cases (negative model-implied variances) produce `NaN`.

For multigroup models, `partable` is an `EnsembleParameterTable`, and the SEM terms of
the model have to be named like its groups (e.g. `Sem(:group1 => ..., :group2 => ...)`).
For models with unnamed (positional) terms, standardize each group separately with
`update_std!(partable.tables[group], ram_matrices, θ)`.

# See also
[`explained_variance`](@ref), [`details`](@ref)
"""
function update_std!(
    partable::ParameterTable,
    fit::SemFit;
    std_vars::Union{Nothing, AbstractVector{Symbol}} = nothing,
    column::Symbol = :standardized,
    cov_std::Bool = true,
)
    ram = ram_matrices(sem_term(fit.model))
    return update_std!(partable, ram, solution(fit); std_vars, column, cov_std)
end

function update_std!(
    partables::EnsembleParameterTable,
    fit::SemFit;
    std_vars::Union{Nothing, AbstractVector{Symbol}} = nothing,
    column::Symbol = :standardized,
    cov_std::Bool = true,
)
    for (group, partable) in pairs(partables.tables)
        ram = ram_matrices(sem_term(fit.model, group))
        update_std!(partable, ram, solution(fit); std_vars, column, cov_std)
    end
    return partables
end

function update_std!(
    partable::ParameterTable,
    ram::RAMMatrices,
    θ::AbstractVector;
    std_vars::Union{Nothing, AbstractVector{Symbol}} = nothing,
    column::Symbol = :standardized,
    cov_std::Bool = true,
)
    partable.columns[column] = standardized_values(partable, ram, θ; std_vars, cov_std)
    return partable
end

"""
    standardized_values(partable::ParameterTable, ram::RAMMatrices, θ::AbstractVector;
                        std_vars = nothing, cov_std::Bool = true)

Standardized value for every row of `partable` (free and fixed) at the parameter
values `θ`, see [`standardized_ram_matrices`](@ref) for the keyword arguments.
"""
function standardized_values(
    partable::ParameterTable,
    ram::RAMMatrices,
    θ::AbstractVector;
    std_vars::Union{Nothing, AbstractVector{Symbol}} = nothing,
    cov_std::Bool = true,
)
    isnothing(vars(ram)) &&
        throw(ArgumentError("RAMMatrices do not contain variable names"))
    mats = standardized_ram_matrices(ram, θ; std_vars, cov_std)
    var_index = Dict(v => i for (i, v) in enumerate(vars(ram)))

    function lookup(var::Symbol)
        i = get(var_index, var, nothing)
        isnothing(i) && throw(
            ArgumentError("Variable $var of the parameter table not found in the model"),
        )
        return i
    end

    vals = Vector{eltype(mats.S)}(undef, length(partable))
    for (i, r) in enumerate(partable)
        if (r.relation == :→) && (r.from == Symbol(1))
            isnothing(mats.M) && throw(
                ArgumentError(
                    "The parameter table contains mean parameters, but the model has no meanstructure",
                ),
            )
            vals[i] = mats.M[lookup(r.to)]
        elseif r.relation == :→
            vals[i] = mats.A[lookup(r.to), lookup(r.from)]
        elseif r.relation == :↔
            vals[i] = mats.S[lookup(r.to), lookup(r.from)]
        else
            throw(ArgumentError("Unsupported relation: $(r.relation)"))
        end
    end
    return vals
end

"""
    standardized_ram_matrices(ram::RAMMatrices, θ::AbstractVector;
                              std_vars = nothing, cov_std::Bool = true)

Standardize the RAM matrices at the parameter values `θ`.

Per default, all variables are standardized; if `std_vars` is a vector of variable
names, only these variables are standardized and all others keep their original scale.

Returns a named tuple `(A, S, M, C, sd)` with the standardized matrices
(`M === nothing` if the model has no meanstructure), the model-implied covariance
matrix `C` of all variables and their model-implied standard deviations `sd`.
Negative (Heywood) model-implied variances result in `NaN` entries.
"""
function standardized_ram_matrices(
    ram::RAMMatrices,
    θ::AbstractVector;
    std_vars::Union{Nothing, AbstractVector{Symbol}} = nothing,
    cov_std::Bool = true,
)
    T = promote_type(eltype(θ), Float64)
    A = materialize(T, ram.A, θ)
    S = materialize(T, ram.S, θ)
    M = isnothing(ram.M) ? nothing : materialize(T, ram.M, θ)
    std_mask = std_vars_mask(ram, std_vars)

    C = implied_covariance_full(A, S)
    sd = _sqrt_nan.(diag(C))
    for i in eachindex(sd)
        std_mask[i] || (sd[i] = one(T)) # unstandardized variables keep their scale
    end

    A_std = A .* transpose(sd) ./ sd
    M_std = isnothing(M) ? nothing : M ./ sd

    # divisors for the off-diagonal (residual covariance) entries of S
    d = if cov_std
        [std_mask[i] ? _sqrt_nan(abs(S[i, i])) : one(T) for i in axes(S, 1)]
    else
        sd
    end
    S_std = similar(S)
    for j in axes(S, 2), i in axes(S, 1)
        S_std[i, j] = i == j ? S[i, i] / sd[i]^2 : S[i, j] / (d[i] * d[j])
    end

    return (A = A_std, S = S_std, M = M_std, C = C, sd = sd)
end

############################################################################################
### helper functions
############################################################################################

# mask of the variables (in vars(ram) order) that are to be standardized:
# all variables if std_vars === nothing
function std_vars_mask(ram::RAMMatrices, std_vars::Union{Nothing, AbstractVector{Symbol}})
    isnothing(std_vars) && return trues(nvars(ram))
    isnothing(vars(ram)) &&
        throw(ArgumentError("RAMMatrices do not contain variable names"))
    mask = falses(nvars(ram))
    for v in std_vars
        i = findfirst(==(v), vars(ram))
        isnothing(i) &&
            throw(ArgumentError("Variable $v (std_vars) not found in the model"))
        mask[i] = true
    end
    return mask
end

ram_matrices(implied::SemImplied) = implied.ram_matrices
ram_matrices(loss::SemLoss) = ram_matrices(implied(loss))
ram_matrices(term::LossTerm) = ram_matrices(implied(term))

# model-implied covariance matrix of all (observed and latent) variables:
implied_covariance_full(implied::SemImplied, θ::AbstractVector) =
    implied_covariance_full(ram_matrices(implied), θ)

function implied_covariance_full(ram::RAMMatrices, θ::AbstractVector)
    T = promote_type(eltype(θ), Float64)
    return implied_covariance_full(materialize(T, ram.A, θ), materialize(T, ram.S, θ))
end

function implied_covariance_full(A::AbstractMatrix, S::AbstractMatrix)
    K = inv(I - A)
    C = K * S * transpose(K)
    return (C + transpose(C)) / 2
end

# NaN-safe sqrt: negative (Heywood) variances produce NaN instead of a DomainError
_sqrt_nan(x) = x < zero(x) ? oftype(sqrt(abs(x)), NaN) : sqrt(x)
