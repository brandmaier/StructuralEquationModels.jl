"""
    explained_variance(fit::SemFit) -> DataFrame

Compute the explained variance (R²) of variables in a fitted SEM.

Returns a `DataFrame` with the columns
- `:variable`: variable name (`Symbol`)
- `:R2`: explained variance

For multigroup models, a `:group` column is added.

# Extended help

R² is computed from the completely standardized solution (see [`update_std!`](@ref))
as ``1 - S^{std.all}_{jj}``, i.e. one minus the standardized residual variance.
Exogenous variables (no incoming directed path) have an R² of exactly 0.
Heywood cases: a negative model-implied total variance or a negative residual variance 
estimate is reported as `missing`, while a residual variance exceeding the total variance
is reported as-is.

# See also
[`update_std!`](@ref)
"""
explained_variance(fit::SemFit) = explained_variance(fit, fit.model)

function explained_variance(fit::SemFit, model::AbstractSem)
    terms = sem_terms(model)
    θ = solution(fit)
    if (length(terms) == 1) && isnothing(id(first(terms)))
        variable, R2 = explained_variance(ram_matrices(first(terms)), θ)
        return DataFrame(variable = variable, R2 = R2)
    else
        return reduce(
            vcat,
            begin
                variable, R2 = explained_variance(ram_matrices(term), θ)
                group = something(id(term), Symbol(:group_, i))
                DataFrame(
                    group = fill(group, length(variable)),
                    variable = variable,
                    R2 = R2,
                )
            end for (i, term) in enumerate(terms)
        )
    end
end

function explained_variance(ram::RAMMatrices, θ::AbstractVector)
    isnothing(vars(ram)) &&
        throw(ArgumentError("RAMMatrices do not contain variable names"))
    S_std = standardized_ram_matrices(ram, θ; std_lv = false).S
    endogenous = endogenous_mask(ram)
    T = eltype(S_std)
    R2 = Vector{Union{Missing, T}}(undef, nvars(ram))
    for j in eachindex(R2)
        if endogenous[j]
            x = 1 - S_std[j, j]
            R2[j] = (isnan(x) || (x > 1)) ? missing : x
        else
            R2[j] = zero(T)
        end
    end
    return vars(ram), R2
end

# filter endogenous variables
function endogenous_mask(ram::RAMMatrices)
    mask = falses(nvars(ram))
    cart = CartesianIndices(size(ram.A))
    for lin in ram.A.linear_indices
        mask[cart[lin][1]] = true
    end
    for (lin, _, val) in ram.A.constants
        iszero(val) || (mask[cart[lin][1]] = true)
    end
    return mask
end
