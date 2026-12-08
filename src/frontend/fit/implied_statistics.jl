############################################################################################
### model-implied statistics of a fitted SEM
############################################################################################
"""
    (1) implied_statistics!(fit::SemFit; group = nothing)

    (2) implied_statistics!(model::AbstractSem, params; group = nothing)

Compute the model-implied covariance matrix and mean vector of the observed
variables at (1) the parameter estimates (`solution(fit)`) or (2) at the parameter
values `params`. For multigroup models, `group` specifies the SEM term.

Returns a named tuple `(cov = Σ, mean = μ)`.
If the model has no meanstructure, `mean` is a vector of zeros.
The returned arrays are independent copies.

# See also
[`explained_variance`](@ref), `obs_cov`, `obs_mean`, `sem_term`
"""
implied_statistics!(fit::SemFit; group = nothing) =
    implied_statistics!(model(fit), solution(fit); group)

implied_statistics!(model::AbstractSem, params::AbstractVector; group = nothing) =
    implied_statistics!(sem_term(model, group), params)

implied_statistics!(loss::SemLoss, params::AbstractVector) =
    implied_statistics!(implied(loss), params)

function implied_statistics!(implied::SemImplied, params::AbstractVector)
    update!(EvaluationTargets{true, false, false}(), implied, params)
    return _implied_statistics(implied)
end

# extract (cov, mean) from the current state of the implied object, as copies
function _implied_statistics(implied::SemImplied)
    # RAMSymbolic with vech = true stores Σ as its half-vectorization
    Σ = implied.Σ isa AbstractVector ? vech_to_symmetric(implied.Σ) : Matrix(implied.Σ)
    μ = MeanStruct(implied) === HasMeanStruct ? copy(implied.μ) : zeros(size(Σ, 1))
    return (cov = Σ, mean = μ)
end

implied_statistics!(::ImpliedEmpty, ::AbstractVector) =
    throw(ArgumentError("implied_statistics! does not support `ImpliedEmpty`"))
