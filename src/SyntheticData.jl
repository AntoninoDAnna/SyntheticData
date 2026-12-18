module SyntheticData
import LinearAlgebra
using Random

const AbstractArrayOrScalar{T} = Union{AbstractArray{T},T}

function __validate_N(N::Integer, Nmin::Integer, what::AbstractString)
    N >= Nmin || throw(ArgumentError("N must be at least $Nmin $what, got N = $N"))
    nothing
end

function __validate_sigma(sigma::Real)
    sigma >= 0 || throw(ArgumentError("sigma must be non-negative, got sigma = $sigma"))
    nothing
end

function __validate_mu_cov(mu::AbstractArray, cov::AbstractMatrix)
    all(==(length(mu)), size(cov)) || throw(DimensionMismatch("mu and cov have incompatible dimensions."))
    nothing
end

# `cov` given as a multiple of the identity (e.g. `I`, `2.0I`): build the dense matrix
# in the floating-point type of `mu` and `cov`.
__dense_cov(mu::AbstractArray{T}, cov::LinearAlgebra.UniformScaling{S}) where {T<:Real,S<:Real} =
    Matrix{float(promote_type(T,S))}(cov, length(mu), length(mu))

@doc raw"""
    gen_data(mu, sigma; N=1000, data=false, rng::AbstractRNG = Random.default_rng())

It draws `N` random numbers from the Normal Distribution ``\mathcal{N}(x,\mu,\sigma^2)``, with
``\mu`` = `mu` and ``\sigma`` = `sigma` (a standard deviation). `mu` and `sigma` can be any `Real`,
with `sigma >= 0` (otherwise an `ArgumentError` is thrown); the data are generated in `float(promote_type(typeof(mu), typeof(sigma)))`.
`N` must be an `Integer` with `N >= 2`, since the variance cannot be estimated from a single
value; otherwise an `ArgumentError` is thrown.
`rng` specifies the Random Number Generator, which defaults to `Random.default_rng()`.

It returns the tuple `(mean, var)` with the observed mean and (unbiased, ``1/(N-1)``) variance.
If `data` is set to `true`, it returns `(mean, var, x)`, where `x` is the vector of drawn data.
"""
function gen_data(mu::T, sigma::S; N::Integer=1000, data=false, rng::AbstractRNG = Random.default_rng()) where {T<:Real,S<:Real}
    __validate_N(N, 2, "to estimate the variance")
    __validate_sigma(sigma)
    U = float(promote_type(T,S))
    aux = randn(rng,U,N)
    for i in eachindex(aux)
        aux[i] = aux[i]*sigma+mu;
    end
    mean =  sum(aux)/N;
    var = sum((aux[i]-mean)^2 for i in eachindex(aux))/(N-1);
    return data ? (mean,var,aux) : (mean,var)
end

@doc raw"""
    gen_cov_data(mu, cov; N=1000, data=false, rng::AbstractRNG = Random.default_rng())

It draws `N` vectors of length `length(mu)` from the Multivariate Normal Distribution
``\mathcal{N}(\vec x,\vec\mu,\Sigma)``, with ``\vec\mu`` = `mu` and ``\Sigma`` = `cov`.
`mu` can be any array with `Real` elements (it is read in linear order, as `vec(mu)`);
`cov` must be a positive definite matrix with floating-point elements
(`AbstractMatrix{<:AbstractFloat}`), since it is factorised with a Cholesky decomposition, or a
multiple of the identity such as `LinearAlgebra.I` or `2.0I`, which is expanded to a
`length(mu)×length(mu)` matrix. A `DimensionMismatch` is thrown unless `cov` is a
`length(mu)×length(mu)` matrix.
`N` must be an `Integer` with `N >= 2`, since the covariance cannot be estimated from a single
vector; otherwise an `ArgumentError` is thrown.

It returns the tuple `(mean, C)`, where `mean` is the observed mean as a vector of length
`length(mu)` and `C` is the observed (unbiased) covariance matrix. If `data` is set to `true`,
it returns `(mean, C, x)`, where `x` is the `length(mu)×N` matrix of drawn data (one vector per column).
"""
function gen_cov_data(mu::AbstractArray{T}, cov::AbstractMatrix{S}; data=false, N::Integer=1000, rng::AbstractRNG = Random.default_rng()) where {T<:Real,S<:AbstractFloat}
    __validate_mu_cov(mu, cov)
    __validate_N(N, 2, "to estimate the covariance")
    U = float(promote_type(T,S))
    m = vec(mu)
    np = length(m)
    L = LinearAlgebra.cholesky(cov).L;
    aux = randn(rng,U,np,N)
    temp = Vector{U}(undef,np)
    for j in axes(aux,2)
        LinearAlgebra.mul!(temp,L,view(aux,:,j))
        aux[:,j] .= temp .+ m
    end
    mean = vec(sum(aux,dims=2))./N
    C= zeros(U,np,np)
    for i in 1:np, j in 1:np
         C[i,j]=sum((aux[i,t]-mean[i])*(aux[j,t]-mean[j]) for t in 1:N)/(N-1)
    end

    return data ? (mean,C,aux) : (mean,C)
end

gen_cov_data(mu::AbstractArray{<:Real}, cov::LinearAlgebra.UniformScaling{<:Real}; kwargs...) =
    gen_cov_data(mu, __dense_cov(mu, cov); kwargs...)

@doc raw"""
    random_walk(mu; sigma=1, N=1000, rng::AbstractRNG = Random.default_rng())

It generates a random walk of length `N` that stays within `sigma` of `mu`. The walk starts at
`x[1] = mu`. At each following step a proposal `x[i-1] + sigma*z` is drawn, with `z` from the
Standard Normal Distribution ``\mathcal{N}(x,0,1)``, i.e. each step is drawn from ``\mathcal{N}(x,0,\sigma^2)``.
If the proposal satisfies `abs(x[i] - mu) <= sigma` it is accepted, otherwise it is rejected and the
previous value is repeated, `x[i] = x[i-1]`. Hence every value lies in `[mu - sigma, mu + sigma]`,
and consecutive values are often equal.

`N` must be an `Integer` with `N >= 1` and `sigma` must be non-negative, otherwise an
`ArgumentError` is thrown. The default `sigma`
is one in the floating-point type of `mu`, so the result has type
`float(promote_type(typeof(mu), typeof(sigma)))` (e.g. `Float32` for `random_walk(1f0)`).
It returns a vector of length `N` with the generated data.
"""
function random_walk(mu::T; sigma::S=one(float(T)), N::Integer=1000, rng::AbstractRNG = Random.default_rng()) where {T <: Real, S <: Real}
    __validate_N(N, 1, "to generate a random walk")
    __validate_sigma(sigma)
    U = float(promote_type(T,S))
    x = zeros(U,N);
    x[1] = mu
    for i in 2:N
        x[i] = x[i-1] + randn(rng, U)*sigma
        if abs(x[i] - mu) > sigma
            x[i] = x[i-1]
        end
    end
    return x
end

__get_function(x) = k-> x
__get_function(x::AbstractArray) = k-> x[k]

function __validate_tau_and_lambda(tau::AbstractArrayOrScalar{<:Real}, lambda::AbstractArray{<:Real})
    length(tau) == length(lambda) || throw(DimensionMismatch("tau and lambda have incompatible dimensions"))
    all(>=(0),tau) || throw(ArgumentError("all elements in tau must be non-negative"))
    all(!iszero,lambda) || throw(ArgumentError("all elements in lambda must be non-zero"))
    nothing
end

function __validate_tau_and_lambda(tau::AbstractArrayOrScalar{<:Real}, lambda::Real)
    all(>=(0),tau) || throw(ArgumentError("all elements in tau must be non-negative"))
    lambda!=0 || throw(ArgumentError("lambda must be non-zero"))
    nothing
end

# Default mode amplitude 1/sqrt(length(tau)), in the floating-point type of tau.
__default_lambda(tau) = (F = float(eltype(tau)); one(F) / sqrt(F(length(tau))))

@doc raw"""
    gen_series!(dt, tau [,lambda]; sigma=1, rng::AbstractRNG = Random.default_rng())

It generates a Monte Carlo series of length `length(dt)` with zero mean, with autocorrelations
defined by `tau` and `lambda`, and stores it in `dt` (overwriting its content). `sigma` is the
standard deviation of the innovations of each mode and must be non-negative; its default is one
in the floating-point type of `dt`, `tau` and `lambda`, so that `Float32` input is not promoted.
`dt` must be a non-empty array with floating-point elements (`AbstractArray{<:AbstractFloat}`);
an empty `dt` or a negative `sigma` throw an `ArgumentError`. It returns `dt`.

`tau` (the autocorrelation times ``\tau_k``) and `lambda` (the mode amplitudes ``\lambda_k``) can each be
a scalar or an array. All elements of `tau` must be non-negative; `tau = 0` gives an uncorrelated mode.
All elements of `lambda` must be non-zero, and an array `lambda` must have the same length as `tau`;
a scalar `lambda` is used for every mode. If `lambda` is not given, then
``\lambda_k = 1/\sqrt{N_\tau}`` with ``N_\tau`` = `length(tau)` is assumed.
Invalid `tau` or `lambda` throw an `ArgumentError` or a `DimensionMismatch`.
The variance of the series is ``\sigma^2\sum_k\lambda_k^2``, so it equals ``\sigma^2`` only
if ``\sum_k \lambda_k^2 = 1`` (true for the default `lambda`).
"""
function gen_series!(dt::AbstractArray{T},tau::AbstractArrayOrScalar{S},lambda::AbstractArrayOrScalar{V}; sigma::R=one(float(promote_type(T,S,V))), rng::AbstractRNG = Random.default_rng()) where {T<:AbstractFloat, S<:Real,V<:Real,R<:Real}
    isempty(dt) && throw(ArgumentError("dt must not be empty"))
    __validate_sigma(sigma)
    __validate_tau_and_lambda(tau,lambda)
    U = float(promote_type(T,S,V,R))
    N=length(dt)
    nu = zeros(U,N)
    dt .= zero(U)
    _lambda = __get_function(lambda)
    for (k,t) in enumerate(tau)
        ap = iszero(t) ? zero(U) : exp(-one(U)/t)
        nu[1] = randn(rng,U)*sigma
        dt[1] += _lambda(k)*nu[1]
        for i in 2:N
            nu[i] = sqrt(one(U)-ap^2)*randn(rng,U)*sigma + ap*nu[i-1]
            dt[i]+= _lambda(k)*nu[i]
        end
    end
    return dt
end

gen_series!(dt::AbstractArray{T}, tau::AbstractArrayOrScalar{S}; sigma::Real=one(float(promote_type(T,S))), rng::AbstractRNG = Random.default_rng()) where {T<:AbstractFloat,S<:Real} =
    gen_series!(dt, tau, __default_lambda(tau), sigma=sigma, rng=rng)

@doc raw"""
    gen_series(mu, tau [,lambda]; N=1000, sigma=1, rng::AbstractRNG = Random.default_rng())

It generates a Monte Carlo series of length `N` with mean `mu`, with autocorrelations defined by `tau`
and `lambda` (see [`gen_series!`](@ref)). `sigma` is the standard deviation of the innovations of
each mode and must be non-negative; its default is one in the floating-point type of `mu`, `tau`
and `lambda`, so that `Float32` input gives a `Float32` series. `N` must be an `Integer` with
`N >= 1`. Invalid `N` or `sigma` throw an `ArgumentError`. It returns the generated series as a vector.

`tau` (the autocorrelation times ``\tau_k``) and `lambda` (the mode amplitudes ``\lambda_k``) can each be
a scalar or an array. All elements of `tau` must be non-negative; `tau = 0` gives an uncorrelated mode.
All elements of `lambda` must be non-zero, and an array `lambda` must have the same length as `tau`;
a scalar `lambda` is used for every mode. If `lambda` is not given, then
``\lambda_k = 1/\sqrt{N_\tau}`` with ``N_\tau`` = `length(tau)` is assumed.
Invalid `tau` or `lambda` throw an `ArgumentError` or a `DimensionMismatch`.
The variance of the series is ``\sigma^2\sum_k\lambda_k^2``, so it equals ``\sigma^2`` only
if ``\sum_k \lambda_k^2 = 1`` (true for the default `lambda`).
"""
function gen_series(mu::T, tau::AbstractArrayOrScalar{S}; N::Integer=1000, sigma::V=one(float(promote_type(T,S))), rng::AbstractRNG = Random.default_rng()) where {T<:Real,S<:Real,V<:Real}
    __validate_N(N, 1, "to generate a series")
    U = float(promote_type(T,S,V))
    dt = zeros(U,N)
    gen_series!(dt,tau,sigma=sigma,rng=rng)
    return dt.+ mu
end

function gen_series(mu::T,tau::AbstractArrayOrScalar{S},lambda::AbstractArrayOrScalar{R}; sigma::V=one(float(promote_type(T,S,R))), N::Integer=1000, rng::AbstractRNG = Random.default_rng()) where {T<:Real,S<:Real,R<:Real,V<:Real}
    __validate_N(N, 1, "to generate a series")
    U = float(promote_type(T,S,R,V))
    dt =zeros(U,N);
    gen_series!(dt,tau,lambda,sigma=sigma,rng=rng)
    return dt.+mu
end

@doc raw"""
    gen_cov_series(mu, cov, tau [,lambda]; N=1000, rng::AbstractRNG = Random.default_rng())

It generates `length(mu)` Monte Carlo series of length `N`, with mean `mu`, covariance `cov` and
autocorrelations defined by `tau` and `lambda`. Each component is first generated as an
independent series with `sigma = 1` (see [`gen_series!`](@ref)); then, at each Monte Carlo time,
the components are mixed with the Cholesky factor ``L`` of `cov` (``\Sigma = LL^T``) and shifted by `mu`.
All components share the same `tau` and `lambda`.

`mu` can be any array with `Real` elements (it is read in linear order, as `vec(mu)`).
`cov` must be a positive definite matrix with floating-point elements
(`AbstractMatrix{<:AbstractFloat}`), or a multiple of the identity such as `LinearAlgebra.I` or
`2.0I`, which is expanded to a `length(mu)×length(mu)` matrix. A `DimensionMismatch` is thrown
unless `cov` is a `length(mu)×length(mu)` matrix.
`N` must be an `Integer` with `N >= 1`, otherwise an `ArgumentError` is thrown.
The covariance of the result is `cov` only if ``\sum_k \lambda_k^2 = 1`` (true for the default
`lambda`); in general it is `cov * sum(lambda.^2)`. The rules for `tau` and `lambda` are the same as
in [`gen_series!`](@ref).

It returns a `length(mu)×N` matrix: row `i` is the series of the `i`-th component.
"""
function gen_cov_series(mu::AbstractArray{T}, cov::AbstractMatrix{S}, tau::AbstractArrayOrScalar{V},lambda::AbstractArrayOrScalar{R}; N::Integer=1000, rng::AbstractRNG = Random.default_rng()) where {T<:Real,S<:AbstractFloat,V<:Real,R<:Real}
    __validate_mu_cov(mu, cov)
    __validate_N(N, 1, "to generate a series")
    U = float(promote_type(S,T,V,R))
    m = vec(mu)
    np = length(m)
    res = zeros(U,np,N);
    L = LinearAlgebra.cholesky(cov).L;
    temp = Vector{U}(undef,np)
    for i in 1:np
        gen_series!(view(res,i,:),tau,lambda,sigma=one(U),rng=rng)
    end
    for j in axes(res,2)
        LinearAlgebra.mul!(temp,L,view(res,:,j))
        res[:,j] .= temp .+ m
    end
    return res;
end

gen_cov_series(mu::AbstractArray{<:Real},cov::AbstractMatrix{<:AbstractFloat}, tau::AbstractArrayOrScalar{<:Real}; N::Integer=1000, rng::AbstractRNG = Random.default_rng())=
    gen_cov_series(mu,cov,tau,__default_lambda(tau),rng=rng,N=N)

gen_cov_series(mu::AbstractArray{<:Real}, cov::LinearAlgebra.UniformScaling{<:Real}, args...; kwargs...) =
    gen_cov_series(mu, __dense_cov(mu, cov), args...; kwargs...)

@doc raw"""
    real_taui(tau [,lambda])

It returns the true integrated autocorrelation time ``\tau_{\rm int}`` associated to the
autocorrelation function defined by `tau` and `lambda`,
```math
\tau_{\rm int} = \frac{1}{2} + \frac{\sum_k \lambda_k^2 / (e^{1/\tau_k} - 1)}{\sum_k \lambda_k^2},
```
where a mode with ``\tau_k = 0`` contributes zero. The result does not depend on the normalisation
of `lambda`. `tau` and `lambda` follow the same rules as in [`gen_series!`](@ref); if `lambda` is
not given, then ``\lambda_k = 1/\sqrt{N_\tau}`` is assumed.
"""
function real_taui(tau::AbstractArrayOrScalar{T}, lambda::AbstractArrayOrScalar{R}) where {T<:Real,R<:Real}
    __validate_tau_and_lambda(tau,lambda)
    U = float(promote_type(T,R))
    aux = zero(U)
    s = zero(U)
    get_lambda = __get_function(lambda)
    for (i,t) in enumerate(tau)
        ap = iszero(t) ? zero(U) : exp(-one(U)/t)
        aux +=  get_lambda(i)^2 / (one(U) / ap - one(U))
        s += get_lambda(i)^2
    end
    return one(U)/2 + aux/s
end

real_taui(tau::AbstractArrayOrScalar{<:Real}) = real_taui(tau, __default_lambda(tau))

@doc raw"""
    to_cov(corr, sigma)

It returns the covariance matrix given the correlation matrix `corr` and the standard deviations `sigma`,
i.e. `cov[i,j] = corr[i,j]*sigma[i]*sigma[j]`. Note that `sigma` holds standard deviations, not variances.
`corr` and `sigma` must have floating-point elements; the result has their promoted element type.
"""
function to_cov(corr::AbstractMatrix{T},sigma::AbstractVector{S}) where {T<:AbstractFloat,S<:AbstractFloat}
    cov = similar(corr, promote_type(T,S))
    for C in CartesianIndices(corr)
        i,j = Tuple(C)
        cov[C] = corr[C]*sigma[i]*sigma[j]
    end
    return cov
end

@doc raw"""
    to_corr(cov)

It returns the correlation matrix associated to the covariance matrix `cov`,
i.e. `corr[i,j] = cov[i,j]/sqrt(cov[i,i]*cov[j,j])`. `cov` must have floating-point elements;
the result has the same element type as `cov`.
"""
function to_corr(cov::AbstractMatrix{<:AbstractFloat})
    corr = similar(cov)
    for C in CartesianIndices(cov)
        i,j = Tuple(C)
        corr[C] = cov[C]/sqrt(cov[i,i]*cov[j,j])
    end
    return corr
end


export gen_data,gen_cov_data,random_walk,gen_series!,gen_series,gen_cov_series,real_taui, to_cov, to_corr

end
