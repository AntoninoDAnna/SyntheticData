module SyntheticData
import LinearAlgebra
using Random

const AbstractArrayOrScalar{T} = Union{AbstractArray{T},T}

@doc raw"""
    gen_data(mu, sigma; N=1000, data=false, rng::AbstractRNG = Random.default_rng())

It draws `N` random numbers from the Normal Distribution ``\mathcal{N}(x,\mu,\sigma^2)``, with
``\mu`` = `mu` and ``\sigma`` = `sigma` (a standard deviation). `mu` and `sigma` can be any `Real`;
the data are generated in `float(promote_type(typeof(mu), typeof(sigma)))`.
`rng` specifies the Random Number Generator, which defaults to `Random.default_rng()`.

It returns the tuple `(mean, var)` with the observed mean and (unbiased, ``1/(N-1)``) variance.
If `data` is set to `true`, it returns `(mean, var, x)`, where `x` is the vector of drawn data.
"""
function gen_data(mu::T, sigma::S; N=1000, data=false, rng::AbstractRNG = Random.default_rng()) where {T<:Real,S<:Real}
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
`mu` can have any `Real` element type; `cov` must be a positive definite matrix with
floating-point elements (`AbstractMatrix{<:AbstractFloat}`), since it is factorised with a
Cholesky decomposition. A `DimensionMismatch` is thrown if `length(mu) != size(cov,1)`.

It returns the tuple `(mean, C)`, where `mean` is the observed mean as a `length(mu)×1` matrix and
`C` is the observed (unbiased) covariance matrix. If `data` is set to `true`, it returns
`(mean, C, x)`, where `x` is the `length(mu)×N` matrix of drawn data (one vector per column).
"""
function gen_cov_data(mu::AbstractArray{T}, cov::AbstractMatrix{S}; data=false, N::Int=1000, rng::AbstractRNG = Random.default_rng()) where {T<:Real,S<:AbstractFloat}
    U = float(promote_type(T,S))
    length(mu) == size(cov,1) || throw(DimensionMismatch("mu and cov have incompatible dimensions."))
    L = LinearAlgebra.cholesky(cov).L;
    aux = randn(rng,U,length(mu),N)
    temp = similar(mu,U)
    for j in axes(aux,2)
        LinearAlgebra.mul!(temp,L,view(aux,:,j))
        aux[:,j] .= temp .+mu
    end
    mean = sum(aux,dims=2)./N
    C= zeros(U,length(mu),length(mu))
    for i in eachindex(mu), j in eachindex(mu)
         C[i,j]=sum((aux[i,t]-mean[i])*(aux[j,t]-mean[j]) for t in 1:N)/(N-1)
    end

    return data ? (mean,C,aux) : (mean,C)
end

@doc raw"""
    random_walk(mean; tol=1.0, N=1000, rng::AbstractRNG = Random.default_rng())

It generates a random walk of length `N` that stays within `tol` of `mean`. The walk starts at
`x[1] = mean`. At each following step a proposal `x[i-1] + tol*z` is drawn, with `z` from the
Standard Normal Distribution ``\mathcal{N}(x,0,1)``, i.e. each step is drawn from ``\mathcal{N}(x,0,`tol`^2)``.
If the proposal satisfies `abs(x[i] - mean) <= tol` it is accepted, otherwise it is rejected and the
previous value is repeated, `x[i] = x[i-1]`. Hence every value lies in `[mean - tol, mean + tol]`,
and consecutive values are often equal. It returns a vector of length `N` with the generated data,
of type `float(promote_type(typeof(mean), typeof(tol)))`.
"""
function random_walk(mean::T; tol::S=1.0, N=1000, rng::AbstractRNG = Random.default_rng()) where {T <: Real, S <: Real}
    U = float(promote_type(T,S))
    x = zeros(U,N);
    x[1] = mean
    for i in 2:N
        x[i] = x[i-1] + randn(rng, U)*tol
        if abs(x[i] - mean) > tol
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
    lambda!=0 || throw(ArgumentError("lambda must be  non-zero"))
    nothing
end

@doc raw"""
    gen_series!(dt, tau [,lambda]; sigma=1.0, rng::AbstractRNG = Random.default_rng())

It generates a Monte Carlo series of length `length(dt)` with zero mean, with autocorrelations
defined by `tau` and `lambda`, and stores it in `dt` (overwriting its content). `sigma` is the
standard deviation of the innovations of each mode. It returns `nothing`.

`tau` (the autocorrelation times ``\tau_k``) and `lambda` (the mode amplitudes ``\lambda_k``) can each be
a scalar or an array. All elements of `tau` must be non-negative; `tau = 0` gives an uncorrelated mode.
All elements of `lambda` must be non-zero, and an array `lambda` must have the same length as `tau`;
a scalar `lambda` is used for every mode. If `lambda` is not given, then
``\lambda_k = 1/\sqrt{N_\tau}`` with ``N_\tau`` = `length(tau)` is assumed.
Invalid `tau` or `lambda` throw an `ArgumentError` or a `DimensionMismatch`.
The variance of the series is ``\sigma^2\sum_k\lambda_k^2``, so it equals ``\sigma^2`` only
if ``\sum_k \lambda_k^2 = 1`` (true for the default `lambda`).
"""
function gen_series!(dt::AbstractArray{T},tau::AbstractArrayOrScalar{S},lambda::AbstractArrayOrScalar{V}; sigma::R=1.0, rng::AbstractRNG = Random.default_rng()) where {T<:Real, S<:Real,V<:Real,R<:Real}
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

gen_series!(dt::AbstractArray{<:Real}, tau::AbstractArrayOrScalar{<:Real};  sigma::Real = 1.0, rng::AbstractRNG = Random.default_rng()) =
    gen_series!(dt, tau, one(eltype(tau)) / convert(float(eltype(tau)),sqrt(length(tau))), sigma=sigma, rng=rng)
@doc raw"""
    gen_series(mu, tau [,lambda]; N=1000, sigma=1.0, rng::AbstractRNG = Random.default_rng())

It generates a Monte Carlo series of length `N` with mean `mu`, with autocorrelations defined by `tau`
and `lambda` (see [`gen_series!`](@ref)). `sigma` is the standard deviation of the innovations of
each mode. It returns the generated series as a vector.

`tau` (the autocorrelation times ``\tau_k``) and `lambda` (the mode amplitudes ``\lambda_k``) can each be
a scalar or an array. All elements of `tau` must be non-negative; `tau = 0` gives an uncorrelated mode.
All elements of `lambda` must be non-zero, and an array `lambda` must have the same length as `tau`;
a scalar `lambda` is used for every mode. If `lambda` is not given, then
``\lambda_k = 1/\sqrt{N_\tau}`` with ``N_\tau`` = `length(tau)` is assumed.
Invalid `tau` or `lambda` throw an `ArgumentError` or a `DimensionMismatch`.
The variance of the series is ``\sigma^2\sum_k\lambda_k^2``, so it equals ``\sigma^2`` only
if ``\sum_k \lambda_k^2 = 1`` (true for the default `lambda`).
"""
function gen_series(mu::T, tau::AbstractArrayOrScalar{S}; N::Int64=1000,sigma::V=1.0, rng::AbstractRNG = Random.default_rng()) where {T<:Real,S<:Real,V<:Real}
    U = float(promote_type(T,S,V))
    dt = zeros(U,N)
    gen_series!(dt,tau,sigma=sigma,rng=rng)
    return dt.+ mu
end

function gen_series(mu::T,tau::AbstractArrayOrScalar{S},lambda::AbstractArrayOrScalar{R};sigma::V = 1.0, N::Int64=1000, rng::AbstractRNG = Random.default_rng()) where {T<:Real,S<:Real,R<:Real,V<:Real}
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

`cov` must be a positive definite matrix with floating-point elements
(`AbstractMatrix{<:AbstractFloat}`); a `DimensionMismatch` is thrown if `length(mu) != size(cov,1)`.
The covariance of the result is `cov` only if ``\sum_k \lambda_k^2 = 1`` (true for the default
`lambda`); in general it is `cov * sum(lambda.^2)`. The rules for `tau` and `lambda` are the same as
in [`gen_series!`](@ref).

It returns a `length(mu)×N` matrix: row `i` is the series of the `i`-th component.
"""
function gen_cov_series(mu::AbstractVector{T}, cov::AbstractMatrix{S}, tau::AbstractArrayOrScalar{V},lambda::AbstractArrayOrScalar{R}; N=1000, rng::AbstractRNG = Random.default_rng()) where {T<:Real,S<:AbstractFloat,V<:Real,R<:Real}
    length(mu) == size(cov,1) || throw(DimensionMismatch("mu and cov have incompatible dimensions."))
    U = float(promote_type(S,T,V,R))
    np = length(mu)
    res = zeros(U,np,N);
    L = LinearAlgebra.cholesky(cov).L;
    temp = similar(mu,U)
    for i in 1:np
        gen_series!(view(res,i,:),tau,lambda,sigma=one(U),rng=rng)
    end
    for j in axes(res,2)
        LinearAlgebra.mul!(temp,L,view(res,:,j))
        res[:,j] .= temp .+mu
    end
    return res;
end

gen_cov_series(mu::AbstractVector{<:Real},cov::AbstractMatrix{<:AbstractFloat}, tau::AbstractArrayOrScalar{<:Real}; N =1000, rng::AbstractRNG = Random.default_rng())=
    gen_cov_series(mu,cov,tau,one(eltype(tau))/convert(eltype(tau),sqrt(length(tau))),rng=rng,N=N)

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

real_taui(tau::AbstractArrayOrScalar{T}) where T<:Real = real_taui(tau, one(T) / convert(float(T),sqrt(length(tau))))
@doc raw"""
    to_cov(corr, sigma)

It returns the covariance matrix given the correlation matrix `corr` and the standard deviations `sigma`,
i.e. `cov[i,j] = corr[i,j]*sigma[i]*sigma[j]`. Note that `sigma` holds standard deviations, not variances.
"""
function to_cov(corr,sigma)
    cov = similar(corr)
    for C in CartesianIndices(corr)
        i,j = Tuple(C)
        cov[C] = corr[C]*sigma[i]*sigma[j]
    end
    return cov
end

@doc raw"""
    to_corr(cov)

It returns the correlation matrix associated to the covariance matrix `cov`,
i.e. `corr[i,j] = cov[i,j]/sqrt(cov[i,i]*cov[j,j])`. The result has the same element type as `cov`.
"""
function to_corr(cov)
    corr = similar(cov)
    for C in CartesianIndices(cov)
        i,j = Tuple(C)
        corr[C] = cov[C]/sqrt(cov[i,i]*cov[j,j])
    end
    return corr
end


export gen_data,gen_cov_data,random_walk,gen_series!,gen_series,gen_cov_series,real_taui, to_cov, to_corr

end
