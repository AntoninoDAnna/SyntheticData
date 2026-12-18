module SyntheticData
import LinearAlgebra
using Random

const AbstractArrayOrScalar{T} = Union{AbstractArray{T},T}

@doc raw"""
    gen_data(mu::T, sigma::S; N=1000,data=false, rng::AbstractRNG = Random.default_rng()) where {T<:Real, S<:Real}

It draws `N` random number from the Normal Distribution \mathcal{N}(x,`mu`, `sigma`^2). `rng` specificy the Random Number Generator, which default to `Random.default_rng()`. It returns the observed mean and variance. If `data` is set to `true`, it returns the drawn data.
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
    gen_cov_data(mu, cov;N=1000, data=false, rng::AbstractRNG = Random.default_rng())

 It draws `N` vectors of length `length(mu)` from the  Multivariate Normal Distribution \mathcal{N}(x,`mu`,`cov`). It returns the observed mean and covariance matrix. If `data` is set to `true`, it returns the drawn data.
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
    random_walk(mean; tol = 1.0, N=1000, rng::AbstractRNG = Random.default_rng())

It generates a random walk of length `N` that stays within `tol` of `mean`. The walk starts at
`x[1] = mean`. At each following step a proposal `x[i-1] + tol*z` is drawn, with `z` from the
Standard Normal Distribution ``\mathcal{N}(x,0,1)``, i.e. each step is drawn from ``\mathcal{N}(x,0,`tol`^2)``.
If the proposal satisfies `abs(x[i] - mean) <= tol` it is accepted, otherwise it is rejected and the
previous value is repeated, `x[i] = x[i-1]`. It returns a vector with the generated data.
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
    lambda!=0 || throw(ArgumentError("lambda must non-zero"))
    nothing
end

@doc raw"""
    gen_series!(dt,tau [,lambda]; N=1000, sigma=1.0, rng::AbstractRNG = Random.default_rng())

 It generates a Monte Carlo series of length `N`, with autocorrelations defined by `tau` and `lambda`. The resulting series is stored in `dt`. If `lambda` is not given, then `lambda` = 1/\sqrt{length(tau)}` is assumed.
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
end

gen_series!(dt::AbstractArray{<:Real}, tau::AbstractArrayOrScalar{<:Real};  sigma::Real = 1.0, rng::AbstractRNG = Random.default_rng()) =
    gen_series!(dt, tau, one(eltype(tau)) / convert(eltype(tau),sqrt(length(tau))), sigma=sigma, rng=rng)
@doc raw"""
    gen_series(mu, tau[, lambda]; N=1000, sigma, rng::AbstractRNG = Random.default_rng())

It generates a Monte Carlo Series of length `N` with autocorrelations defined by `tau` and `lambda`. If `lambda` is not given, then `lambda = 1/\sqrt{length(tau)}` is assumed. It returns the Monte Carlo series generated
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
    gen_cov_series(mu, cov, tau[, lambda]; N=1000, rng::AbstractRNG = Random.default_rng())

t generates `length(mu)` Monte Carlo series of length `N` with autocorrelations defined by `tau` and `lambda` and covariance defined by `cov`. If `lambda` is not given, then `lambda = 1/\sqrt{length(tau)}` is assumed. It returns the Monte Carlo series generated.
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

It returns the true `\tau_{\rm int}` associate to the autocorrelation function defined by `tau` and `lambda`. If `lambda` is not given, then `lambda = 1/\sqrt{length(tau)}` is assumed.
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

real_taui(tau::AbstractArrayOrScalar{T}) where T<:Real = real_taui(tau, one(T) / convert(T,sqrt(length(tau))))

@doc raw"""
     to_cov(corr,sigma)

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

It returns the correlation matrix associated to the covariance matrix `cov`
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
