function Algebra.solve!(
  x::Distributed.AbstractParamPVector,
  ls::Union{GMRESSolver,FGMRESSolver},
  A::Distributed.AbstractParamPSparseMatrix,
  b::Distributed.AbstractParamPVector
  )

  x_fixed = allocate_in_domain(A)
  fill!(x_fixed,zero(eltype(x_fixed)))

  A_item = testitem(A)
  ss = symbolic_setup(ls,A_item)
  # A fresh numerical setup for every parameter. `numerical_setup!` would not do: the
  # BlockTriangularSolver only refreshes NonlinearSystemBlocks (and only through the
  # methods taking `x`), so with LinearSystemBlocks the preconditioner would keep the LU
  # factors and off-diagonal blocks of the first parameter for the whole batch
  ns = nothing
  for i in param_eachindex(x_fixed)
    Ai = param_getindex(A,i)
    xi = param_getindex(x_fixed,i)
    bi = param_getindex(b,i)
    # release the LU factors of the previous parameter before computing new ones: they
    # live in UMFPACK (C) memory, invisible to the GC heuristics, and would otherwise pile
    # up on the main rank (~25GB per parameter for Yago)
    ns = nothing; GC.gc()
    ns = numerical_setup(ss,Ai,xi)
    solve!(xi,ns,bi)
    _refine!(xi,ns,Ai,bi)
  end
  copy!(x,x_fixed)
  ns
end

# Iterative refinement, reusing the setup (LU factors) of the solve. (F)GMRES stops on the
# residual estimated by its recurrence, but with very stiff beams/plates (Liu, Yago) the
# true residual is orders of magnitude larger (finished_flag then reports
# SOLVER_DIVERGED_BREAKDOWN): the solution of Liu's problem was off by up to 12% on the beam.
# Corrections are added as long as they reduce the true residual, until it stagnates
function _refine!(x,ns,A,b;maxiter=5)
  r = similar(b)
  residual!(r,y) = (mul!(r,A,y); r .= b .- r; real(norm(r)))
  β = residual!(r,x)
  for _ in 1:maxiter
    iszero(β) && break
    d = similar(x)
    fill!(d,zero(eltype(d)))
    solve!(d,ns,r)
    d .= x .+ d
    βnew = residual!(r,d)
    βnew < β || break
    copy!(x,d)
    stagnated = βnew > β/2
    β = βnew
    stagnated && break
  end
  return x
end

# when set, every POD appends its singular values here (see `_record_pods`), in call order
const _POD_LOG = Base.ScopedValues.ScopedValue{Union{Nothing,Vector{Vector{Float64}}}}(nothing)

function _log_pod(usv)
  log = _POD_LOG[]
  isnothing(log) || push!(log,collect(Float64,usv[2]))
  return usv
end

function _record_pods(f)
  log = Vector{Float64}[]
  out = Base.ScopedValues.with(f,_POD_LOG => log)
  return out,log
end

# The PODs are logged where GridapROMs calls `tpod`, rather than by redefining
# `tpod(::PSVDRank,...)`: GridapROMs already defines those methods, and overwriting them
# makes the precompilation of VLFSROM fail. These are more specific methods of the
# same functions, with the same bodies.
#
# They reseed the global RNG right before calling `tpod` (randomised `LowRankApprox.psvd`,
# a different basis on every run otherwise) - the same pattern GridapROMs.Distributed
# already uses (`seed!(1234)` before a randomised `ttsvd_loop`, see the comment below) for
# the same reason. For the periodic/transient FSI cases, the offline-trained basis routinely
# contains a near-singular direction (tiny singular value of the reduced Jacobian), and
# re-running the SAME tf/IC/norm config with an unseeded randomised SVD gave wildly different
# online errors on that one direction (observed: same config, same tf, field-3 error 2.91
# then 1.67 on consecutive runs) - i.e. the online accuracy was dominated by offline SVD
# randomness, not by tf/IC/norm. Reseeding removes that confound so results are reproducible
# and attributable to an actual cause. (`_replicated_tpod`, exact SVD, was tried first but
# the different rank/cell-selection it picked triggered an unrelated triangulation-glue
# assertion deep in hyperreduction's integration-domain construction - reseeding instead
# keeps the existing, already-working randomised algorithm, just made reproducible)
function RBSteady.reduction(red::PODReduction{PSVDRank},A::AbstractArray,args...)
  Random.seed!(1234)
  U, = _log_pod(tpod(ReductionStyle(red),A,args...))
  return U
end

function RBTransient.tucker_loop(red::PODReduction{PSVDRank},A::AbstractMatrix,args...)
  Random.seed!(1234)
  Ur,Sr,Vr = _log_pod(tpod(ReductionStyle(red),A,args...))
  remainder = Diagonal(Sr)*Vr'
  return Ur,remainder
end

function to_time_domain(x::ConsecutiveParamVector,grid::AbstractVector,ω::AbstractVector)
  fdata = get_all_data(x)
  ns,np = size(fdata)
  @check length(ω) == np "to_time_domain: one ω per parameter is required"
  tdata = similar(fdata,real(eltype(fdata)),(ns,np*length(grid)))
  @inbounds @views for (it,t) in enumerate(grid)
    for ip in 1:np
      factor = cis(-ω[ip]*t)
      for is in 1:ns
        tdata[is,(it-1)*np+ip] = real(fdata[is,ip]*factor)
      end
    end
  end
  return ConsecutiveParamArray(tdata)
end

function to_time_domain(x::PVector,grid::AbstractVector,ω::AbstractVector)
  values = map(v -> to_time_domain(v,grid,ω),partition(x))
  v = PVector(values,partition(axes(x,1)))
  consistent!(v) |> wait
  return v
end

for T in (:BlockParamVector,:BlockPVector)
  @eval function to_time_domain(x::$T,tdomain::AbstractVector,ω::AbstractVector)
    map(b -> to_time_domain(b,tdomain,ω),blocks(x)) |> mortar
  end
end

# k-th time derivative at t0 of the periodic state Re(x̂ e^{-iωt}) reconstructed by
# to_time_domain, i.e. Re((-iωd)^k x̂ e^{-iωt0}), one ω per parameter (column of `x`).
# k = 0,1,2 give the initial displacement, velocity and acceleration that make a time
# march started at t0 consistent with the periodic (Fourier) snapshots. `ωd` is the frequency
# of the time-derivative symbol: ωd = ω for the exact derivative; for a Newmark march
# (γ=1/2,β=1/4) whose discrete periodic state is sought, ωd = (2/dt)tan(ωdt/2)
function periodic_initial_values(x::ConsecutiveParamVector,t0::Real,ω::AbstractVector,k::Integer=0;ωd::AbstractVector=ω)
  fdata = get_all_data(x)
  ns,np = size(fdata)
  @check length(ω) == np == length(ωd) "periodic_initial_values: one ω per parameter is required"
  tdata = similar(fdata,real(eltype(fdata)),(ns,np))
  @inbounds for ip in 1:np
    factor = (-im*ωd[ip])^k*cis(-ω[ip]*t0)
    for is in 1:ns
      tdata[is,ip] = real(fdata[is,ip]*factor)
    end
  end
  return ConsecutiveParamArray(tdata)
end

function periodic_initial_values(x::PVector,t0::Real,ω::AbstractVector,k::Integer=0;ωd::AbstractVector=ω)
  values = map(v -> periodic_initial_values(v,t0,ω,k;ωd),partition(x))
  v = PVector(values,partition(axes(x,1)))
  consistent!(v) |> wait
  return v
end

for T in (:BlockParamVector,:BlockPVector)
  @eval function periodic_initial_values(x::$T,t0::Real,ω::AbstractVector,k::Integer=0;ωd::AbstractVector=ω)
    map(b -> periodic_initial_values(b,t0,ω,k;ωd),blocks(x)) |> mortar
  end
end

function to_time_domain(s::AbstractSnapshots,tdomain::AbstractVector,ω::AbstractVector,uhs0::Tuple)
  t0,grid... = tdomain
  r = get_realisation(s)
  us0 = ()
  for uh0 in uhs0
    us0 = (us0...,RBTransient._initial_free_values(uh0(r)))
  end
  Snapshots(
    to_time_domain(get_param_data(s),grid,ω),
    us0,get_dof_map(s),
    TransientRealisation(r,grid,t0),
  )
end

# Empty hyper-reduction of a multi-field residual/Jacobian with distributed blocks:
# GridapROMs builds it with `map(EmptyInterpolation,blocks)`, but `EmptyInterpolation` is a
# concrete (singleton) type, so the result of the map is asserted to contain
# `EmptyInterpolation`s, while the distributed method returns `DistributedInterpolation`s:
# TypeError. The blocks are built here with a function instead of the type. More specific
# method (`BlockProjection` of distributed projections), no overwrite
_distributed_empty_interpolation(a) =
  GridapROMs.Distributed.DistributedInterpolation(map(ai -> EmptyInterpolation(ai),local_views(a)))

function RBSteady.EmptyInterpolation(a::RBSteady.BlockProjection{<:GridapROMs.Distributed.AbstractDistributedProjection})
  RBSteady.BlockInterpolation(map(_distributed_empty_interpolation,a.array))
end

# `num_times(::BlockProjection)` in GridapROMs (RBTransient/Projections.jl) calls `first(a)`,
# but a `BlockProjection` is not iterable (MethodError: no method matching iterate), which
# breaks the time-affine Jacobian hyper-reduction of multi-field problems. Fixed upstream by
# `first(a.array)`. More specific method (blocks of TT projections), no overwrite
function GridapROMs.ParamDataStructures.num_times(a::RBSteady.BlockProjection{<:RBTransient.TransientProjection})
  nt = num_times(first(a.array))
  for ai in a.array
    @check num_times(ai) == nt
  end
  return nt
end

# Petrov-Galerkin test basis (`PetrovTimeDerivative`): the discrete time derivative of a
# temporal basis `a` (Nt × n) is computed by `time_combination` on the Nt × n data stored
# as a ParamArray with Nt "parameters". The time combinations infer the number of
# parameters from the initial conditions (`np = param_length(u0)`, `nt = param_length(u)/np`),
# but GridapROMs builds them with `zero_initial_conditions(c,b)`, i.e. with param length
# Nt: then np = Nt, nt = 1, every time step is read as the first step of a separate
# parameter, and the "derivative" collapses to the scalar multiple a ↦ γ/(βΔt)·a (the test
# space is the trial space, i.e. a Galerkin ROM). Here the zero initial conditions have
# param length 1, so that the Nt columns are the time steps of a single trajectory. More
# specific method (second-order Generalized-α combinations), no overwrite
function RBTransient.discrete_time_derivative(
  a::AbstractMatrix,
  c::GridapROMs.ParamODEs.CombinationOrder{GridapROMs.ParamODEs.GenAlpha2Combination,K};
  orthogonalise=false
  ) where K

  b = GridapROMs.ParamDataStructures.ConsecutiveParamArray(collect(a'))
  n = size(a,2)
  us0 = ntuple(_ -> GridapROMs.ParamDataStructures.ConsecutiveParamArray(zeros(eltype(a),n,1)),
    GridapROMs.ParamODEs.num_initial_conditions(c))
  usx = GridapROMs.ParamODEs.time_combination(c,b,us0)
  ȧ = collect(GridapROMs.ParamDataStructures.get_all_data(usx[K])')
  orthogonalise ? RBSteady.gram_schmidt(ȧ;tol=-1) : ȧ
end

# `_set_initial_condition!(nlop::SpaceTimeParamOperator,s::SpaceTimeSolver)` calls
# `zero_time_combination!(nlop.usx,c,s.us0)`. Its RBParamVector-specific method
# (RBTransient/SpaceTime.jl) is
#     zero_time_combination!(usx::NTuple{M,RBParamVector},c,us0::NTuple{N,RBParamVector}) =
#       zero_time_combination!(map(x -> x.fe_data,usx),c,map(x -> x.fe_data,us0))
# i.e. it combines ONLY `.fe_data` (full-order) with the Newmark formula: `usx[k].data`
# (the reduced coordinates) is never written here, and is left at whatever
# `allocate_time_combination` initialised it to (zero). For a zero initial condition
# (REST) that is accidentally correct; for a nonzero one (e.g. periodic) it leaves
# usx[2]/usx[3].data == 0 while usx[2]/usx[3].fe_data correctly holds the nonzero
# velocity/acceleration combination - confirmed directly on the VLFS problem
# (usx[3].data should be ~24470 if consistent with fe_data, found to be exactly 0.0).
# Project the correct fe_data onto the trial here, so `.data` is consistent with it like
# every other RBParamVector in this pipeline. More specific method (second-order
# Generalized-α only, since that's what this package uses), no overwrite
function RBTransient._set_initial_condition!(
  nlop::RBTransient.SpaceTimeParamOperator,
  s::RBTransient.SpaceTimeSolver{<:GeneralizedAlpha2}
  )

  c = TimeCombination(s)
  zero_time_combination!(nlop.usx,c,s.us0)
  trial = RBSteady._get_trial(nlop)(nlop.r)
  for u in nlop.usx
    RBSteady.project!(u,trial)
  end
  nlop
end

# ---------------------------------------------------------------------------------------
# Lifting of the (μ-dependent) initial conditions, for the Petrov-Galerkin ROM with test
# basis = discrete time derivative of the trial basis. The space-time LHS acts on the
# unknowns with zero initial conditions, so a trial mode that does not start from rest is
# read as a jump at t0, whose (undamped, for γ=1/2) Newmark velocity is a (-1)^n sawtooth.
# We split x_μ = ℓ_μ + x̃_μ, with
#   ℓ_μ(t) = x0(μ) φ0(t) + v0(μ) φ1(t) + a0(μ) φ2(t),   φ0 = w, φ1 = t w, φ2 = t²/2 w,
# w(t) = exp(-(t/τ)^4), so that (φi,φ̇i,φ̈i)(0) = e_i: the μ-dependence is in the spatial
# fields (x0,v0,a0)(μ) only, the time profiles are fixed. x̃_μ has zero initial conditions
# and is smooth at t0; the bases are built from x̃. Since the Newmark combinations are
# linear in (values, initial conditions), the RHS of the x̃ problem is the space-time
# residual of ℓ_μ with initial conditions (x0,v0,a0)(μ), which is obtained by replacing the
# combination of the initial conditions alone (`zero_time_combination!`, used by GridapROMs
# for linear problems both offline, in the residual snapshots, and online) with the full
# combination of (ℓ_μ, initial conditions): no consistency error is introduced
# ---------------------------------------------------------------------------------------

_lift_profiles(t,τ) = (w = exp(-(t/τ)^4); (w,t*w,t^2/2*w))

# ℓ at the time steps `ts` (relative to t0) from the initial conditions (one column per
# parameter): data of size (ns,np*nt), time-major as the transient snapshots
function _lift_data(us0::NTuple{3,ConsecutiveParamVector},ts,τ)
  d = map(get_all_data,us0)
  ns,np = size(d[1])
  L = zeros(eltype(d[1]),ns,np*length(ts))
  @inbounds for (it,t) in enumerate(ts)
    φ = _lift_profiles(t,τ)
    for ip in 1:np
      col = (it-1)*np+ip
      for is in 1:ns
        L[is,col] = φ[1]*d[1][is,ip] + φ[2]*d[2][is,ip] + φ[3]*d[3][is,ip]
      end
    end
  end
  return L
end

# in place: v ← v - ℓ (mode=:subtract) or v ← ℓ (mode=:only)
function _apply_lift!(v::ConsecutiveParamVector,us0::NTuple{3,ConsecutiveParamVector},ts,τ,mode)
  L = _lift_data(us0,ts,τ)
  data = get_all_data(v)
  @check size(data) == size(L) "lift: incompatible snapshots/initial conditions"
  mode === :only ? copyto!(data,L) : (data .-= L)
  return v
end

function _apply_lift!(v::PVector,us0::NTuple{3,PVector},ts,τ,mode)
  map((vi,u0,v0,a0) -> _apply_lift!(vi,(u0,v0,a0),ts,τ,mode),
    partition(v),partition(us0[1]),partition(us0[2]),partition(us0[3]))
  return v
end

for T in (:BlockParamVector,:BlockPVector)
  @eval function _apply_lift!(v::$T,us0::NTuple{3,$T},ts,τ,mode)
    for i in 1:blocklength(v)
      _apply_lift!(blocks(v)[i],map(u -> blocks(u)[i],us0),ts,τ,mode)
    end
    return v
  end
end

"""
    lifted_time_domain(s,tdomain,ω,uhs0,τ;mode=:subtract)

Same as `to_time_domain(s,tdomain,ω,uhs0)`, but the time-domain snapshots are x̃ = x - ℓ
(`mode=:subtract`), or the lift ℓ itself (`mode=:only`), with time scale `τ`; the initial
values stored in the snapshots are always the true (x0,v0,a0)(μ), from which the lifted
RHS is built (see `enable_ic_lift!`)
"""
function lifted_time_domain(s::AbstractSnapshots,tdomain::AbstractVector,ω::AbstractVector,uhs0::Tuple,τ::Real;
  mode=:subtract)

  t0,grid... = tdomain
  r = get_realisation(s)
  us0 = ()
  for uh0 in uhs0
    us0 = (us0...,RBTransient._initial_free_values(uh0(r)))
  end
  values = to_time_domain(get_param_data(s),grid,ω)
  _apply_lift!(values,us0,collect(grid) .- t0,τ,mode)
  Snapshots(values,us0,get_dof_map(s),TransientRealisation(r,grid,t0))
end

const _LIFT_τ = Ref{Union{Nothing,Float64}}(nothing)
const _LIFT_NTS = Set{Int}()

"""
    enable_ic_lift!(τ)

Replaces, at runtime, GridapROMs' combination of the initial conditions alone for the
second-order Generalized-α scheme (`_zero_combination!`) with the combination of the lift
ℓ_μ and of the initial conditions (see `lifted_time_domain`). It overwrites a
GridapROMs method, so it must be called at runtime (from a script), never at
precompilation. It assumes that the time steps of the combined vectors are t0 + n dt,
n = 1,...,nt
"""
# The combination of (ℓ,d0) is linear and ℓ(μ,t) = Σₖ dₖ(μ) φₖ(t), so
#   comb(ℓ;d0)[:,(n,μ)] = Σₖ ψₖ(n) dₖ(μ),   ψₖ = comb(φₖ;eₖ) (scalar time series).
# Computing ψₖ on a single dof avoids the O(ns⋅np⋅nt²) full-history combination kernel.
const _LIFT_Ψ = Dict{Tuple{Any,Int,Float64},Matrix{Float64}}()

function _lift_time_series(c,nt::Int,τ::Float64)
  key = (c,nt,τ)
  haskey(_LIFT_Ψ,key) && return _LIFT_Ψ[key]
  ts = c.combination.dt .* (1:nt)
  Ψ = zeros(nt,3)
  for k in 1:3
    φk = ConsecutiveParamArray(reshape([_lift_profiles(t,τ)[k] for t in ts],1,nt))
    ek = ntuple(j -> ConsecutiveParamArray(fill(Float64(j==k),1,1)),3)
    out = ConsecutiveParamArray(zeros(1,nt))
    GridapROMs.ParamODEs._combination!(out,c,φk,ek)
    Ψ[:,k] = vec(get_all_data(out))
  end
  _LIFT_Ψ[key] = Ψ
  return Ψ
end

function _fill_separable!(ux::ConsecutiveParamVector,Ψ,us0,np,nt)
  data = get_all_data(ux)
  d1,d2,d3 = map(get_all_data,us0)
  @inbounds for it in 1:nt
    ψ1,ψ2,ψ3 = Ψ[it,1],Ψ[it,2],Ψ[it,3]
    for ip in 1:np
      col = (it-1)*np+ip
      @simd for is in axes(data,1)
        data[is,col] = ψ1*d1[is,ip] + ψ2*d2[is,ip] + ψ3*d3[is,ip]
      end
    end
  end
  return data
end

function enable_ic_lift!(τ::Real)
  _LIFT_τ[] = Float64(τ)
  for K in 1:3
    @eval function GridapROMs.ParamODEs._zero_combination!(
      ux::ConsecutiveParamVector,
      c::GridapROMs.ParamODEs.GenAlpha2Strategy{$K},
      us0::NTuple{3,ConsecutiveParamVector}
      )

      τ = _LIFT_τ[]
      np = param_length(us0[1])
      nt = round(Int,param_length(ux)/np)
      if !(nt in _LIFT_NTS)
        push!(_LIFT_NTS,nt)
        println("[lift] combination with nt = ",nt)
      end
      Ψ = _lift_time_series(c,nt,τ)
      _fill_separable!(ux,Ψ,us0,np,nt)
    end
  end
  return nothing
end

# NB: the matrix mul! optimizations for SubSparseMatrix{CSC/CSR} that used to live here are
# now implemented natively in GridapROMs.Distributed (ParamArraysInterface.jl), so they are
# no longer needed (and would conflict as overwrites during precompilation)

# The distributed TT-SVD of GridapROMs computes the temporal core with
# `ttsvd_loop(red_style,...)`, where `red_style` is the whole `TTSVDRanks`, which ends in the
# abstract method `tpod(::TTSVDRanks,...)`: the temporal style `red_style[end]` is used here
# (as in the serial `add_temporal_core!`). GridapROMs.Distributed now has its own native
# `RBSteady.Projection(red::SequentialReduction,s::DistributedTransientSnapshots,args...)`
# (Projections.jl), which would conflict as an overwrite with this one, so it is not
# restored here -- but that native method takes a different approach (seed!(1234) before a
# *randomized* ttsvd_loop, relying on a common seed for cross-rank consistency) from the one
# ROMStudies.jl's own nested-reduction pipeline (_time_core, independent of this method)
# needs: an *exact* SVD, which is what _replicated_tpod below still provides

# POD of a matrix replicated on all the processes (e.g. the temporal coefficients of the
# TT-SVD): the randomised `psvd` would give a different result on every process, since the
# distributed sketches draw one random number per owned row, so that the states of the random
# number generators differ after the first spatial POD even with a common seed. Then the
# temporal cores and the DEIM time indices differ across the processes: wrong ROMs, and an MPI
# error (message sizes) in the online exchange of the hyper-reduced residual. An exact SVD,
# truncated with the same criterion, is deterministic
function _replicated_tpod(style::PSVDRank,A::AbstractMatrix)
  F = svd(Matrix(A))
  k = isempty(F.S) ? 0 : psvdrank(F.S,style.opts)
  return F.U[:,1:k],F.S[1:k],F.V[:,1:k]
end

# Same as above, but X-orthogonal (X symmetric positive definite): whiten by the Cholesky
# factor of X, SVD the whitened matrix exactly, then un-whiten U so that U'XU = I. More
# specific method (`AbstractMatrix` norm matrix), no overwrite
function _replicated_tpod(style::PSVDRank,A::AbstractMatrix,X::AbstractMatrix)
  Xh = cholesky(Symmetric(Matrix(X))).U  # X = Xh'Xh
  F = svd(Matrix(Xh*A))
  k = isempty(F.S) ? 0 : psvdrank(F.S,style.opts)
  U = Xh\F.U[:,1:k]
  return U,F.S[1:k],F.V[:,1:k]
end

# The distributed sketch of the randomised PSVD draws `randn(T)` from the global random
# number generator once per owned row: the sketch then depends on the partition, and the
# generators of the processes drift apart, so that every later randomised (replicated)
# computation differs across processes. Here the weight of a row only depends on its global
# index. More specific method (`order::Int`), no overwrite
#
# The sketch has `_SKETCH_OVERSAMPLING*order` rows. `idfact` (GridapROMs.Distributed) starts
# with `order = 32` and accepts any numerical rank < `order`: with only `order` rows the rank
# can be reached with no oversampling, and the ID selects poor columns. On the Khabakhpasheva
# time problem (order 2, 4 processes) this gave a nearly singular reduced jacobian, and errors
# of 0.21,0.20,0.58 instead of 0.013,0.016,0.012 (serial: 0.012,0.019,0.006). When the sketch
# would have at least as many rows as `A`, the rows of `A` are gathered instead (exact)
const _SKETCH_OVERSAMPLING = 16

function GridapROMs.Distributed._sketch_sprn(A::GenericPMatrix,order::Int)
  T = eltype(A)
  m,n = size(A)
  exact = _SKETCH_OVERSAMPLING*order >= m
  nrows = exact ? max(m,order) : _SKETCH_OVERSAMPLING*order
  contribs = map(own_values(A),row_partition(A)) do Av,row_idxs
    o2g = own_to_global(row_idxs)
    B = zeros(T,nrows,n)
    for (oi,gi) in enumerate(o2g)
      if exact
        @views B[gi,:] .= Av[oi,:]
      else
        bucket = mod(hash(gi),nrows) + 1
        # reproducible across processes, and independent of the bucket
        w = randn(Xoshiro(hash((gi,:w))),T)
        @views B[bucket,:] .+= w.*Av[oi,:]
      end
    end
    B
  end
  reduce(+,contribs)
end

# NB: RBSteady.Projection(red::RBSteady.TTSVDReduction,s::DistributedSnapshots,args...) used
# to be defined here too, but is now native in GridapROMs.Distributed (Projections.jl),
# identical to this one -- removed to avoid an overwrite conflict

# Temporal basis of a hyper-reduction without one (time-affine): it depends on the state
# subspace, not on the format of the spatial basis. With a TT-SVD state (`SequentialProjection`)
# it is the identity temporal core, i.e. every spatial mode is constant in time, so that its
# Galerkin projection uses the TT×TT routines; otherwise it is the Kronecker basis `ones(Nt,1)`.
# More specific methods (`PODProjection`, `TTSVDProjection` with `Array` cores), no overwrite
_build_time_array(::Type{T},a::RBSteady.Projection,n::Int) where T = ones(T,num_times(a),1)

function _build_time_array(::Type{T},a::RBTransient.SequentialProjection,n::Int) where T
  Nt = num_times(a)
  core_time = zeros(T,n,Nt,n)
  for it in 1:Nt, i in 1:n
    core_time[i,it,i] = 1
  end
  core_time
end

# (`TTSVDProjection` alone would have the signature of the GridapROMs method: overwrite)
for P in (:(RBSteady.PODProjection),:(RBSteady.GenericProjection{<:Vector{<:Array{<:Any,3}}}))
  @eval function RBTransient._add_time_basis(a::$P,r::RBSpace)
    T = get_dof_value_type(r)
    n = num_reduced_dofs(a)
    at = _build_time_array(T,RBSteady.get_reduced_subspace(r),n)
    TransientProjection(a,at)
  end
end

# Never use a time-affine hyper-reduction for the residual: it contains the time-dependent
# forcing (e.g. the incoming wave), so `hypred_strategy=:time_affine` only applies to the
# Jacobians, and the residual uses DEIM. More specific method (`TransientReduction`), no
# overwrite
function RBSteady.RBSolver(
  fesolver::ODESolver,
  reduction::RBTransient.TransientReduction;
  nparams_res=20,
  nparams_jacs=ntuple(_ -> 20,RBTransient.get_time_order(fesolver)+1),
  verbose=true,
  hypred_strategy=:deim,
  kwargs...
  )

  c = GridapROMs.ParamODEs.TimeCombination(fesolver)
  res_hypred_strategy = hypred_strategy==:time_affine ? :deim : hypred_strategy
  residual_reduction = RBTransient.TransientHyperReduction(c,reduction;nparams=nparams_res,hypred_strategy=res_hypred_strategy,kwargs...)
  jacobian_reduction = ntuple(
    i -> RBTransient.TransientHyperReduction(
      GridapROMs.ParamODEs.CombinationOrder{i}(c),reduction;
      nparams=nparams_jacs[i],hypred_strategy,kwargs...
    ),
    Val(RBTransient.get_time_order(fesolver)+1)
  )
  RBSolver(fesolver,reduction,residual_reduction,jacobian_reduction;tracker=RBSteady.RBPerformanceTracker(;verbose))
end

# NB: a family of `sequential_product`/`sequential_product!` overrides handling TT products
# with empty factors (e.g. a hyper-reduction block with no modes; GridapROMs reshapes with a
# colon, `reshape(A,:,0)` / `reshape(A,0,:)`, which throws a DivideError) used to live here.
# GridapROMs.RBSteady's own TTLinearAlgebra.jl now defines overlapping signatures for the
# non-empty case (e.g. the plain `sequential_product(factor::AbstractArray) = factor`
# fallback), which conflict as overwrites with a naive restoration. If an empty-factor
# DivideError resurfaces, reintroduce a narrower, specifically-typed fix instead

# No `get_indices_time` method exists at all for a bare `DistributedInterpolation` (the
# non-empty transient path goes through `TransientInterpolation`'s own stored field
# instead, never recursing into this): an entirely empty hyper-reduction block (e.g. a
# trian/field combination with no modes) wraps an `EmptyInterpolation` (with its own
# `get_indices_time(::EmptyInterpolation) = Int[]`) in a `DistributedInterpolation`, and
# `BlockInterpolation.get_indices_time` calls `get_indices_time` on it directly, hitting
# the generic `@notimplemented` fallback. Time indices are not spatially partitioned, so
# every rank's local result is identical (here always `Int[]`, the only case this is
# actually reached): `union(map(...)...)` (as `BlockInterpolation` does for plain arrays)
# would splat the map's result, which is illegal on an MPIArray (scalar indexing across
# ranks); `getany` picks one rank's (identical) value instead. New method
# (`DistributedInterpolation`), no overwrite
RBTransient.get_indices_time(a::GridapROMs.Distributed.DistributedInterpolation) =
  PartitionedArrays.getany(map(RBTransient.get_indices_time,GridapDistributed.local_views(a)))

# Same gap as `get_indices_time` above, but for `get_locations`: no method exists for a bare
# `DistributedInterpolation` (only `TransientDistributedInterpolation{SequentialStyle}` has
# one, in GridapROMs.Distributed.Reduced), so `BlockInterpolation.get_locations` hits the
# generic `@notimplemented` fallback on an empty block's `DistributedInterpolation`. Unlike
# time indices, interpolation locations ARE spatially partitioned (each rank legitimately
# has its own cell/dof locations, even if empty here), so this mirrors
# `TransientDistributedInterpolation`'s own implementation (`map(...)` over local views,
# kept as a per-rank `MPIArray`) rather than `getany`
RBTransient.get_locations(a::GridapROMs.Distributed.DistributedInterpolation,ids::GridapROMs.DofMaps.Range2D) =
  map(ai -> RBTransient.get_locations(ai,ids),GridapDistributed.local_views(a))
# GridapROMs (dev) defines compute_relative_error both for distributed snapshots
# (Distributed/Reduced.jl: one error over all the columns) and for transient snapshots
# (RBTransient/PostProcess.jl: the mean of the per-parameter errors), and the two are ambiguous
# on distributed transient snapshots. This (strictly narrower) method resolves the ambiguity,
# with the transient semantics: the distributed relative error of every parameter (over its
# time steps), averaged over the parameters
function Utils.compute_relative_error(
  sol::TransientSnapshots{T,N,<:Distributed.PartitionedDofMap},
  sol_approx::TransientSnapshots{S,M,<:Distributed.PartitionedDofMap},
  args...
  ) where {T,N,S,M}

  err = 0.0
  np = num_params(sol)
  for ip in 1:np
    a = select_snapshots(sol,ip:ip)
    b = select_snapshots(sol_approx,ip:ip)
    err_norm = Utils.induced_norm(a-b,args...)
    sol_norm = Utils.induced_norm(a,args...)
    err += err_norm / max(sol_norm,eps(typeof(sol_norm))) / np
  end
  return err
end

# Snapshots at the (space-time) interpolation points, distributed. GridapROMs indexes the local
# snapshot block `data[lri,k,itime]` as a 3D array, but the local values of distributed snapshots
# are plain (local dofs) × (params*times) matrices (params fastest), and `k` ran over all
# columns: BoundsError on the ranks owning interpolation dofs only, so those ranks ran ahead and
# the MPI collectives deadlocked (diagnostics: check_interpolation / hr_error_res). Indexed as in
# the serial case (RBTransient/Interpolations.jl), on the (dofs,params,times) view that `flatten`
# gives for serial snapshots (`flatten` itself is not defined for the local matrices).
# `rows::MPIArray` keeps the signature strictly narrower than GridapROMs' `AbstractArray`.
_flatten_local(data::AbstractMatrix,np::Integer) = reshape(data,size(data,1),np,:)

function RBTransient.get_at_kron_domain(
  s::DistributedTransientSnapshots,
  rows::MPIArray{<:LocalDofs},
  indices_time::AbstractVector{<:Integer}
  )

  ns = reduce(max,map(r -> isempty(r.global_cols) ? 0 : maximum(r.global_cols),rows))
  nt = length(indices_time)
  np = num_params(s)
  datav = map(local_values(s),local_views(rows)) do d,rows
    data = _flatten_local(d,np)
    x = zeros(eltype(data),ns*nt,np)
    g2l = global_to_local(rows.index_parts)
    if !isempty(rows.global_rows)
      for (j,itime) in enumerate(indices_time)
        for (gri,i) in zip(rows.global_rows,rows.global_cols)
          lri = g2l[gri]
          for k in 1:np
            x[(j-1)*ns+i,k] = data[lri,k,itime]
          end
        end
      end
    end
    x
  end |> nzreduce
  ConsecutiveParamArray(datav)
end

function RBTransient.get_at_seq_domain(
  s::DistributedTransientSnapshots,
  rows::MPIArray{<:LocalDofs},
  indices_time::AbstractVector{<:Integer}
  )

  n = length(indices_time)
  np = num_params(s)
  @check reduce(max,map(r -> isempty(r.global_cols) ? 0 : maximum(r.global_cols),rows)) == n
  datav = map(local_values(s),local_views(rows)) do d,rows
    data = _flatten_local(d,np)
    x = zeros(eltype(data),n,np)
    g2l = global_to_local(rows.index_parts)
    for (gri,i) in zip(rows.global_rows,rows.global_cols)
      lri = g2l[gri]
      for k in 1:np
        x[i,k] = data[lri,k,indices_time[i]]
      end
    end
    x
  end |> nzreduce
  ConsecutiveParamArray(datav)
end
