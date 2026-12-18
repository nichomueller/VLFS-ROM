"""
    rom_study(dir,rbsolver,feop,tolranks=[1e-1,1e-2,1e-3,1e-4,1e-5],args...;kwargs...) -> NamedTuple

Extension of `run_test` (from GridapROMs) for problems whose solution varies sharply
with the parameter (e.g. frequency-domain FSI problems close to resonance). For every
tolerance (or rank) in `tolranks` it builds (or loads from `dir`) a ROM and tests it on
`nparams` online parameters, and in addition to `run_test`:

1. records the relative error at every online parameter (not only the average), and
   writes to VTK the FE/ROM solutions at the worst parameter;
2. splits the error into projection and hyper-reduction errors (see `rom_diagnostics`);
3. if `offline_nparams` is not empty, studies the convergence with respect to the number
   of offline snapshots at the tolerance `sweep_tolrank`, and computes the singular
   values of the offline snapshots;
4. records the reduced dimensions and the time/memory speedups. The full order cost is
   the one of the online FE solves (`run_test` compares against an empty tracker), and
   when `warmup = true` both the FE and the ROM solves are run once on a single
   parameter before being timed, so that compilation is not counted as solve time.

With `PSVDRank` reductions the tolerances are visited from the tightest to the
loosest: all the PODs are run once, at the tightest tolerance, and every ROM crops those
bases according to the energy criterion, so residuals and jacobians are assembled only
once. All the singular values (space and time, for the state and for the residual and
jacobians on every triangulation) are written to `dir/singular_values.jld`.

Results are serialized to `dir/results/study.jld`, and plotted in `dir/results`.
Snapshots, FE costs and reduced operators are cached in `dir`: use a directory that
identifies the setup (e.g. `datadir(name,savename(setup))`), or `fresh = true`, to avoid
loading stale results.

Keyword arguments:
- `nparams = 10`, `sampling = :uniform`: size and sampling of the online test set
- `offline_nparams = Int[]`: sizes of the offline subsets in the sampling study
- `sweep_tolrank`: tolerance (or rank) of the sampling study
- `warmup = true`: exclude compilation from the timings
- `diagnostics = true`: projection/hyper-reduction error decomposition
- `hr_diagnostics = true`: include the hyper-reduction errors in the decomposition. These are
  computed by `rom_diagnostics`, from the residual/Jacobian snapshots at all the online
  parameters, which can be too expensive for large problems; with `false` only the
  projection errors are computed
- `singular_values = true`: singular values of the offline snapshots
- `plot_worst = true`: VTK output at the worst online parameter
- `ranks = nothing`: in a distributed run, the ranks of the model. They are used to
  synchronise the processes when files are created/deleted, and only the main process
  writes plots and results
- `fresh = false`: delete `dir` before running
- `load_operators = true`: load the reduced operators cached in `dir`. With `false` they are
  always recomputed (and saved), while the snapshots and the FE costs are still loaded
- `snapshots = nothing`: a precomputed `(fesnaps,x,fom_cost)` triple (offline snapshots,
  online snapshots, FOM cost tracker), used as-is instead of calling
  `_load_or_compute_snapshots`. Meant for cases where the FOM solve can be skipped
  entirely, e.g. a transient snapshot reconstructed from a frequency-domain one with
  `to_time_domain`
"""
function rom_study(
  dir::String,
  rbsolver::RBSolver,
  feop::ParamOperator,
  tolranks=[1e-1,1e-2,1e-3,1e-4,1e-5],
  args...;
  nparams=10,
  sampling=:uniform,
  offline_nparams=Int[],
  sweep_tolrank=tolranks[cld(length(tolranks),2)],
  warmup=false,
  diagnostics=true,
  hr_diagnostics=false,
  singular_values=true,
  plot_worst=false,
  ranks=nothing,
  fresh=false,
  load_operators=true,
  snapshots=nothing
  )

  main = is_main(ranks)
  fresh && main && rm(dir;force=true,recursive=true)
  _mkpath(dir,ranks)

  fesnaps,x,fom_cost = if isnothing(snapshots)
    _load_or_compute_snapshots(dir,rbsolver,feop,args...;nparams,sampling,warmup,ranks)
  else
    snapshots
  end
  μ = get_params(get_realisation(x))

  op = RBSteady._setup(feop)

  nested = _can_nest(rbsolver,op,tolranks)
  store = Ref{Any}(nothing)
  order = nested ? sortperm(tolranks) : collect(eachindex(tolranks))
  sorted_tests = map(order) do i
    dir_tolrank = joinpath(dir,string(tolranks[i]))
    solver_i = _update_solver(rbsolver,tolranks[i])
    _mkpath(dir_tolrank,ranks)
    rbop = if nested
      _nested_reduced_operator(dir,dir_tolrank,_update_solver(rbsolver,minimum(tolranks)),solver_i,op,fesnaps,store;main,load_operators)
    else
      _reduced_operator(dir_tolrank,solver_i,op,fesnaps;main,load_operators)
    end
    _test_rom(rbop,dir_tolrank,solver_i,x,fom_cost,args...;warmup,plot_worst,ranks)
  end
  tests = sorted_tests[invperm(order)]

  rbops = map(t->t.rbop,tests)
  diags = diagnostics ? _error_decomposition(dir,rbsolver,op,tolranks,rbops,x,args...;main,hr=hr_diagnostics) : nothing

  offline_nparams = _check_offline_nparams(offline_nparams,fesnaps;main)
  sampling_tests = map(offline_nparams) do n
    dir_n = joinpath(dir,"sampling","nparams_$n",string(sweep_tolrank))
    solver_n = _update_solver(RBSteady.set_params(rbsolver;nparams=n),sweep_tolrank)
    _mkpath(dir_n,ranks)
    rbop_n = _reduced_operator(dir_n,solver_n,op,select_snapshots(fesnaps,1:n);main,load_operators)
    _test_rom(rbop_n,dir_n,solver_n,x,fom_cost,args...;warmup,plot_worst=false,ranks)
  end

  svals = if !singular_values
    nothing
  elseif isnothing(store[])
    _offline_singular_values(fesnaps,first(tests).rbop;main)
  else
    _stored_singular_values(store[])
  end

  study = (
    tolranks=tolranks,
    params=_param_axis(μ),
    perfs=map(t->t.perf,tests),
    param_errors=map(t->t.param_errors,tests),
    dims=map(t->t.dims,tests),
    diagnostics=diags,
    sweep_tolrank=sweep_tolrank,
    offline_nparams=offline_nparams,
    sampling=map(t->(perf=t.perf,param_errors=t.param_errors),sampling_tests),
    singular_values=svals
  )

  if main
    results_dir = joinpath(dir,"results")
    mkpath(results_dir)
    serialize(joinpath(results_dir,"study.jld"),study)
    plot_errors(results_dir,tolranks,study.perfs)
    _plot_study(results_dir,study)
  end

  return study
end

_load_snapshots(dir,ranks::Nothing;label="") = load_snapshots(dir;label)
_load_snapshots(dir,ranks;label="") = load_snapshots(dir,ranks;label)

# online FE snapshots, together with the cost of computing them, which is needed to
# compute the speedups of the ROMs, and is therefore cached as well. All the processes
# follow the main one in deciding whether the cache can be used
const _ONLINE_SEED = 1234

function _test_rom(rbop,dir,rbsolver,x,fom_cost,args...;warmup,plot_worst,ranks)
  μ = get_realisation(x)
  warmup && solution_snapshots(rbsolver,rbop,_first_param(μ),args...)
  x̂ = solution_snapshots(rbsolver,rbop,μ,args...)
  perf = rom_performance(rbsolver,rbop,x,x̂)
  perf.full_order = fom_cost

  param_errors = _param_errors(rbop,x,x̂)
  if plot_worst
    iworst = argmax(map(_maxnum,param_errors))
    _plot_worst(joinpath(dir,"worst"),rbop,select_snapshots(x,iworst:iworst),select_snapshots(x̂,iworst:iworst);ranks)
  end

  dims = try
    RBSteady.projection_diagnostics(get_trial(rbop)).dim
  catch
    nothing
  end

  return (rbop=rbop,perf=perf,param_errors=param_errors,dims=dims)
end

# `update_solver` (GridapROMs 0.2.1) passes on the tracker of `rbsolver`, so that the ROMs
# at different tolerances would share it: `rom_performance` returns the tracker itself, and
# the costs/errors of all the tolerances would be accumulated in a single object
function _update_solver(rbsolver,tolrank)
  s = update_solver(rbsolver,tolrank)
  tracker = RBSteady.RBPerformanceTracker(;verbose=s.tracker.verbose)
  RBSolver(map(f -> getfield(s,f),fieldnames(typeof(s))[1:end-1])...,tracker)
end

# Nested reductions: the PODs of the state, the jacobians and the residual are run once, at
# the tightest tolerance, and their bases and singular values are kept in a `_PODStore`. The
# ROM at any tolerance crops those bases according to the energy criterion, so that the
# residual/jacobian snapshots, by far the largest objects, are assembled only once. The
# reduced projections and the interpolations still depend on the tolerance, and are
# recomputed. Only implemented for `PSVDRank` reductions (Kronecker or TT-SVD of the state,
# see `_TTBasis`), otherwise every tolerance runs its own PODs
struct _StoredPOD{A}
  empty::Bool
  projection::A
  singular_values::Vector{Vector{Float64}}
end

struct _StoredBlocks{N}
  array::Array{_StoredPOD,N}
end

# plays the role of the assembly cache in `reduced_residual!`/`reduced_jacobian!`
struct _StoredContribution
  array::IdDict{Any,Any}
end

struct _PODStore{O,B,J,R}
  op::O
  basis::B
  basis_singular_values::Vector{Vector{Float64}}
  jacobian::J
  residual::R
  singular_values::Dict{String,Vector{Float64}}
end

_can_nest(r::KroneckerReduction) = all(_can_nest,r.reductions)
_can_nest(r::PODReduction) = ReductionStyle(r) isa PSVDRank
_can_nest(r::SequentialReduction) = all(st -> st isa PSVDRank,ReductionStyle(r).style)
_can_nest(r::Reduction) = false
_can_nest(r::Tuple) = all(_can_nest,r)
_can_nest(r::HyperReduction) = _can_nest(RBSteady.get_reduction(r))

function _can_nest(rbsolver,feop,tolranks)
  eltype(tolranks) <: AbstractFloat &&
  !(feop isa Union{LinearNonlinearParamOperator,LinearNonlinearODEParamOperator}) &&
  _can_nest(get_state_reduction(rbsolver)) &&
  _can_nest(get_residual_reduction(rbsolver)) &&
  _can_nest(get_jacobian_reduction(rbsolver))
end

_tol(r::KroneckerReduction) = minimum(_tol,r.reductions)
_tol(r::PODReduction) = ReductionStyle(r).opts.rtol

function _rank(S,tol,ncols)
  isempty(S) ? 0 : min(psvdrank(S,PSVDRank(tol).opts),ncols)
end

_crop(a::GenericProjection,S,tol) = GenericProjection(_getcols(a.array,1:_rank(only(S),tol,size(a.array,2))),a.dof_map)
_crop(a::NormedProjection,S,tol) = NormedProjection(_crop(a.projection,S,tol),a.norm_matrix)
# the time basis of a `KroneckerProjection` is a plain matrix
function _crop(a::KroneckerProjection,S,tol)
  bt = a.array_time
  KroneckerProjection(_crop(a.projection_space,S[1:1],tol),bt[:,1:_rank(S[2],tol,size(bt,2))])
end

function _crop(a::BlockProjection,S,tol)
  n = length(S) ÷ length(a.array)
  BlockProjection(map(i -> _crop(a.array[i],S[n*(i-1)+1:n*i],tol),eachindex(a.array)))
end

# the time basis of a Kronecker reduction comes from the coefficients of the uncropped
# space basis, whereas a separate POD would use those of the cropped one
# Nested TT-SVD of the state (`SequentialReduction`). The spatial POD is the expensive step,
# and is run once: its uncropped basis is stored, together with the remainder
# `Diagonal(S)*V'` of its coefficients, of size `r × (nparams·ntimes)`. At every tolerance the
# spatial basis is cropped to `r(tol)` columns, and the temporal core is recomputed from the
# first `r(tol)` rows of the remainder, which are the coefficients of the cropped basis: the
# result is the TT-SVD at that tolerance (up to the randomisation of the PSVD). The temporal
# step is cheap, it is a POD of a `(r·ntimes) × nparams` matrix
struct _TTBasis{P,R,X}
  space::P
  remainder::R
  nparams::Int
  ntimes::Int
  norm_matrix::X
end

# as in the distributed `Projection(::SequentialReduction,...)` of GridapROMs, which however
# calls `tpod` with the whole `TTSVDRanks` (an abstract method) rather than its time style
function _time_core(b::_TTBasis,r,style)
  rem = reshape(b.remainder[1:r,:],r,b.nparams,b.ntimes)
  A = permutedims(rem,(1,3,2))
  Ur,Sr, = _replicated_tpod(style,reshape(A,r*b.ntimes,b.nparams))
  return reshape(Ur,r,b.ntimes,size(Ur,2)),collect(Float64,Sr)
end

# `X = nothing`: euclidean norm (hyper-reduction bases)
_space_pod(style,A,X) = tpod(style,A,X)
_space_pod(style,A,::Nothing) = tpod(style,A)

function _tt_basis(red::SequentialReduction,s,X)
  style = ReductionStyle(red)
  U,Sr,Vr = _space_pod(style[1],RBTransient.first_unfold(s),X)
  b = _TTBasis(GenericProjection(U,get_dof_map(s)),Matrix(Diagonal(Sr)*Vr'),num_params(s),num_times(s),X)
  _,St = _time_core(b,length(Sr),style[end])
  return b,[collect(Float64,Sr),St]
end

# the state bases at the tightest tolerance, and their singular values (space, time per field)
function _state_pods(red,op,s)
  _record_pods(() -> RBSteady.reduced_basis(red,op,s))
end

function _state_pods(red::SequentialReduction,op,s)
  X = RBSteady.assemble_operator(RBSteady.NormStyle(red),op)
  if s isa BlockSnapshots
    out = map(i -> _tt_basis(red,s[i],X[i]),collect(eachindex(s)))
    return map(first,out),reduce(vcat,map(last,out))
  else
    return _tt_basis(red,s,X)
  end
end

function _crop_state(b::_TTBasis,S,red::SequentialReduction)
  style = ReductionStyle(red)
  ps = _crop(b.space,S[1:1],style[1].opts.rtol)
  core, = _time_core(b,size(ps.array,2),style[end])
  TransientProjection(_normed(ps,b.norm_matrix),core)
end

_normed(ps,X) = NormedProjection(ps,X)
_normed(ps,::Nothing) = ps

function _crop_state(b::AbstractVector{<:_TTBasis},S,red::SequentialReduction)
  BlockProjection(map(i -> _crop_state(b[i],S[2i-1:2i],red),eachindex(b)))
end

_crop_state(b,S,red) = _crop(b,S,_tol(red))

# the hyper-reduction bases at the tightest tolerance; a TT-SVD one (time-dependent
# residual, `:deim`) is stored as a `_TTBasis`, in the euclidean norm
_hr_pods(red,s) = _record_pods(() -> projection(red,s))
_hr_pods(red::SequentialReduction,s) = _tt_basis(red,s,nothing)

_nblocks(b::BlockProjection) = length(b.array)
_nblocks(b::AbstractVector{<:_TTBasis}) = length(b)
_nblocks(b) = 1

RBSteady.projection(red::Reduction,s::_StoredPOD) = _crop_state(s.projection,s.singular_values,red)

Base.isempty(s::_StoredPOD) = s.empty

function RBSteady.reduced_form(red::Reduction,s::_StoredBlocks,trian,test)
  BlockHRProjection(map(i -> RBSteady.reduced_form(red,s.array[i],trian,test[i]),eachindex(s.array)))
end

function RBSteady.reduced_form(red::Reduction,s::_StoredBlocks,trian,trial,test)
  hyper_reds = map(Iterators.product(axes(s.array)...)) do (i,j)
    RBSteady.reduced_form(red,s.array[i,j],trian,trial[j],test[i])
  end
  BlockHRProjection(hyper_reds)
end

RBSteady._residual_for_trian!(c::_StoredContribution,op,trian) = c.array[trian]
RBSteady._jacobian_for_trian!(c::_StoredContribution,op,trian) = c.array[trian]

_pod_names(S) = length(S) == 2 ? ("space","time") : ("space",)

function _store_singular_values!(dict,label,S)
  for (name,Si) in zip(_pod_names(S),S)
    dict[label*"_"*name] = Si
  end
end

function _compress!(dict,label,red,s)
  isempty(s) && return _StoredPOD(true,nothing,Vector{Float64}[])
  proj,S = _hr_pods(RBSteady.get_reduction(red),s)
  _store_singular_values!(dict,label,S)
  _StoredPOD(false,proj,S)
end

function _compress!(dict,label,red,s::BlockSnapshots)
  blocks = map(Iterators.product(axes(s)...)) do I
    _compress!(dict,label*"_block"*join(I),red,s[I...])
  end
  _StoredBlocks(convert(Array{_StoredPOD},blocks))
end

function _compress_trians!(dict,label,red,trians,get_snapshots)
  store = IdDict{Any,Any}()
  for (n,trian) in enumerate(trians)
    store[trian] = _compress!(dict,label*"_trian$n",red,get_snapshots(trian))
  end
  _StoredContribution(store)
end

function _compress_jacobians!(dict,solver,op,fesnaps)
  red = get_jacobian_reduction(solver)
  data = RBSteady._prepare_jacobian(solver,op,fesnaps)
  if red isa Tuple
    ntuple(length(red)) do k
      _compress_trians!(dict,"jacobian$k",red[k],get_domains_jac(op)[k],t -> RBSteady._jacobian_for_trian!(data[k],op,t))
    end
  else
    _compress_trians!(dict,"jacobian",red,get_domains_jac(op),t -> RBSteady._jacobian_for_trian!(data,op,t))
  end
end

function _compress_residual!(dict,solver,op,fesnaps)
  data = RBSteady._prepare_residual(solver,op,fesnaps)
  _compress_trians!(dict,"residual",get_residual_reduction(solver),get_domains_res(op),t -> RBSteady._residual_for_trian!(data,op,t))
end

function _write_singular_values(dir,dict;main)
  main && serialize(joinpath(dir,"singular_values.jld"),dict)
end

function _pod_store(dir,solver,feop,fesnaps;main)
  op = RBSteady._setup(feop)
  dict = Dict{String,Vector{Float64}}()
  soff = select_snapshots(fesnaps,RBSteady.offline_params(solver))
  basis,S = _state_pods(get_state_reduction(solver),op,soff)
  nblocks = _nblocks(basis)
  n = length(S) ÷ nblocks
  for i in 1:nblocks
    _store_singular_values!(dict,"state_block$i",S[n*(i-1)+1:n*i])
  end
  _write_singular_values(dir,dict;main)

  jacobian = _compress_jacobians!(dict,solver,op,fesnaps)
  _write_singular_values(dir,dict;main)
  residual = _compress_residual!(dict,solver,op,fesnaps)
  _write_singular_values(dir,dict;main)
  GC.gc()

  _PODStore(op,basis,S,jacobian,residual,dict)
end

function _crop_operator(solver,store)
  op = store.op
  basis = _crop_state(store.basis,store.basis_singular_values,get_state_reduction(solver))
  trial = reduced_subspace(get_trial(op),basis)
  test = reduced_subspace(get_test(op),basis)
  lhs = RBSteady.reduced_jacobian!(store.jacobian,get_jacobian_reduction(solver),op,trial,test)
  rhs = RBSteady.reduced_residual!(store.residual,get_residual_reduction(solver),op,test)
  RBSteady.ROMOperator(op,trial,test,lhs,rhs)
end

# reduced operator computed from scratch, unless `load_operators` and it is cached in `dir`
function _reduced_operator(dir,solver,feop,fesnaps;main,load_operators)
  load_operators && return try_loading_reduced_operator(dir,solver,feop,fesnaps)
  main && println("Computing the reduced operator at $dir (cached operators are not loaded)")
  rbop = reduced_operator(solver,feop,fesnaps)
  save(dir,rbop)
  return rbop
end

function _nested_reduced_operator(dir,dir_tolrank,base_solver,solver,feop,fesnaps,store;main,load_operators)
  if load_operators
    try
      rbop = load_operator(dir_tolrank,feop)
      main && println("Load reduced operator at $dir_tolrank succeeded!")
      return rbop
    catch
      main && println("Load reduced operator at $dir_tolrank failed, cropping the stored PODs")
    end
  else
    main && println("Cropping the stored PODs for $dir_tolrank (cached operators are not loaded)")
  end
  isnothing(store[]) && (store[] = _pod_store(dir,base_solver,feop,fesnaps;main))
  rbop = _crop_operator(solver,store[])
  save(dir_tolrank,rbop)
  return rbop
end

# singular values of the state, normalised, one vector per field
function _stored_singular_values(store)
  S = store.basis_singular_values
  n = length(S) ÷ _nblocks(store.basis)
  map(σ -> isempty(σ) ? σ : σ ./ first(σ),S[1:n:end])
end

# ParaView time series of the snapshots at the parameter `ip`: one VTK file per time step,
# with a single field `uh`, collected in `dir_field_i.pvd`. `ranks` are the ranks of the
# model in a distributed run. Complex FE spaces are written through the real part, so that
# the sign of the waves is kept
function plot_sol(dir::String,feop::ParamOperator,sol::BlockSnapshots;kwargs...)
  test = get_test(feop)
  for i in eachindex(sol)
    plot_sol(dir,test[i],sol[i];field=i,kwargs...)
  end
end

function plot_sol(dir::String,V::FESpace,s::AbstractSnapshots;field=1,ip=1,nsubcells=1,ranks=nothing)
  _plot_sol(dir,V,s,get_realisation(s);field,ip,nsubcells,ranks)
end

# steady (e.g. frequency-domain) snapshots: a single VTK file `dir_field_i` at the parameter `ip`
function _plot_sol(dir,V,s,r::Realisation;field,ip,nsubcells,ranks)
  data = get_param_data(s)
  name = dir*"_field_$field"
  _mkpath(dirname(name),ranks)
  uh = FEFunction(V,_param_column(data,ip))
  cellfields = ["uh" => _real_part(uh,eltype(eltype(data)))]
  writevtk(get_triangulation(V),name;nsubcells,cellfields)
end

function _plot_sol(dir,V,s,r;field,ip,nsubcells,ranks)
  data = get_param_data(s)
  np = num_params(r)
  trian = get_triangulation(V)
  name = dir*"_field_$field"
  _mkpath(name,ranks)
  times = get_times(r)
  for (it,t) in enumerate(times)
    uh = FEFunction(V,_param_column(data,(it-1)*np+ip))
    cellfields = ["uh" => _real_part(uh,eltype(eltype(data)))]
    writevtk(trian,joinpath(name,"step_$it");nsubcells,cellfields)
  end
  is_main(ranks) && _write_pvd(name,times,ranks)
end

# `createpvd` cannot be used: on the parts with no cells `createvtk` returns `nothing`,
# which `DistributedPvd` does not handle, and surface fields have no cells on some parts
function _write_pvd(name,times,ranks)
  extension = isnothing(ranks) ? ".vtu" : ".pvtu"
  folder = basename(name)
  open(name*".pvd","w") do io
    println(io,"<?xml version=\"1.0\"?>")
    println(io,"<VTKFile type=\"Collection\" version=\"1.0\" byte_order=\"LittleEndian\">")
    println(io,"  <Collection>")
    for (it,t) in enumerate(times)
      println(io,"    <DataSet timestep=\"$t\" part=\"0\" file=\"$folder/step_$it$extension\"/>")
    end
    println(io,"  </Collection>")
    println(io,"</VTKFile>")
  end
end

_param_column(data,k) = param_getindex(data,k)

function _param_column(data::PVector,k)
  values = map(v -> get_all_data(v)[:,k],PartitionedArrays.partition(data))
  v = PVector(values,PartitionedArrays.partition(axes(data,1)))
  consistent!(v) |> wait
  return v
end

_real_part(uh,::Type{<:Complex}) = Operation(real)(uh)
_real_part(uh,::Type) = uh

# `plot_solutions` (GridapROMs) is only implemented for serial FE spaces. The
# MethodError is thrown before any communication, i.e. on all processes
function _plot_worst(dir,rbop,x,x̂;ranks)
  try
    plot_solutions(dir,rbop,x,x̂)
  catch e
    e isa MethodError && _called_function(e) === plot_solutions || rethrow()
    is_main(ranks) && @warn "plot_solutions is not available for this FE space (e.g. distributed): skipping the VTK output of the worst parameter"
  end
end

# in calls with keyword arguments, the function is the second argument of Core.kwcall
_called_function(e::MethodError) = e.f === Core.kwcall ? e.args[2] : e.f

_first_param(r::Realisation) = r[1:1]
_first_param(r::GenericTransientRealisation) = r[1:1,:]

function _param_errors(rbop,x,x̂)
  trial = get_trial(rbop)
  map(1:num_params(x)) do i
    compute_relative_error(trial,select_snapshots(x,i:i),select_snapshots(x̂,i:i))
  end
end

# scalar parameters are used as such in the plots, otherwise their index
function _param_axis(μ)
  ps = collect(μ)
  all(p->length(p)==1,ps) ? map(first,ps) : collect(1:length(ps))
end

function _check_offline_nparams(offline_nparams,fesnaps;main)
  nmax = num_params(fesnaps)
  ns = filter(n -> n <= nmax,offline_nparams)
  if length(ns) < length(offline_nparams) && main
    @warn "Only $nmax offline snapshots are available, skipping offline_nparams > $nmax"
  end
  ns
end

# distributed utils (`ranks = nothing` in serial runs)

is_main(ranks::Nothing) = true
is_main(ranks) = i_am_main(ranks)

_barrier(ranks::Nothing) = nothing
_barrier(ranks) = PartitionedArrays.barrier(ranks)

# value of `flag` on the main process
_agree(ranks::Nothing,flag) = flag
_agree(ranks,flag) = PartitionedArrays.getany(emit(map(_ -> flag,ranks)))

# `flag` holds on all the processes
_agree_all(ranks::Nothing,flag) = flag
_agree_all(ranks,flag) = PartitionedArrays.getany(PartitionedArrays.reduction(&,map(_ -> flag,ranks);destination=:all))

function _mkpath(dir,ranks)
  is_main(ranks) && mkpath(dir)
  _barrier(ranks)
end

_print(rbsolver::RBSolver,msg) = rbsolver.tracker.verbose && println(msg)

# offline and online FE snapshots, computed together in a single `solution_snapshots`
# call (offline parameters first, online ones last) when not already cached, instead of
# in two separate batches: this avoids duplicating the assembly/compilation overhead of
# a second `solution_snapshots` call. The FOM cost tracker ends up recording the combined
# batch (nparams_off+nparams runs rather than just nparams); since it is an average cost
# per run, pooling the offline and online runs into it does not bias that average
function _load_or_compute_snapshots(
  dir,rbsolver,feop,args...;
  nparams,
  sampling=get_sampling_style(get_param_space(feop)),
  warmup=false,
  ranks=nothing
  )

  cost_file = joinpath(dir,"fom_cost.jld")
  fesnaps = try
    _load_snapshots(dir,ranks)
  catch
    nothing
  end
  x = try
    _load_snapshots(dir,ranks;label=ONLINE_LABEL)
  catch
    nothing
  end
  loaded = _agree_all(ranks,!isnothing(fesnaps) && !isnothing(x) && isfile(cost_file))

  if loaded
    _print(rbsolver,"Load snapshots at $dir succeeded!")
    return fesnaps,x,deserialize(cost_file)
  end

  _print(rbsolver,"Load snapshots at $dir failed, must compute them")
  nparams_off = num_offline_params(rbsolver)
  μ_off = realisation(feop;nparams=nparams_off)
  Random.seed!(_ONLINE_SEED)
  μ_on = realisation(feop;sampling,nparams)
  μ_tot = param_cat([μ_off,μ_on])

  warmup && solution_snapshots(rbsolver,feop,_first_param(μ_tot),args...)
  fesnaps_tot = solution_snapshots(rbsolver,feop,μ_tot,args...)
  fom_cost = rbsolver.tracker.full_order

  fesnaps = select_snapshots(fesnaps_tot,1:nparams_off)
  x = select_snapshots(fesnaps_tot,nparams_off+1:nparams_off+nparams)
  save(dir,fesnaps)
  save(dir,x;label=ONLINE_LABEL)
  is_main(ranks) && serialize(cost_file,fom_cost)
  _barrier(ranks)
  return fesnaps,x,fom_cost
end

"""
    extend_snapshots(dir,rbsolver,feop,nparams,args...;batch=10,ranks=nothing) -> (fesnaps,x,fom_cost)

Extends the `n` offline snapshots stored in `dir` (the first `n` points of the Halton
sequence of the parameter space of `feop`) to `nparams`, solving only for the missing
points `realisation(feop;nparams=nparams-n,start=n+1)`, and saves
`param_cat([fesnaps,fesnaps_new])` in place of the stored offline snapshots.

The new snapshots are computed in batches of `batch` parameters, each saved in `dir`
(label `"extend_<first>_<last>"`) as soon as it is solved, so that an interrupted job
resumes from the last saved batch. The online snapshots and the FOM cost are loaded
unchanged. Pass the output to `rom_study` through its `snapshots` keyword, with
`load_operators=false`: the reduced operators stored in `dir` were built from the old
snapshots
"""
function extend_snapshots(dir,rbsolver,feop,nparams,args...;batch=10,ranks=nothing)
  fesnaps = _load_snapshots(dir,ranks)
  x = _load_snapshots(dir,ranks;label=ONLINE_LABEL)
  fom_cost = deserialize(joinpath(dir,"fom_cost.jld"))
  nold = num_params(fesnaps)
  if nold >= nparams
    _print(rbsolver,"$nold offline snapshots stored at $dir, no new snapshot needed")
    return select_snapshots(fesnaps,1:nparams),x,fom_cost
  end
  @check get_sampling_style(get_param_space(feop)) isa HaltonSampling "extend_snapshots relies on the Halton sequence"

  _print(rbsolver,"Extending the $nold offline snapshots at $dir to $nparams")
  fesnaps_new = map(nold+1:batch:nparams) do first
    last = min(first+batch-1,nparams)
    label = "extend_$(first)_$(last)"
    s = try
      _load_snapshots(dir,ranks;label)
    catch
      nothing
    end
    if _agree_all(ranks,!isnothing(s) && num_params(s) == last-first+1)
      _print(rbsolver,"Loaded the snapshots $first:$last")
    else
      _print(rbsolver,"Computing the snapshots $first:$last")
      μ = realisation(feop;nparams=last-first+1,start=first)
      s = solution_snapshots(rbsolver,feop,μ,args...)
      save(dir,s;label)
      _barrier(ranks)
    end
    s
  end

  fesnaps = param_cat([fesnaps,fesnaps_new...])
  @check num_params(fesnaps) == nparams
  save(dir,fesnaps)
  _barrier(ranks)
  _print(rbsolver,"Saved the $nparams offline snapshots at $dir")
  return fesnaps,x,fom_cost
end

# The projection errors are computed here from the online snapshots `x`: those of
# `rom_diagnostics` vanish for linear problems, since `residual_contribution` zeroes
# (a view of) the snapshots before they are projected. The hyper-reduction errors are
# taken from `rom_diagnostics`, which does not support every operator (e.g.
# multi-field spaces without a BlockMultiFieldStyle)
function _error_decomposition(dir,rbsolver,feop,tolranks,rbops,x,args...;main,hr=true)
  online = Dict{String,Any}("tols" => map(Float64,tolranks))
  online["projection_error"] = map(rbop -> projection_error(rbsolver,rbop,x),rbops)
  offline = Dict{String,Any}()
  hr || return (online=online,offline=offline)
  try
    diags = rom_diagnostics(dir,rbsolver,feop,args...)
    ids = map(t -> findfirst(≈(t),diags.online["tols"]),online["tols"])
    for key in ("hr_error_res","hr_error_jac")
      online[key] = diags.online[key][ids]
    end
    for (k,v) in diags.offline
      offline[k] = v[ids]
    end
  catch e
    main && @warn "Hyper-reduction errors not available" exception=(e,catch_backtrace())
  end
  (online=online,offline=offline)
end

# singular values (normalised by the largest one) of the offline snapshots, in the
# norm of the reduced subspaces; one vector per field. They are computed from the
# eigenvalues of the Gram matrix of (at most `maxcols`) snapshots, which in distributed
# runs is assembled across the processes, and is the same on all of them
function _offline_singular_values(fesnaps,rbop;maxcols=2000,main)
  X = get_norm_matrix(get_trial(rbop))
  try
    if fesnaps isa BlockSnapshots
      map(i -> _singular_values(fesnaps[i],X[i];maxcols),eachindex(fesnaps)) |> vec
    else
      [_singular_values(fesnaps,X;maxcols)]
    end
  catch e
    main && @warn "Singular values computation failed" exception=(e,catch_backtrace())
    nothing
  end
end

function _singular_values(s::AbstractSnapshots,X;maxcols)
  λ = eigvals(Hermitian(_gram_matrix(s,X;maxcols)))
  σ = sqrt.(max.(reverse(real(λ)),0.0))
  σ ./ first(σ)
end

_subsample(ncols,maxcols) = unique(round.(Int,range(1,ncols,length=min(ncols,maxcols))))

function _gram_matrix(s::AbstractSnapshots,X;maxcols)
  S = reshape(s,size(s,1),:)
  S = Matrix(S[:,_subsample(size(S,2),maxcols)])
  XS = size(X,1) == size(S,1) ? X*S : S
  S'*XS
end

# as in the distributed `induced_norm`: the local snapshots are reshaped as matrices,
# and the ghost layout is changed to the one of the norm matrix before multiplying
function _gram_matrix(s::DistributedSnapshots,X;maxcols)
  values = map(local_values(s)) do sl
    # explicit column count: `reshape(sl,size(sl,1),:)` throws a DivideError on parts
    # with no local rows (e.g. the plate field on parts without plate cells), and the
    # other parts then deadlock in the collective products below
    Sl = reshape(sl,size(sl,1),prod(size(sl)[2:end]))
    Sl[:,_subsample(size(Sl,2),maxcols)]
  end
  S = GenericPArray(values,row_partition(s))
  if X isa PSparseMatrix
    S = change_ghost(S,axes(X,1))
    S'*(X*S)
  else
    S'*S
  end
end

_maxnum(x::Number) = abs(x)
_maxnum(x) = isempty(x) ? 0.0 : maximum(_maxnum,x)

_entries(e::Number) = [e]
_entries(e) = collect(e)

# matrix whose rows are the (per-field) errors in `errs`
_error_matrix(errs) = permutedims(hcat(map(_entries,errs)...))

function _field_labels(n,name="")
  n == 1 ? [name] : ["$name field $i" for i in 1:n]
end

function _plot_study(dir,study)
  tols = study.tolranks
  xlab = eltype(tols) <: Integer ? "Rank" : "Tolerance"

  # errors at every online parameter
  p = plot(xlabel="μ",ylabel="Relative error",yscale=:log10,title="Error per online parameter")
  order = sortperm(study.params)
  for (tol,errs) in zip(tols,study.param_errors)
    plot!(p,study.params[order],map(_maxnum,errs)[order],marker=:circle,label="$xlab $tol")
  end
  savefig(p,joinpath(dir,"param_errors.png"))

  # error decomposition
  E = _error_matrix(map(perf -> perf.error,study.perfs))
  p = plot(xscale=:log10,yscale=:log10,xlabel=xlab,ylabel="Relative error",title="Error decomposition",legend=:outerright)
  eltype(tols) <: Integer || plot!(p,tols,tols,lw=2,ls=:dash,color=:black,label="Tol.")
  plot!(p,tols,E,marker=:circle,label=permutedims(_field_labels(size(E,2),"ROM")))
  plot!(p,tols,map(errs->maximum(map(_maxnum,errs)),study.param_errors),marker=:star,label="ROM (max over μ)")
  if !isnothing(study.diagnostics)
    online = study.diagnostics.online
    if haskey(online,"projection_error")
      P = _error_matrix(online["projection_error"])
      plot!(p,tols,P,ls=:dot,marker=:square,label=permutedims(_field_labels(size(P,2),"projection")))
    end
    for key in ("hr_error_res","hr_error_jac")
      haskey(online,key) && plot!(p,tols,map(_maxnum,online[key]),ls=:dashdot,marker=:diamond,label="max $key")
    end
  end
  savefig(p,joinpath(dir,"error_decomposition.png"))

  # costs
  speedups = map(perf -> compute_speedup(perf.full_order,perf.reduced_order),study.perfs)
  p1 = plot(tols,[map(s->s.speedup_time,speedups) map(s->s.speedup_memory,speedups)],
    xscale=:log10,yscale=:log10,marker=:circle,label=["time" "memory"],xlabel=xlab,ylabel="Speedup")
  hline!(p1,[1.0],color=:black,ls=:dash,label="")
  if all(!isnothing,study.dims)
    D = _error_matrix(study.dims)
    p2 = plot(tols,D,xscale=:log10,marker=:circle,xlabel=xlab,ylabel="Reduced dimension",
      label=permutedims(_field_labels(size(D,2),"state")))
    p = plot(p1,p2,layout=(1,2),size=(1000,400),margin=5Plots.mm)
  else
    p = p1
  end
  savefig(p,joinpath(dir,"cost.png"))

  # convergence with respect to the number of offline snapshots
  if !isempty(study.sampling)
    ns = study.offline_nparams
    E = _error_matrix(map(t -> t.perf.error,study.sampling))
    p = plot(ns,E,marker=:circle,yscale=:log10,xlabel="Offline parameters",ylabel="Relative error",
      title="$xlab $(study.sweep_tolrank)",label=permutedims(_field_labels(size(E,2),"mean")))
    plot!(p,ns,map(t->maximum(map(_maxnum,t.param_errors)),study.sampling),marker=:star,label="max over μ")
    savefig(p,joinpath(dir,"sampling.png"))
  end

  # singular values of the offline snapshots
  if !isnothing(study.singular_values)
    svals = study.singular_values
    p = plot(yscale=:log10,xlabel="Index",ylabel="σᵢ/σ₁",title="Singular values")
    for (i,σ) in enumerate(svals)
      σ = max.(σ,eps())
      plot!(p,1:length(σ),σ,marker=:circle,ms=2,label=length(svals)==1 ? "" : "field $i")
    end
    savefig(p,joinpath(dir,"singular_values.png"))
  end
end
