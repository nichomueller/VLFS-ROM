using DrWatson
using Gridap
using Gridap.Algebra
using Gridap.Geometry
using Gridap.FESpaces
using Gridap.CellData
using Gridap.MultiField
using Gridap.ODEs
using GridapDistributed
using GridapROMs
using GridapROMs.RBSteady
using GridapROMs.RBTransient
using VLFSROM
using PartitionedArrays
using GridapSolvers
using GridapSolvers.LinearSolvers
using GridapSolvers.BlockSolvers
import Gridap.Geometry: get_face_coordinates
import GridapDistributed: DistributedTriangulation,with_ghost
import GridapROMs.RBSteady: num_offline_params

# Fixed parameters
Lb = 12.5
mᵨ = 8.36
EI₁ = 47100.0
EI₂(μ) = EI₁ / μ[3]
β = 0.2
H = 1.1
α = 0.249

# Domain size
Ld = Lb # damping zone length
LΩ = 2Ld + 2Lb
x₀ = 0.0
xdᵢₙ = x₀ + Ld
xb₀ = xdᵢₙ + Lb/2
xbⱼ = xb₀ + β*Lb
xb₁ = xb₀ + Lb
xdₒᵤₜ = LΩ - Ld

# Physics
g = 9.81
ρ = 1025.0
d₀ = mᵨ/ρ
a₁ = EI₁/ρ
a₂(μ,t) = x -> EI₂(μ)/ρ
ξ(μ) = μ[2]
kᵣ(μ,t) = x -> ξ(μ)*a₁/Lb

# Numerics constants
nx = 20
ny = 5
nx_total = Int(ceil(nx/β)*ceil(LΩ/Lb))
h = LΩ / nx_total
order = 4
γ = 1.0*order*(order-1)/h
βₕ = 0.5
η₀ = 0.01

# Time discretization (fixed Δt based on reference wavelength α*Lb)
_λ_ref = α*Lb
_k_ref = 2π/_λ_ref
_ω_ref = √(g*_k_ref*tanh(_k_ref*H))
_T_ref = 2π/_ω_ref
γₜ = 0.5
βₜ = 0.25
t₀ = 0.0
dt = _T_ref/20
tf = 400*dt
∂uₜ_∂u = γₜ/(βₜ*dt)
∂uₜₜ_∂u = 1/(βₜ*dt^2)
αₕ = ∂uₜ_∂u/g * (1-βₕ)/βₕ

# Damping
μ₀ = 2.5
μ₁ᵢₙ(x) = μ₀*(1.0 - sin(π/2*(x[1])/Ld))
μ₁ₒᵤₜ(x) = μ₀*(1.0 - cos(π/2*(x[1]-xdₒᵤₜ)/Ld))

# (Parametric) wave properties
pdomain = (20*h,30*h,0.0,625.0,1.0,500.0)
tdomain = t₀:dt:tf
ptspace = TransientParamSpace(pdomain,tdomain)

λ(μ) = μ[1]
k(μ) = 2π/λ(μ)
ωscalar(μ) = √(g*k(μ)*tanh(k(μ)*H))
ω(μ,t) = x -> ωscalar(μ)

vᵢₙ(μ,t)  = x -> (η₀*ω(μ,t)(x)) * cosh(k(μ)*x[2])/sinh(k(μ)*H) * cos(k(μ)*x[1] - ω(μ,t)(x)*t)
vzᵢₙ(μ,t) = x -> ω(μ,t)(x)*η₀*sin(k(μ)*x[1] - ω(μ,t)(x)*t)
ηᵢₙ(μ,t)  = x -> η₀*cos(k(μ)*x[1] - ω(μ,t)(x)*t)

μ₂ᵢₙ(μ,t)  = x -> μ₁ᵢₙ(x)*k(μ)
μ₂ₒᵤₜ(μ,t) = x -> μ₁ₒᵤₜ(x)*k(μ)
ηd(μ,t)    = x -> μ₂ᵢₙ(μ,t)(x)*ηᵢₙ(μ,t)(x)
∇ₙϕd(μ,t) = x -> μ₁ᵢₙ(x)*vzᵢₙ(μ,t)(x)

vμᵢₙ(μ,t)    = parameterise(vᵢₙ,μ,t)
μμ₂ᵢₙ(μ,t)  = parameterise(μ₂ᵢₙ,μ,t)
μμ₂ₒᵤₜ(μ,t) = parameterise(μ₂ₒᵤₜ,μ,t)
ηdμ(μ,t)    = parameterise(ηd,μ,t)
∇ₙϕdμ(μ,t) = parameterise(∇ₙϕd,μ,t)
a₂μ(μ,t) = parameterise(a₂,μ,t)
kᵣμ(μ,t) = parameterise(kᵣ,μ,t)

# Fluid model
domain = (x₀,LΩ,0.0,H)
partition = (nx_total,ny)
function f_y(x)
  if x == H
      return H
  end
  i = x / (H/ny)
  return H-H/(2.5^i)
end
map_Ω(x) = VectorValue(x[1],f_y(x[2]))

# Auxiliar functions
function is_beam1(xs) # Check if an element is inside the beam1
  n = length(xs)
  x = (1/n)*sum(xs)
  (xb₀ <= x[1] <= xbⱼ ) * ( x[2] ≈ H)
end

function is_beam2(xs) # Check if an element is inside the beam2
  n = length(xs)
  x = (1/n)*sum(xs)
  (xbⱼ <= x[1] <= xb₁ ) * ( x[2] ≈ H)
end

function is_damping1(xs) # Check if an element is inside the damping zone 1
  n = length(xs)
  x = (1/n)*sum(xs)
  (x₀ <= x[1] <= xdᵢₙ ) * ( x[2] ≈ H)
end

function is_damping2(xs) # Check if an element is inside the damping zone 2
  n = length(xs)
  x = (1/n)*sum(xs)
  (xdₒᵤₜ <= x[1] ) * ( x[2] ≈ H)
end

function is_beam_boundary(xs) 
  is_on_xb₀ = [x[1]≈xb₀ for x in xs] 
  is_on_xb₁ = [x[1]≈xb₁ for x in xs]
  element_on_xb₀ = minimum(is_on_xb₀) 
  element_on_xb₁ = minimum(is_on_xb₁)
  element_on_xb₀ | element_on_xb₁ 
end

function is_a_joint(xs)
  isempty(xs) && return false
  is_on_xbⱼ = [x[1]≈xbⱼ && x[2]≈H for x in xs]
  element_on_xbⱼ = minimum(is_on_xbⱼ)
  element_on_xbⱼ
end

function get_masks(model,surface_mask)
  Dc = num_cell_dims(model)
  topo = get_grid_topology(model)
  face_coords = get_face_coordinates(topo,Dc-1)
  b1 = lazy_map(is_beam1,face_coords)
  b2 = lazy_map(is_beam2,face_coords)
  d1 = lazy_map(is_damping1,face_coords)
  d2 = lazy_map(is_damping2,face_coords)
  Γb1_mask = surface_mask .& b1
  Γb2_mask = surface_mask .& b2
  Γd1_mask = surface_mask .& d1
  Γd2_mask = surface_mask .& d2
  Γf_mask  = surface_mask .& .!(b1 .| b2 .| d1 .| d2)
  Γη_mask  = surface_mask .& (b1 .| b2)
  Γκ_mask  = surface_mask .& .!(b1 .| b2)
  (Γb1_mask,Γb2_mask,Γd1_mask,Γd2_mask,Γf_mask,Γη_mask,Γκ_mask)
end

# I/O
dir = datadir("khaba_time")
# Newmark-consistent frequency snapshots (see KhabakhpashevaFreqNewmark.jl): their Fourier
# reconstruction is exactly the periodic solution of this Newmark-discretised problem
freq_dir = datadir("khaba_freq_newmark")
mkpath(dir)
plt_dir = joinpath(dir,"plot")
mkpath(plt_dir)

function main(distribute,parts)
  ranks = distribute(LinearIndices((prod(parts),)))

  𝒯_Ω = CartesianDiscreteModel(ranks,parts,domain,partition,map=map_Ω)

  # Labelling
  labels_Ω = get_face_labeling(𝒯_Ω)
  add_tag_from_tags!(labels_Ω,"surface",[3,4,6])   # assign the label "surface" to the entity 3,4 and 6 (top corners and top side)
  add_tag_from_tags!(labels_Ω,"bottom",[1,2,5])    # assign the label "bottom" to the entity 1,2 and 5 (bottom corners and bottom side)
  add_tag_from_tags!(labels_Ω,"inlet",[7])         # assign the label "inlet" to the entity 7 (left side)
  add_tag_from_tags!(labels_Ω,"outlet",[8])        # assign the label "outlet" to the entity 8 (right side)
  add_tag_from_tags!(labels_Ω,"water",[9])       # assign the label "water" to the entity 9 (interior)

  # Triangulations
  Ω = Interior(𝒯_Ω)
  Γin = Boundary(𝒯_Ω,tags="inlet")

  # Beam triangulations
  Dc = num_cell_dims(𝒯_Ω)
  surface_mask = get_face_mask(labels_Ω,"surface",Dc-1)
  (Γb1_mask,Γb2_mask,Γd1_mask,Γd2_mask,Γf_mask,Γη_mask,Γκ_mask) = map(
    get_masks,
    local_views(𝒯_Ω),
    local_views(surface_mask)
  ) |> tuple_of_arrays
  Γb1 = BoundaryTriangulation(𝒯_Ω,Γb1_mask)
  Γb2 = BoundaryTriangulation(𝒯_Ω,Γb2_mask)
  # Separate (object-distinct) triangulations for the mass-type sub-terms of the
  # beam jacobians, bundled elsewhere with the bending sub-term in the same weak
  # form integral: this split (and the copy()) is needed once the bending stiffness is
  # parameterised.
  Γb1_mass = BoundaryTriangulation(𝒯_Ω,map(copy,Γb1_mask))
  Γb2_mass = BoundaryTriangulation(𝒯_Ω,map(copy,Γb2_mask))
  Γd1 = BoundaryTriangulation(𝒯_Ω,Γd1_mask)
  Γd2 = BoundaryTriangulation(𝒯_Ω,Γd2_mask)
  Γfs = BoundaryTriangulation(𝒯_Ω,Γf_mask)
  Γη  = BoundaryTriangulation(𝒯_Ω,Γη_mask)
  Γκ  = BoundaryTriangulation(𝒯_Ω,Γκ_mask)

  Λb1 = Skeleton(BoundaryTriangulation(with_ghost,𝒯_Ω,Γb1_mask))
  Λb2 = Skeleton(BoundaryTriangulation(with_ghost,𝒯_Ω,Γb2_mask))
  Λb_full = Skeleton(BoundaryTriangulation(with_ghost,𝒯_Ω,Γη_mask))
  Λj_loc = map(local_views(Λb_full)) do Λb_full
    xΛb = get_cell_coordinates(Λb_full)
    Λj_mask = lazy_map(is_a_joint,xΛb)
    Triangulation(Λb_full,findall(Λj_mask))
  end
  Λj = DistributedTriangulation(Λj_loc,𝒯_Ω)

  # Measures
  degree = 2*order
  dΩ = Measure(Ω,degree)
  dΓb1 = Measure(Γb1,degree)
  dΓb2 = Measure(Γb2,degree)
  dΓb1_mass = Measure(Γb1_mass,degree)
  dΓb2_mass = Measure(Γb2_mass,degree)
  dΓd1 = Measure(Γd1,degree)
  dΓd2 = Measure(Γd2,degree)
  dΓfs = Measure(Γfs,degree)
  dΓin = Measure(Γin,degree)
  dΛb1 = Measure(Λb1,degree)
  dΛb2 = Measure(Λb2,degree)
  dΛj = Measure(Λj,degree)

  # Normals
  nΛb1 = get_normal_vector(Λb1)
  nΛb2 = get_normal_vector(Λb2)
  nΛj = get_normal_vector(Λj)

  # FE spaces
  reffe = ReferenceFE(lagrangian,Float64,order)
  V_Ω = TestFESpace(Ω,reffe,conformity=:H1,vector_type=Vector{Float64})
  V_Γκ = TestFESpace(Γκ,reffe,conformity=:H1,vector_type=Vector{Float64})
  V_Γη = TestFESpace(Γη,reffe,conformity=:H1,vector_type=Vector{Float64})
  U_Ω  = TransientTrialParamFESpace(V_Ω)
  U_Γκ = TransientTrialParamFESpace(V_Γκ)
  U_Γη = TransientTrialParamFESpace(V_Γη)
  X = TransientMultiFieldFESpace([U_Ω,U_Γκ,U_Γη];style=BlockMultiFieldStyle())
  Y = MultiFieldFESpace([V_Ω,V_Γκ,V_Γη];style=BlockMultiFieldStyle())

  # Weak form
  ∇ₙ(ϕ) = ∇(ϕ)⋅VectorValue(0.0,1.0)

  m(μ,t,(ϕₜₜ,κₜₜ,ηₜₜ),(w,u,v)) = ∫( d₀*ηₜₜ*v )dΓb1 + ∫( d₀*ηₜₜ*v )dΓb2

  c(μ,t,(ϕₜ,κₜ,ηₜ),(w,u,v)) =
    ∫( βₕ*ϕₜ*(u + αₕ*w) - κₜ*w )dΓfs +
    ∫( βₕ*ϕₜ*(u + αₕ*w) - κₜ*w )dΓd1 +
    ∫( βₕ*ϕₜ*(u + αₕ*w) - κₜ*w )dΓd2 +
    ∫( ϕₜ*v - ηₜ*w )dΓb1 +
    ∫( ϕₜ*v - ηₜ*w )dΓb2

  a(μ,t,(ϕ,κ,η),(w,u,v)) =
    ∫( ∇(w)⋅∇(ϕ) )dΩ +
    ∫( βₕ*(u + αₕ*w)*(g*κ) )dΓfs +
    ∫( βₕ*(u + αₕ*w)*(g*κ) - μμ₂ᵢₙ(μ,t)*κ*w + μ₁ᵢₙ*∇ₙ(ϕ)*(u + αₕ*w) )dΓd1 +
    ∫( βₕ*(u + αₕ*w)*(g*κ) - μμ₂ₒᵤₜ(μ,t)*κ*w + μ₁ₒᵤₜ*∇ₙ(ϕ)*(u + αₕ*w) )dΓd2 +
    ∫( v*(g*η) )dΓb1_mass +
    ∫( a₁*Δ(v)*Δ(η) )dΓb1 +
    ∫( v*(g*η) )dΓb2_mass +
    ∫( a₂μ(μ,t)*Δ(v)*Δ(η) )dΓb2 +
    ∫( a₁*( - jump(∇(v)⋅nΛb1)*mean(Δ(η)) - mean(Δ(v))*jump(∇(η)⋅nΛb1) + γ*jump(∇(v)⋅nΛb1)*jump(∇(η)⋅nΛb1) ) )dΛb1 +
    ∫( a₂μ(μ,t)*( - jump(∇(v)⋅nΛb2)*mean(Δ(η)) - mean(Δ(v))*jump(∇(η)⋅nΛb2) + γ*jump(∇(v)⋅nΛb2)*jump(∇(η)⋅nΛb2) ) )dΛb2 +
    ∫( kᵣμ(μ,t)*jump(∇(v)⋅nΛj)*jump(∇(η)⋅nΛj) )dΛj

  b(μ,t,(w,u,v)) =
    ∫( w*vμᵢₙ(μ,t) )dΓin -
    ∫( ηdμ(μ,t)*w - ∇ₙϕdμ(μ,t)*(u + αₕ*w) )dΓd1

  trian_b = (Γin,Γd1)
  trian_m = (Γb1,Γb2)
  trian_c = (Γfs,Γd1,Γd2,Γb1,Γb2)
  trian_a = (Ω,Γfs,Γd1,Γd2,Γb1_mass,Γb1,Γb2_mass,Γb2,Λb1,Λb2,Λj)
  domains = FEDomains(trian_b,(trian_a,trian_c,trian_m))

  op = TransientLinearParamOperator(b,(a,c,m),ptspace,X,Y,domains)

  coeffs2 = [1.0 1.0;
             0.0 1.0]
  blocks2 = [LinearSystemBlock() LinearSystemBlock();
             LinearSystemBlock() LinearSystemBlock()]
  prec2 = BlockTriangularSolver(blocks2,[LUSolver(),LUSolver()],coeffs2,:upper)
  ls = FGMRESSolver(60,prec2;rtol=1.e-6,verbose=is_main(ranks))
  ode_solver = Newmark(ls,dt,γₜ,βₜ)

  # Initial conditions: the periodic state Re(x̂(μ)e^{-iω(μ)t}) the (Fourier) snapshots follow,
  # and its first two time derivatives, at t₀. Starting the ROM at rest instead would make it
  # approximate a different trajectory (the start-up transient from rest) than the reference.
  # x̂(μ) is looked up among the offline/online frequency snapshots at freq_dir (to_time_domain
  # evaluates these functions at both sets of parameters, the ROM at the online ones)
  freq_off = load_snapshots(freq_dir,ranks)
  freq_on = load_snapshots(freq_dir,ranks;label=ONLINE_LABEL)
  _params(μ) = collect(GridapROMs.ParamDataStructures.get_params(μ))
  _params_of(s) = _params(GridapROMs.ParamDataStructures.get_realisation(s))
  function periodic_ic(μ,k)
    ps = _params(μ)
    for s in (freq_on,freq_off)
      sps = _params_of(s)
      ids = map(p -> findfirst(q -> q ≈ p,sps),ps)
      all(!isnothing,ids) || continue
      # derivatives with the Newmark symbol ω̃ = (2/dt)tan(ωdt/2): (x0,v0,a0) is then exactly
      # the discrete periodic state of the march
      ω̃s = map(p -> 2/dt*tan(ωscalar(p)*dt/2),ps)
      fv = periodic_initial_values(GridapROMs.ParamDataStructures.get_param_data(select_snapshots(s,ids)),t₀,map(ωscalar,ps),k;ωd=ω̃s)
      return FEFunction(X(μ,t₀),fv)
    end
    error("periodic_ic: parameters not found among the frequency snapshots at $freq_dir")
  end
  x0(μ) = periodic_ic(μ,0)
  v0(μ) = periodic_ic(μ,1)
  a0(μ) = periodic_ic(μ,2)

  # RB solver
  tol = 1e-4
  nparams = 50
  nparams_res = 30
  nparams_jacs = (30,1,1)
  _kᵣ = 625*a₁/Lb

  dΓκ = Measure(Γκ,degree)
  energyϕ(ϕ,w) = ∫( ∇(ϕ)⋅∇(w) + ϕ*w )dΩ
  energyκ(κ,u) = ∫( βₕ*g*κ*u )dΓκ
  energyη(η,v) =
    ∫( (∂uₜₜ_∂u*d₀+g)*η*v )dΓb1 + ∫( (∂uₜₜ_∂u*d₀+g)*η*v )dΓb2 +
    ∫( a₁*Δ(v)*Δ(η) )dΓb1 + ∫( a₁*Δ(v)*Δ(η) )dΓb2 +
    ∫( γ*jump(∇(v)⋅nΛb1)*jump(∇(η)⋅nΛb1) )dΛb1 +
    ∫( γ*jump(∇(v)⋅nΛb2)*jump(∇(η)⋅nΛb2) )dΛb2 +
    ∫( _kᵣ*jump(∇(v)⋅nΛj)*jump(∇(η)⋅nΛj) )dΛj
  bnorm = BlockNorm((EnergyNorm(energyϕ),EnergyNorm(energyκ),EnergyNorm(energyη)))
  state_reduction = TransientReduction(tol,bnorm;nparams)
  rbsolver = RBSolver(ode_solver,state_reduction;nparams_res,nparams_jacs,hypred_strategy=:time_affine)

  nparams_off = num_offline_params(rbsolver)
  fesnaps_freq = select_snapshots(freq_off,1:nparams_off)
  x_freq = select_snapshots(freq_on,1:10)
  ωs_off = map(ωscalar,GridapROMs.ParamDataStructures.get_params(GridapROMs.ParamDataStructures.get_realisation(fesnaps_freq)))
  ωs_on = map(ωscalar,GridapROMs.ParamDataStructures.get_params(GridapROMs.ParamDataStructures.get_realisation(x_freq)))
  fesnaps = to_time_domain(fesnaps_freq,tdomain,ωs_off,(x0,v0,a0))
  x = to_time_domain(x_freq,tdomain,ωs_on,(x0,v0,a0))
  # no time march is run: its cost is estimated as that of one frequency solve per time step
  freq_cost = VLFSROM.deserialize(joinpath(freq_dir,"fom_cost.jld"))
  nsteps = length(tdomain)-1
  fom_cost = GridapROMs.Utils.CostTracker(
    "full order",nsteps*freq_cost.time,nsteps*freq_cost.nallocs,freq_cost.nruns)

  tols = [1e-1,1e-2,1e-3,1e-4]
  study = rom_study(dir,rbsolver,op,tols,(x0,v0,a0);nparams=10,ranks,load_operators=false,warmup=true,
    diagnostics=false,plot_worst=false,singular_values=false,snapshots=(fesnaps,x,fom_cost))
  if is_main(ranks)
    for (tol,perf) in zip(study.tolranks,study.perfs)
      println("[convergence] tol=",tol," error=",perf.error)
    end
  end
end

with_mpi() do distribute
  main(distribute,(2,2))
end
