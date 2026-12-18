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

function Gridap.Algebra.solve!(
  x::GridapROMs.Distributed.AbstractParamPVector,
  ls::Gridap.Algebra.LinearSolver,
  A::GridapROMs.Distributed.AbstractParamPSparseMatrix,
  b::GridapROMs.Distributed.AbstractParamPVector
  )

  x_fixed = allocate_in_domain(A)
  fill!(x_fixed,zero(eltype(x_fixed)))

  A_item = Gridap.Arrays.testitem(A)
  ss = symbolic_setup(ls,A_item)
  # A fresh numerical setup for every parameter. `numerical_setup!` would not do: the
  # BlockTriangularSolver only refreshes NonlinearSystemBlocks (and only through the
  # methods taking `x`), so with LinearSystemBlocks the preconditioner would keep the LU
  # factors and off-diagonal blocks of the first parameter for the whole batch
  ns = nothing
  for i in GridapROMs.ParamDataStructures.param_eachindex(x_fixed)
    Ai = GridapROMs.ParamDataStructures.param_getindex(A,i)
    xi = GridapROMs.ParamDataStructures.param_getindex(x_fixed,i)
    bi = GridapROMs.ParamDataStructures.param_getindex(b,i)
    # release the LU factors of the previous parameter before computing new ones: they
    # live in UMFPACK (C) memory, invisible to the GC heuristics, and would otherwise pile
    # up on the main rank (~25GB per parameter for Yago)
    ns = nothing; GC.gc()
    ns = numerical_setup(ss,Ai,xi)
    solve!(xi,ns,bi)
  end
  copy!(x,x_fixed)
  ns
end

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
dir = datadir("khaba_freq_newmark")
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

  # ---------------------------------------------------------------------------------------
  # "Newmark-consistent" frequency problem: the time weak form of KhabakhpashevaTime.jl, with
  # every time derivative replaced by the symbol σ = (2/dt)(z-1)/(z+1) = -iω̃, z = e^{-iωdt},
  # ω̃ = (2/dt)tan(ωdt/2), which is what Newmark (γ=1/2,β=1/4) applies to a sequence
  # uₙ = Re(û zⁿ) (vₙ = Re(σû zⁿ), aₙ = Re(σ²û zⁿ)); the forcing keeps the physical ω and k
  # (it is sampled at tₙ), and αₕ is the time test's (real) one. Then Re(û e^{-iωtₙ}) is
  # exactly the periodic solution of the Newmark-discretised time problem: snapshots of this
  # problem, reconstructed with to_time_domain, have no drift w.r.t. the time march.
  # Same triangulations (hence dof numbering) as KhabakhpashevaTime.jl, same offline (Halton)
  # and online (uniform, seed 1234) parameters as KhabakhpashevaFreq.jl
  # ---------------------------------------------------------------------------------------
  @assert γₜ == 0.5 && βₜ == 0.25 "σ = -iω̃ is the Newmark symbol for γ=1/2, β=1/4 only"
  ω̃scalar(μ) = 2/dt*tan(ωscalar(μ)*dt/2)
  σf(μ) = x -> -im*ω̃scalar(μ)
  σ2f(μ) = x -> -ω̃scalar(μ)^2
  σμ(μ) = parameterise(σf,μ)
  σ2μ(μ) = parameterise(σ2f,μ)
  # steady (time-independent) versions of the time test's parametric coefficients
  μ₂ᵢₙs(μ) = x -> μ₁ᵢₙ(x)*k(μ)
  μ₂ₒᵤₜs(μ) = x -> μ₁ₒᵤₜ(x)*k(μ)
  a₂s(μ) = x -> EI₂(μ)/ρ
  kᵣs(μ) = x -> ξ(μ)*a₁/Lb
  μ₂ᵢₙμ(μ) = parameterise(μ₂ᵢₙs,μ)
  μ₂ₒᵤₜμ(μ) = parameterise(μ₂ₒᵤₜs,μ)
  a₂sμ(μ) = parameterise(a₂s,μ)
  kᵣsμ(μ) = parameterise(kᵣs,μ)
  # complex amplitudes of the time test's forcing (cos(kx-ωt) = Re(e^{i(kx-ωt)}), etc.)
  v̂ᵢₙ(μ) = x -> (η₀*ωscalar(μ))*cosh(k(μ)*x[2])/sinh(k(μ)*H)*exp(im*k(μ)*x[1])
  v̂zᵢₙ(μ) = x -> -im*ωscalar(μ)*η₀*exp(im*k(μ)*x[1])
  η̂d(μ) = x -> μ₁ᵢₙ(x)*k(μ)*η₀*exp(im*k(μ)*x[1])
  ∇ₙϕ̂d(μ) = x -> μ₁ᵢₙ(x)*v̂zᵢₙ(μ)(x)
  v̂ᵢₙμ(μ) = parameterise(v̂ᵢₙ,μ)
  η̂dμ(μ) = parameterise(η̂d,μ)
  ∇ₙϕ̂dμ(μ) = parameterise(∇ₙϕ̂d,μ)

  # FE spaces: as KhabakhpashevaFreq.jl (complex, (ϕ,κ) and η blocks for the solver)
  reffe = ReferenceFE(lagrangian,Float64,order)
  V_Ω = TestFESpace(Ω,reffe,conformity=:H1,vector_type=Vector{ComplexF64})
  V_Γκ = TestFESpace(Γκ,reffe,conformity=:H1,vector_type=Vector{ComplexF64})
  V_Γη = TestFESpace(Γη,reffe,conformity=:H1,vector_type=Vector{ComplexF64})
  U_Ω = ParamTrialFESpace(V_Ω)
  U_Γκ = ParamTrialFESpace(V_Γκ)
  U_Γη = ParamTrialFESpace(V_Γη)
  style_p = BlockMultiFieldStyle(2,(1,2),(3,1,2))
  X = MultiFieldFESpace([U_Ω,U_Γκ,U_Γη];style=style_p)
  Y = MultiFieldFESpace([V_Ω,V_Γκ,V_Γη];style=style_p)

  ∇ₙ(ϕ) = ∇(ϕ)⋅VectorValue(0.0,1.0)
  # a + σ c + σ² m of KhabakhpashevaTime.jl, term by term
  a(μ,(ϕ,κ,η),(w,u,v)) =
    ∫( ∇(w)⋅∇(ϕ) )dΩ +
    ∫( βₕ*σμ(μ)*ϕ*(u + αₕ*w) - σμ(μ)*κ*w + βₕ*(u + αₕ*w)*(g*κ) )dΓfs +
    ∫( βₕ*σμ(μ)*ϕ*(u + αₕ*w) - σμ(μ)*κ*w + βₕ*(u + αₕ*w)*(g*κ) - μ₂ᵢₙμ(μ)*κ*w + μ₁ᵢₙ*∇ₙ(ϕ)*(u + αₕ*w) )dΓd1 +
    ∫( βₕ*σμ(μ)*ϕ*(u + αₕ*w) - σμ(μ)*κ*w + βₕ*(u + αₕ*w)*(g*κ) - μ₂ₒᵤₜμ(μ)*κ*w + μ₁ₒᵤₜ*∇ₙ(ϕ)*(u + αₕ*w) )dΓd2 +
    ∫( σ2μ(μ)*d₀*η*v + σμ(μ)*ϕ*v - σμ(μ)*η*w + v*(g*η) )dΓb1_mass +
    ∫( a₁*Δ(v)*Δ(η) )dΓb1 +
    ∫( σ2μ(μ)*d₀*η*v + σμ(μ)*ϕ*v - σμ(μ)*η*w + v*(g*η) )dΓb2_mass +
    ∫( a₂sμ(μ)*Δ(v)*Δ(η) )dΓb2 +
    ∫( a₁*( - jump(∇(v)⋅nΛb1)*mean(Δ(η)) - mean(Δ(v))*jump(∇(η)⋅nΛb1) + γ*jump(∇(v)⋅nΛb1)*jump(∇(η)⋅nΛb1) ) )dΛb1 +
    ∫( a₂sμ(μ)*( - jump(∇(v)⋅nΛb2)*mean(Δ(η)) - mean(Δ(v))*jump(∇(η)⋅nΛb2) + γ*jump(∇(v)⋅nΛb2)*jump(∇(η)⋅nΛb2) ) )dΛb2 +
    ∫( kᵣsμ(μ)*jump(∇(v)⋅nΛj)*jump(∇(η)⋅nΛj) )dΛj
  l(μ,(w,u,v)) =
    ∫( w*v̂ᵢₙμ(μ) )dΓin -
    ∫( η̂dμ(μ)*w - ∇ₙϕ̂dμ(μ)*(u + αₕ*w) )dΓd1

  trian_l = (Γin,Γd1)
  trian_a = (Ω,Γfs,Γd1,Γd2,Γb1_mass,Γb1,Γb2_mass,Γb2,Λb1,Λb2,Λj)
  domains = FEDomains(trian_l,trian_a)
  pspace = ParamSpace(pdomain)
  op = LinearParamOperator(l,a,pspace,X,Y,domains)

  coeffs2 = [1.0 1.0; 0.0 1.0]
  blocks2 = [LinearSystemBlock() LinearSystemBlock(); LinearSystemBlock() LinearSystemBlock()]
  prec2 = BlockTriangularSolver(blocks2,[LUSolver(),LUSolver()],coeffs2,:upper)
  solver = FGMRESSolver(60,prec2;rtol=1.e-8,verbose=is_main(ranks))

  # an RBSolver is only needed to drive the snapshot generation (50 offline params)
  energyϕ(ϕ,w) = ∫( ∇(ϕ)⋅∇(w) + ϕ*w )dΩ
  dΓκ = Measure(Γκ,degree)
  energyκ(κ,u) = ∫( βₕ*g*κ*u )dΓκ
  energyη(η,v) = ∫( g*η*v + a₁*Δ(v)*Δ(η) )dΓb1 + ∫( g*η*v + a₁*Δ(v)*Δ(η) )dΓb2
  bnorm = BlockNorm((EnergyNorm(energyϕ),EnergyNorm(energyκ),EnergyNorm(energyη)))
  rbsolver = RBSolver(solver,Reduction(1e-4,bnorm;nparams=50);nparams_res=30,nparams_jac=30)

  VLFSROM._mkpath(dir,ranks)
  # offline (Halton) and online (uniform, seed 1234) snapshots in one batch, as in rom_study
  VLFSROM._load_or_compute_snapshots(dir,rbsolver,op;nparams=10,sampling=:uniform,ranks,warmup=true)
  is_main(ranks) && println("[FN] offline and online Newmark-consistent frequency snapshots saved in $dir")
end

with_mpi() do distribute
  main(distribute,(2,2))
end
