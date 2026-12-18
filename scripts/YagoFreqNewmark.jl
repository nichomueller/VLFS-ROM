using DrWatson
using Gridap
using Gridap.Algebra
using Gridap.Geometry
using Gridap.FESpaces
using Gridap.CellData
using Gridap.MultiField
using Gridap.TensorValues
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
## Geometry
L = 300
B = 60
H = 58.5
nLΩ = 10
nBΩ = 18
LΩ = nLΩ*L
BΩ = nBΩ*B
xb₀ = 4.5*L
xb₁ = xb₀ + L
Lb = xb₁ - xb₀
yb₀ = -B/2
yb₁ = yb₀ + B

## Numerics (space discretization)
nx = 32
ny = 4
nz = 4
order = 2
h = LΩ/(nLΩ*nx)
βₕ = 0.5
γ = 1.0*order*(order+1)/h

## Physics
g = 9.81
ρ = 1025
E = 11.9e9
ρb = 256.25
m₀ = 500.0
ν = 0.13

# Material (plate) parameterisation: the plate's areal mass m_b varies
# linearly along its length, m_b(μ,x) = m₀*(μ[2] + μ[3]*(x[1]-xb₀)), with
# μ[3] ∈ (0,1) controlling how much the thickness varies from one end of the
# plate to the other, and μ[2] the (ρb-scaled) thickness at the plate's start
# x=xb₀. We keep h_b = m_b/ρb within (0.01,2)*m₀ for every x along the plate
# -- NOT (0.01,2)*m_b, which would be circular (h_b appears on both sides) --
# by bounding μ[2] ∈ (0.01*ρb, 2*ρb-Lb): the lower bound binds at x=xb₀ for
# any μ[3], the upper bound at x=xb₀+Lb with μ[3] at its largest allowed
# value (1).
mb(μ) = x -> m₀ * (μ[2] + μ[3]*(x[1]-xb₀))
hb(μ) = x -> mb(μ)(x) / ρb
Ib(μ) = x -> hb(μ)(x)^3/12
D(μ,t) = x -> E*Ib(μ)(x)/(1.0-ν^2)
Dᵨ(μ,t) = x -> D(μ,t)(x)/ρ
d₀(μ,t) = x -> mb(μ)(x)/ρ

δ(x,y) = ==(x,y)
C_type = SymFourthOrderTensorValue{3,Float64}
μ_s = E/(2*(1+ν))   # Lamé shear modulus
λ_s = ν*E/(1-ν^2)  # Lamé first parameter
# Precompute the (μ,x)-independent "shape" of the plate stiffness tensor once;
# at every quadrature point we then only need a single scalar multiply by the
# parameterised Ib(μ)(x)/ρ factor, instead of rebuilding all 36 entries of
# the tensor from scratch (via 4 nested loops + δ calls) on every evaluation.
Cshape_vals = zero(Array{Float64}(undef,36))
for ii in 1:2
  for jj in 1:2
    for kk in 1:2
      for ll in 1:2
        Cshape_vals[data_index(C_type,ii,jj,kk,ll)] = μ_s*(δ(ii,kk)*δ(jj,ll) + δ(ii,ll)*δ(jj,kk)) + λ_s*(δ(ii,jj)*δ(kk,ll))
      end
    end
  end
end
Cshape = SymFourthOrderTensorValue(Cshape_vals...)
C(μ,t) = x -> (Ib(μ)(x)/ρ) * Cshape

# Fixed reference values (at μ[2]=1,μ[3]=0, i.e. h_b=m₀/ρb), used only in the
# (μ-independent) energy norm.
hb₀ = m₀/ρb
Ib₀ = hb₀^3/12
C₀ = (Ib₀/ρ) * Cshape
Dᵨ₀ = E*Ib₀/(1.0-ν^2)/ρ
d₀₀ = m₀/ρ

# Damping
μ₀ = 2.5
dfactor = 3
Ld = dfactor*L
Ld₀ = dfactor*L
xd = LΩ - Ld
xd₀ = Ld₀
μ₁(x) = μ₀*(1.0 - cos(π/2*(x[1]-xd)/Ld)) * (x[1]>xd) + μ₀*(1-cos(π/2*(Ld₀-x[1])/Ld₀)) * (x[1]<xd₀)

# Time discretization (fixed Δt based on a reference wavelength taken as the
# midpoint of the parameter domain (20h,30h), analogous to how
# KhabakhpashevaTime.jl picks _λ_ref=α*Lb -- Yago has no beam-fraction
# parameter α, so the parameter-domain midpoint is used instead)
_λ_ref = 25*h
_k_ref = 2π/_λ_ref
_ω_ref = √(g*_k_ref*tanh(_k_ref*H))
_T_ref = 2π/_ω_ref
γₜ = 0.5
βₜ = 0.25
t₀ = 0.0
dt = _T_ref/20
tf = 200*dt
∂uₜ_∂u = γₜ/(βₜ*dt)
∂uₜₜ_∂u = 1/(βₜ*dt^2)
αₕ = ∂uₜ_∂u/g * (1-βₕ)/βₕ

# Parametric wave properties
pdomain = (20*h,30*h,0.01*ρb,2.0*ρb-Lb,0.0,1.0)
tdomain = t₀:dt:tf
ptspace = TransientParamSpace(pdomain,tdomain)

η₀ = 0.01
λ(μ) = μ[1]
k(μ) = 2π/λ(μ)
ωscalar(μ) = √(g*k(μ)*tanh(k(μ)*H))
ω(μ,t) = x -> ωscalar(μ)

# Time-domain forcing (ported verbatim from KhabakhpashevaTime.jl's
# vᵢₙ/vzᵢₙ/ηᵢₙ, which encode the same linear-wave kinematics; only the water
# depth symbol (H here, H₀ in Khaba/Liu) and the vertical coordinate index
# (x[3] here, since Yago is 3D with x[2] as the transverse/width direction;
# x[2] in Khaba/Liu) change)
vᵢₙ(μ,t)  = x -> (η₀*ω(μ,t)(x)) * cosh(k(μ)*x[3])/sinh(k(μ)*H) * cos(k(μ)*x[1] - ω(μ,t)(x)*t)
vzᵢₙ(μ,t) = x -> ω(μ,t)(x)*η₀*sin(k(μ)*x[1] - ω(μ,t)(x)*t)
ηᵢₙ(μ,t)  = x -> η₀*cos(k(μ)*x[1] - ω(μ,t)(x)*t)

μ₂(μ,t) = x -> μ₁(x)*k(μ)
ηd(μ,t) = x -> μ₂(μ,t)(x)*ηᵢₙ(μ,t)(x)*(x[1]<xd₀)
∇ₙϕd(μ,t) = x -> μ₁(x)*vzᵢₙ(μ,t)(x)*(x[1]<xd₀)

vμᵢₙ(μ,t) = parameterise(vᵢₙ,μ,t)
μ₂μ(μ,t) = parameterise(μ₂,μ,t)
ηdμ(μ,t) = parameterise(ηd,μ,t)
∇ₙϕdμ(μ,t) = parameterise(∇ₙϕd,μ,t)
d₀μ(μ,t) = parameterise(d₀,μ,t)
Cμ(μ,t) = parameterise(C,μ,t)

# Fluid model
domain = (0.0,LΩ,-BΩ/2,BΩ/2,0.0,H)
partition = (nLΩ*nx,nBΩ*ny,nz)
function f_z(x)
  if x == H
      return H
  end
  i = x / (H/nz)
  return H-H/((2.5)^i)
end
map_Ω(x) = VectorValue(x[1],x[2],f_z(x[3]))

# Auxiliar functions
function is_plate(xs)
  is_in = ([(xb₀ <= xm[1]) * (xm[1] <= xb₁) * (yb₀ <= xm[2]) * (xm[2] <= yb₁) for xm in xs])
  all(is_in) # true on ranks with no surface cells (minimum errors on empty input)
end

# I/O
dir = datadir("yago_freq_newmark")
mkpath(dir)

function main(distribute,parts)
  ranks = distribute(LinearIndices((prod(parts),)))

  𝒯_Ω = CartesianDiscreteModel(ranks,parts,domain,partition,map=map_Ω)

  # Labelling
  labels_Ω = get_face_labeling(𝒯_Ω)
  add_tag_from_tags!(labels_Ω,"surface",[22])
  add_tag_from_tags!(labels_Ω,"inlet",[25])

  # Triangulations
  Ω = Interior(𝒯_Ω)
  Γᵢₙ = Boundary(𝒯_Ω,tags="inlet")

  # Plate triangulations (mask-based, like KhabakhpashevaTime.jl, so the
  # boundary triangulations stay consistent with `with_ghost` skeleton usage)
  Dc = num_cell_dims(𝒯_Ω)
  surface_mask = get_face_mask(labels_Ω,"surface",Dc-1)
  function get_masks(model,surface_mask)
    topo = get_grid_topology(model)
    face_coords = get_face_coordinates(topo,Dc-1)
    b = lazy_map(is_plate,face_coords)
    Γb_mask = surface_mask .& b
    Γf_mask = surface_mask .& .!b
    (Γb_mask,Γf_mask)
  end
  (Γb_mask,Γf_mask) = map(
    get_masks,
    local_views(𝒯_Ω),
    local_views(surface_mask)
  ) |> tuple_of_arrays
  Γb = BoundaryTriangulation(𝒯_Ω,Γb_mask)
  # Separate (object-distinct) triangulation for the mass-type sub-term of the
  # plate jacobian, bundled elsewhere with the (now parameterised) bending
  # sub-term in the same weak form integral: this split is needed.
  Γb_mass = BoundaryTriangulation(𝒯_Ω,map(copy,Γb_mask))
  Γf = BoundaryTriangulation(𝒯_Ω,Γf_mask)
  Λb = Skeleton(BoundaryTriangulation(with_ghost,𝒯_Ω,Γb_mask))

  # Measures
  degree = 2*order
  dΩ = Measure(Ω,degree)
  dΓb = Measure(Γb,degree)
  dΓb_mass = Measure(Γb_mass,degree)
  dΓf = Measure(Γf,degree)
  dΓᵢₙ = Measure(Γᵢₙ,degree)
  dΛb = Measure(Λb,degree)

  # Normals
  nΛb = get_normal_vector(Λb)

  # ---------------------------------------------------------------------------------------
  # "Newmark-consistent" frequency problem (analogue of KhabakhpashevaFreqNewmark.jl): the
  # time weak form of YagoTime.jl, with every time derivative replaced by the symbol
  # σ = (2/dt)(z-1)/(z+1) = -iω̃, z = e^{-iωdt}, ω̃ = (2/dt)tan(ωdt/2), which is what Newmark
  # (γ=1/2,β=1/4) applies to a sequence uₙ = Re(û zⁿ) (vₙ = Re(σû zⁿ), aₙ = Re(σ²û zⁿ)); the
  # forcing keeps the physical ω and k (it is sampled at tₙ), and αₕ is the time test's (real)
  # one. Then Re(û e^{-iωtₙ}) is exactly the periodic solution of the Newmark-discretised time
  # problem. Same triangulations (hence dof numbering) as YagoTime.jl
  # ---------------------------------------------------------------------------------------
  @assert γₜ == 0.5 && βₜ == 0.25 "σ = -iω̃ is the Newmark symbol for γ=1/2, β=1/4 only"
  ω̃scalar(μ) = 2/dt*tan(ωscalar(μ)*dt/2)
  σf(μ) = x -> -im*ω̃scalar(μ)
  σ2d₀f(μ) = x -> -ω̃scalar(μ)^2*d₀(μ,t₀)(x)
  σμ(μ) = parameterise(σf,μ)
  σ2d₀μ(μ) = parameterise(σ2d₀f,μ)
  # steady (time-independent) versions of the time test's parametric coefficients
  μ₂s(μ) = x -> μ₂(μ,t₀)(x)
  Cs(μ) = x -> C(μ,t₀)(x)
  μ₂sμ(μ) = parameterise(μ₂s,μ)
  Csμ(μ) = parameterise(Cs,μ)
  # complex amplitudes of the time test's forcing (cos(kx-ωt) = Re(e^{i(kx-ωt)}), etc.)
  v̂ᵢₙ(μ) = x -> (η₀*ωscalar(μ))*cosh(k(μ)*x[3])/sinh(k(μ)*H)*exp(im*k(μ)*x[1])
  v̂zᵢₙ(μ) = x -> -im*ωscalar(μ)*η₀*exp(im*k(μ)*x[1])
  η̂d(μ) = x -> μ₁(x)*k(μ)*η₀*exp(im*k(μ)*x[1])*(x[1]<xd₀)
  ∇ₙϕ̂d(μ) = x -> μ₁(x)*v̂zᵢₙ(μ)(x)*(x[1]<xd₀)
  v̂ᵢₙμ(μ) = parameterise(v̂ᵢₙ,μ)
  η̂dμ(μ) = parameterise(η̂d,μ)
  ∇ₙϕ̂dμ(μ) = parameterise(∇ₙϕ̂d,μ)

  # FE spaces: as YagoTime.jl, but complex, with (ϕ,κ) and η blocks for the solver
  reffeη = ReferenceFE(lagrangian,Float64,order)
  reffeκ = ReferenceFE(lagrangian,Float64,order)
  reffeᵩ = ReferenceFE(lagrangian,Float64,2)
  V_Ω  = TestFESpace(Ω,reffeᵩ,conformity=:H1,vector_type=Vector{ComplexF64})
  V_Γf = TestFESpace(Γf,reffeκ,conformity=:H1,vector_type=Vector{ComplexF64})
  V_Γb = TestFESpace(Γb,reffeη,conformity=:H1,vector_type=Vector{ComplexF64})
  U_Ω  = ParamTrialFESpace(V_Ω)
  U_Γf = ParamTrialFESpace(V_Γf)
  U_Γb = ParamTrialFESpace(V_Γb)
  style_p = BlockMultiFieldStyle(2,(1,2),(3,1,2))
  X = MultiFieldFESpace([U_Ω,U_Γf,U_Γb];style=style_p)
  Y = MultiFieldFESpace([V_Ω,V_Γf,V_Γb];style=style_p)

  ∇ₙ(ϕ) = ∇(ϕ)⋅VectorValue(0.0,0.0,1.0)
  # a + σ c + σ² m of YagoTime.jl, term by term (C₀/Dᵨ₀ on Λb: see the comment there)
  a(μ,(ϕ,κ,η),(w,u,v)) =
    ∫( ∇(ϕ)⋅∇(w) )dΩ +
    ∫( βₕ*σμ(μ)*ϕ*(u + αₕ*w) - σμ(μ)*κ*w + βₕ*(g*κ)*(u + αₕ*w) - μ₂sμ(μ)*κ*w + μ₁*∇ₙ(ϕ)*(u + αₕ*w) )dΓf +
    ∫( σ2d₀μ(μ)*η*v + σμ(μ)*ϕ*v - σμ(μ)*η*w + g*η*v )dΓb_mass +
    ∫( ∇∇(v)⊙(Csμ(μ)⊙∇∇(η)) )dΓb +
    ∫( ( - jump(∇(v))⊙(mean(C₀⊙∇∇(η))⋅nΛb.⁺) - (mean((C₀⊙∇∇(v)))⋅nΛb.⁺)⊙jump(∇(η)) + Dᵨ₀*γ*jump(∇(v))⊙jump(∇(η)) ) )dΛb
  l(μ,(w,u,v)) =
    ∫( w*v̂ᵢₙμ(μ) )dΓᵢₙ -
    ∫( η̂dμ(μ)*w - ∇ₙϕ̂dμ(μ)*(u + αₕ*w) )dΓf

  trian_l = (Γᵢₙ,Γf)
  trian_a = (Ω,Γf,Γb_mass,Γb,Λb)
  domains = FEDomains(trian_l,trian_a)
  pspace = ParamSpace(pdomain)
  op = LinearParamOperator(l,a,pspace,X,Y,domains)

  coeffs2 = [1.0 1.0; 0.0 1.0]
  blocks2 = [LinearSystemBlock() LinearSystemBlock(); LinearSystemBlock() LinearSystemBlock()]
  prec2 = BlockTriangularSolver(blocks2,[LUSolver(),LUSolver()],coeffs2,:upper)
  solver = FGMRESSolver(60,prec2;rtol=1.e-8,verbose=is_main(ranks))

  # an RBSolver is only needed to drive the snapshot generation (50 offline params)
  energyϕ(ϕ,w) = ∫( ∇(ϕ)⋅∇(w) + ϕ*w )dΩ
  energyκ(κ,u) = ∫( βₕ*g*κ*u )dΓf
  energyη(η,v) = ∫( g*η*v + ∇∇(v)⊙(C₀⊙∇∇(η)) )dΓb
  bnorm = BlockNorm((EnergyNorm(energyϕ),EnergyNorm(energyκ),EnergyNorm(energyη)))
  nparams = parse(Int,get(ENV,"YAGO_FREQ_NPARAMS","100")) # the paper uses 100
  nparams_on = 10
  nparams_first = 2
  batch = 5
  rbsolver = RBSolver(solver,Reduction(1e-4,bnorm;nparams=nparams_first);nparams_res=nparams_first,nparams_jac=nparams_first)

  VLFSROM._mkpath(dir,ranks)
  # The solves take ~10 min per parameter: the first offline batch (Halton 1:nparams_first) comes with
  # the online parameters (uniform, seed 1234), then the offline ones are extended batch by
  # batch. Every batch is saved, so an interrupted run resumes where it stopped. `fom_cost` is
  # that of the first batch (the cost per solve is what matters, see YagoTime.jl)
  VLFSROM._load_or_compute_snapshots(dir,rbsolver,op;nparams=nparams_on,sampling=:uniform,ranks,warmup=true)
  snapshots = extend_snapshots(dir,rbsolver,op,nparams;batch,ranks)
  is_main(ranks) && println("[FN] offline and online Newmark-consistent frequency snapshots saved in $dir")

  # ROM study on the Newmark-consistent problem (the frequency-domain results of Test 3): it reuses
  # the snapshots above, so no further FE solve is needed
  rbsolver_study = RBSolver(solver,Reduction(1e-4,bnorm;nparams);nparams_res=30,nparams_jac=30,verbose=is_main(ranks))
  tols = [1e-1,1e-2,1e-3,1e-4]
  study = rom_study(dir,rbsolver_study,op,tols;nparams=nparams_on,ranks,snapshots,load_operators=false,warmup=true,
    diagnostics=false,plot_worst=false,singular_values=false)
  if is_main(ranks)
    for (tol,perf) in zip(study.tolranks,study.perfs)
      println("[convergence] tol=",tol," error=",perf.error)
    end
  end
end

with_mpi() do distribute
  main(distribute,(4,4,2))
end
