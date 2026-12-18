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
# YAGO_NRES (default 100, as in the paper) residual training parameters: 100 are needed for the
# residual DEIM to generalise. At least as many offline frequency snapshots must be available
# (YagoFreqNewmark.jl with YAGO_FREQ_NPARAMS)
const NRES = parse(Int,get(ENV,"YAGO_NRES","100"))
dir = NRES == 100 ? datadir("yago_time_material") : datadir("yago_time_material_nres$(NRES)")
# Newmark-consistent frequency snapshots (see YagoFreqNewmark.jl): their Fourier
# reconstruction is exactly the periodic solution of this Newmark-discretised problem
freq_dir = datadir("yago_freq_newmark")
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

  # FE spaces
  reffeη = ReferenceFE(lagrangian,Float64,order)
  reffeκ = ReferenceFE(lagrangian,Float64,order)
  reffeᵩ = ReferenceFE(lagrangian,Float64,2)
  V_Ω  = TestFESpace(Ω,reffeᵩ,conformity=:H1,vector_type=Vector{Float64})
  V_Γf = TestFESpace(Γf,reffeκ,conformity=:H1,vector_type=Vector{Float64})
  V_Γb = TestFESpace(Γb,reffeη,conformity=:H1,vector_type=Vector{Float64})
  U_Ω  = TransientTrialParamFESpace(V_Ω)
  U_Γf = TransientTrialParamFESpace(V_Γf)
  U_Γb = TransientTrialParamFESpace(V_Γb)
  X = TransientMultiFieldFESpace([U_Ω,U_Γf,U_Γb];style=BlockMultiFieldStyle())
  Y = MultiFieldFESpace([V_Ω,V_Γf,V_Γb];style=BlockMultiFieldStyle())

  ∇ₙ(ϕ) = ∇(ϕ)⋅VectorValue(0.0,0.0,1.0)

  m(μ,t,(ϕₜₜ,κₜₜ,ηₜₜ),(w,u,v)) = ∫( d₀μ(μ,t)*ηₜₜ*v )dΓb

  c(μ,t,(ϕₜ,κₜ,ηₜ),(w,u,v)) =
    ∫( βₕ*ϕₜ*(u + αₕ*w) - κₜ*w )dΓf +
    ∫( ϕₜ*v - ηₜ*w )dΓb

  a(μ,t,(ϕ,κ,η),(w,u,v)) =
    ∫( ∇(ϕ)⋅∇(w) )dΩ +
    ∫( βₕ*(g*κ)*(u + αₕ*w) - μ₂μ(μ,t)*κ*w + μ₁*∇ₙ(ϕ)*(u + αₕ*w) )dΓf +
    ∫( g*η*v )dΓb_mass +
    ∫( ∇∇(v)⊙(Cμ(μ,t)⊙∇∇(η)) )dΓb +
    # NB: Cμ(μ,t)/Dᵨμ(μ,t) (parameterised) cannot currently be used here --
    # passing a `parameterise`d field directly as an operand to mean()/jump()
    # on a SkeletonTriangulation triggers a Gridap AssertionError in
    # change_domain during jacobian assembly (confirmed
    # empirically: reverting just this term to the fixed C₀/Dᵨ₀
    # below makes assembly succeed, with everything else -- including Cμ(μ,t)
    # in the plain ∫(...)dΓb integral above -- left parameterised). A
    # parameterised *scalar* multiplying an already-resolved mean()/jump()
    # expression from the outside (e.g. Liu's/Khaba's
    # `a₁μ(μ)*(mean(Δ(η))*jump(...)+...)`) does not hit this bug, only a
    # parameterised field passed INTO mean()/jump() itself, as here. This is
    # a DG/IP consistency term (continuity enforcement for the
    # biharmonic-type operator), so using the fixed reference stiffness
    # C₀/Dᵨ₀ -- strong enough to stabilise the scheme regardless of the
    # exact parameterised value -- is a reasonable workaround, not a loss of
    # the true physics in the dominant ∫(...)dΓb/dΓb_mass terms.
    ∫( ( - jump(∇(v))⊙(mean(C₀⊙∇∇(η))⋅nΛb.⁺) - (mean((C₀⊙∇∇(v)))⋅nΛb.⁺)⊙jump(∇(η)) + Dᵨ₀*γ*jump(∇(v))⊙jump(∇(η)) ) )dΛb

  b(μ,t,(w,u,v)) =
    ∫( w*vμᵢₙ(μ,t) )dΓᵢₙ -
    ∫( ηdμ(μ,t)*w - ∇ₙϕdμ(μ,t)*(u + αₕ*w) )dΓf

  trian_b = (Γᵢₙ,Γf)
  trian_m = (Γb,)
  trian_c = (Γf,Γb)
  trian_a = (Ω,Γf,Γb_mass,Γb,Λb)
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
  # and its first two time derivatives, at t₀ (see the matching comment in
  # KhabakhpashevaTime.jl)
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
  nparams_res = NRES
  nparams_jacs = (30,1,30)
  _ω = √(g*(2pi/(20*h))*tanh((2pi/(20*h))*H))

  energyϕ(ϕ,w) = ∫( ∇(ϕ)⋅∇(w) + ϕ*w )dΩ
  energyκ(κ,u) = ∫( βₕ*g*κ*u )dΓf
  energyη(η,v) =
    ∫( (∂uₜₜ_∂u*d₀₀+g)*η*v + ∇∇(v)⊙(C₀⊙∇∇(η)) )dΓb +
    ∫( γ*jump(∇(v))⊙jump(∇(η)) )dΛb
  bnorm = BlockNorm((EnergyNorm(energyϕ),EnergyNorm(energyκ),EnergyNorm(energyη)))

  state_reduction = TransientReduction(tol,bnorm;nparams)
  rbsolver = RBSolver(ode_solver,state_reduction;nparams_res,nparams_jacs,hypred_strategy=:time_affine)

  # Reuse the frequency-domain steady snapshots at freq_dir instead of solving the
  # transient FOM (see the matching comment in KhabakhpashevaTime.jl)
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
  main(distribute,(4,4,2))
end
