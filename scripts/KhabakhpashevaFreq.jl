using DrWatson
using Gridap
using Gridap.Algebra
using Gridap.Geometry
using Gridap.FESpaces
using Gridap.CellData
using Gridap.MultiField
using GridapDistributed
using GridapROMs
using GridapROMs.RBSteady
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
m = 8.36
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
ρ = 1025
d₀ = m/ρ
a₁ = EI₁/ρ
a₂(μ) = x -> EI₂(μ)/ρ
ξ(μ) = μ[2]
kᵣ(μ) = x -> ξ(μ)*a₁/Lb

# Numerics constants
nx = 20
ny = 5
nx_total = Int(ceil(nx/β)*ceil(LΩ/Lb))
h = LΩ / nx_total
order = 4
γ = 1.0*order*(order-1)/h
βₕ = 0.5

# Damping
μ₀ = 2.5
μ₁ᵢₙ(x) = μ₀*(1.0 - sin(π/2*(x[1])/Ld))
μ₁ₒᵤₜ(x) = μ₀*(1.0 - cos(π/2*(x[1]-xdₒᵤₜ)/Ld))

# (Parametric) wave properties
pdomain = (20*h,30*h,0.0,625.0,1.0,500.0)
pspace = ParamSpace(pdomain)

η₀ = 0.01 
λ(μ) = μ[1] # α*Lb
k(μ) = 2π/λ(μ)
ω(μ) = x -> √(g*k(μ)*tanh(k(μ)*H))
ηᵢₙ(μ) = x -> η₀*exp(im*k(μ)*x[1])
vᵢₙ(μ) = x -> (η₀*ω(μ)(x))*(cosh(k(μ)*x[2]) / sinh(k(μ)*H))*exp(im*k(μ)*x[1])
vzᵢₙ(μ) = x -> -im*ω(μ)(x)*η₀*exp(im*k(μ)*x[1])
αₕ(μ) = x -> -im*ω(μ)(x)/g * (1-βₕ)/βₕ
μ₂ᵢₙ(μ) = x -> μ₁ᵢₙ(x)*k(μ)
μ₂ₒᵤₜ(μ) = x -> μ₁ₒᵤₜ(x)*k(μ)
ηd(μ) = x -> μ₂ᵢₙ(μ)(x)*ηᵢₙ(μ)(x)
∇ₙϕd(μ) = x -> μ₁ᵢₙ(x)*vzᵢₙ(μ)(x)
c_uphi(μ) = x -> -βₕ*im*ω(μ)(x)
c_wphi(μ) = x -> -βₕ*αₕ(μ)(x)*im*ω(μ)(x)
c_ukappa = βₕ*g
c_wkappa(μ) = x -> βₕ*αₕ(μ)(x)*g + im*ω(μ)(x)
c_wkappa_d1(μ) = x -> βₕ*αₕ(μ)(x)*g + im*ω(μ)(x) - μ₂ᵢₙ(μ)(x)
c_wkappa_d2(μ) = x -> βₕ*αₕ(μ)(x)*g + im*ω(μ)(x) - μ₂ₒᵤₜ(μ)(x)
c_w_dnphi_d1(μ) = x -> μ₁ᵢₙ(x)*αₕ(μ)(x)
c_w_dnphi_d2(μ) = x -> μ₁ₒᵤₜ(x)*αₕ(μ)(x)
c_veta(μ) = x -> -ω(μ)(x)^2*d₀ + g
c_vphi(μ) = x -> -im*ω(μ)(x)
c_weta(μ) = x -> im*ω(μ)(x)

c_uphiμ(μ) = parameterise(c_uphi,μ)
c_wphiμ(μ) = parameterise(c_wphi,μ)
c_wkappaμ(μ) = parameterise(c_wkappa,μ)
c_wkappa_d1μ(μ) = parameterise(c_wkappa_d1,μ)
c_wkappa_d2μ(μ) = parameterise(c_wkappa_d2,μ)
c_w_dnphi_d1μ(μ) = parameterise(c_w_dnphi_d1,μ)
c_w_dnphi_d2μ(μ) = parameterise(c_w_dnphi_d2,μ)
c_vetaμ(μ) = parameterise(c_veta,μ)
c_vphiμ(μ) = parameterise(c_vphi,μ)
c_wetaμ(μ) = parameterise(c_weta,μ)
vμᵢₙ(μ) = parameterise(vᵢₙ,μ)
a₂μ(μ) = parameterise(a₂,μ)
kᵣμ(μ) = parameterise(kᵣ,μ)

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
dir = datadir("khaba_freq")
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

  # Owned-only triangulations, from face masks: integrating on (views of) a with_ghost surface
  # counts the cells at the partition borders once per rank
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
  V_Ω = TestFESpace(Ω,reffe,conformity=:H1,vector_type=Vector{ComplexF64})
  V_Γκ = TestFESpace(Γκ,reffe,conformity=:H1,vector_type=Vector{ComplexF64})
  V_Γη = TestFESpace(Γη,reffe,conformity=:H1,vector_type=Vector{ComplexF64})
  U_Ω = ParamTrialFESpace(V_Ω)
  U_Γκ = ParamTrialFESpace(V_Γκ)
  U_Γη = ParamTrialFESpace(V_Γη)
  style_p = BlockMultiFieldStyle(2,(1,2),(3,1,2))
  X = MultiFieldFESpace([U_Ω,U_Γκ,U_Γη];style=style_p)
  Y = MultiFieldFESpace([V_Ω,V_Γκ,V_Γη];style=style_p)

  # Weak form
  ∇ₙ(ϕ) = ∇(ϕ)⋅VectorValue(0.0,1.0)

  a(μ,(ϕ,κ,η),(w,u,v)) =
    ∫(  ∇(w)⋅∇(ϕ) )dΩ  +
    ∫(  u*ϕ*c_uphiμ(μ) + u*κ*c_ukappa + w*ϕ*c_wphiμ(μ) + w*κ*c_wkappaμ(μ) )dΓfs +
    ∫(  u*ϕ*c_uphiμ(μ) + u*κ*c_ukappa + w*ϕ*c_wphiμ(μ) + w*κ*c_wkappa_d1μ(μ) +
        u*∇ₙ(ϕ)*μ₁ᵢₙ + w*∇ₙ(ϕ)*c_w_dnphi_d1μ(μ) )dΓd1 +
    ∫(  u*ϕ*c_uphiμ(μ) + u*κ*c_ukappa + w*ϕ*c_wphiμ(μ) + w*κ*c_wkappa_d2μ(μ) +
        u*∇ₙ(ϕ)*μ₁ₒᵤₜ + w*∇ₙ(ϕ)*c_w_dnphi_d2μ(μ) )dΓd2 +
    ∫(  v*η*c_vetaμ(μ) + v*ϕ*c_vphiμ(μ) + w*η*c_wetaμ(μ)  )dΓb1_mass +
    ∫(  Δ(v)*Δ(η)*a₁  )dΓb1  +
    ∫(  v*η*c_vetaμ(μ) + v*ϕ*c_vphiμ(μ) + w*η*c_wetaμ(μ)  )dΓb2_mass +
    ∫(  Δ(v)*Δ(η)*a₂μ(μ)  )dΓb2  +
    ∫(  a₁ * ( - jump(∇(v)⋅nΛb1) * mean(Δ(η)) - mean(Δ(v)) * jump(∇(η)⋅nΛb1) + γ*( jump(∇(v)⋅nΛb1) * jump(∇(η)⋅nΛb1) ) ) )dΛb1 +
    ∫(  a₂μ(μ) * ( - jump(∇(v)⋅nΛb2) * mean(Δ(η)) - mean(Δ(v)) * jump(∇(η)⋅nΛb2) + γ*( jump(∇(v)⋅nΛb2) * jump(∇(η)⋅nΛb2) ) ) )dΛb2 +
    ∫(  (jump(∇(v)⋅nΛj) * kᵣμ(μ) * jump(∇(η)⋅nΛj)) )dΛj
  ld_w(μ) = x -> -ηd(μ)(x) + ∇ₙϕd(μ)(x)*αₕ(μ)(x)
  ld_u(μ) = x -> ∇ₙϕd(μ)(x)
  ld_wμ(μ) = parameterise(ld_w,μ)
  ld_uμ(μ) = parameterise(ld_u,μ)
  l(μ,(w,u,v)) = ∫( w*vμᵢₙ(μ) )dΓin + ∫( w*ld_wμ(μ) + u*ld_uμ(μ) )dΓd1
  
  trian_l = (Γin,Γd1)
  trian_a = (Ω,Γfs,Γd1,Γd2,Γb1_mass,Γb1,Γb2_mass,Γb2,Λb1,Λb2,Λj)
  domains = FEDomains(trian_l,trian_a)

  op = LinearParamOperator(l,a,pspace,X,Y,domains)

  coeffs2 = [1.0 1.0;
             0.0 1.0]
  blocks2 = [LinearSystemBlock() LinearSystemBlock();
            LinearSystemBlock() LinearSystemBlock()]
  prec2 = BlockTriangularSolver(blocks2,[LUSolver(),LUSolver()],coeffs2,:upper)
  solver = FGMRESSolver(60,prec2;rtol=1.e-6,verbose=VLFSROM.is_main(ranks))

  tol = 1e-4
  nparams = 50
  nparams_res = 30
  nparams_jac = 30
  _ω = √(g*(2pi/(20*h))*tanh((2pi/(20*h))*H))
  _kᵣ = 625*a₁/Lb

  dΓκ = Measure(Γκ,degree)
  energyϕ(ϕ,w) = ∫( ∇(ϕ)⋅∇(w) + ϕ*w )dΩ
  energyκ(κ,u) = ∫( βₕ*g*κ*u )dΓκ
  energyη(η,v) =
    ∫( (-_ω^2*d₀+g)*η*v )dΓb1 + ∫( (-_ω^2*d₀+g)*η*v )dΓb2 +
    ∫( a₁*Δ(v)*Δ(η) )dΓb1 + ∫( a₁*Δ(v)*Δ(η) )dΓb2 +
    ∫( γ*jump(∇(v)⋅nΛb1)*jump(∇(η)⋅nΛb1) )dΛb1 +
    ∫( γ*jump(∇(v)⋅nΛb2)*jump(∇(η)⋅nΛb2) )dΛb2 +
    ∫( _kᵣ*jump(∇(v)⋅nΛj)*jump(∇(η)⋅nΛj) )dΛj
    
  bnorm = BlockNorm((EnergyNorm(energyϕ),EnergyNorm(energyκ),EnergyNorm(energyη)))
  state_reduction = Reduction(tol,bnorm;nparams)
  rbsolver = RBSolver(solver,state_reduction;nparams_res,nparams_jac,verbose=VLFSROM.is_main(ranks))

  tols = [1e-1,1e-2,1e-3,1e-4]
  study = rom_study(dir,rbsolver,op,tols;nparams=10,ranks,warmup=true,diagnostics=false,plot_worst=false,singular_values=false)
  if VLFSROM.is_main(ranks)
    for (tol,perf) in zip(study.tolranks,study.perfs)
      println("[convergence] tol=",tol," error=",perf.error)
    end
  end
end

with_mpi() do distribute
  main(distribute,(2,2))
end
