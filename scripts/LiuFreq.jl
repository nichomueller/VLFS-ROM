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
using GridapGmsh
using GridapSolvers
using GridapSolvers.LinearSolvers
using GridapSolvers.BlockSolvers
import GridapDistributed: DistributedTriangulation,with_ghost
import GridapROMs.RBSteady: num_offline_params

# Fixed parameters
m₀ = 500
# E₀=1e9 makes ρb≈101.37, too small relative to Lb=300 (need ρb>Lb/1.99≈150.75
# for the μ[2] interval below to be non-degenerate); E₀=5e9 gives ρb≈173.34
# and a healthy interval width. Note EI_ref (see a₁₀ below) is *always*
# exactly 1.2e11/12=1e10 by construction, regardless of E₀ -- ρb is defined
# precisely so that it cancels out -- so this choice doesn't disturb the
# original Liu benchmark's baseline physics at all.
E₀ = 5.0e9
ρb = m₀*(1.2e11 / E₀)^(-1/3)
H₀ = 60
Lb = 300.0
xb₀ = 1800.0 # beam start (global x-coordinate); from Liu.msh: beam = Line(8),
             # connecting Point(1800,45) to Point(2100,45), i.e. x ∈ [1800,2100]

# Numerics (space discretization)
order = 4
h = Lb/50
γ = 1.0*order*(order-1)/h
βₕ = 0.5

# Material (beam cross-section) parameterisation: the beam's areal mass m_b
# varies linearly along its length, m_b(μ,x) = m₀*(μ[2] + μ[3]*(x[1]-xb₀)),
# with μ[3] ∈ (0,1) controlling how much the thickness varies from one end of
# the beam to the other, and μ[2] the (ρb-scaled) thickness at the beam's
# start x=xb₀. We keep h_b = m_b/ρb within (0.01,2)*m₀ for every x along the
# beam -- NOT (0.01,2)*m_b, which would be circular (h_b appears on both
# sides) -- by bounding μ[2] ∈ (0.01*ρb, 2*ρb-Lb): the lower bound binds at
# x=xb₀ for any μ[3], the upper bound at x=xb₀+Lb with μ[3] at its largest
# allowed value (1).
mb(μ) = x -> m₀ * (μ[2] + μ[3]*(x[1]-xb₀))
hb(μ) = x -> mb(μ)(x) / ρb
Ib(μ) = x -> hb(μ)(x)^3/12
EI(μ) = x -> E₀*Ib(μ)(x)

# Physics
g = 9.81
ρ = 1025
d₀(μ) = x -> mb(μ)(x)/ρ
a₁(μ) = x -> EI(μ)(x)/ρ
d₀₀ = m₀/ρ     # fixed reference value, used only in the (μ-independent) energy norm
a₁₀ = 1.0e10/ρ # fixed reference value (original Liu EI), used only in the energy norm

# Damping
μ₀ = 6.0
Ld = 4*Lb
xdₒᵤₜ = 9*Lb
μ₁ᵢₙ(x) = μ₀*(1.0 - sin(π/2*(x[1])/Ld))
μ₁ₒᵤₜ(x) = μ₀*(1.0 - cos(π/2*(x[1]-xdₒᵤₜ)/Ld))

# Parametric wave properties
pdomain = (20*h,30*h,0.01*ρb,2.0*ρb-Lb,0.0,1.0)
pspace = ParamSpace(pdomain)

η₀ = 0.01
λ(μ) = μ[1]
k(μ) = 2π/λ(μ)
ω(μ) = x -> √(g*k(μ)*tanh(k(μ)*H₀))
ηᵢₙ(μ) = x -> η₀*exp(im*k(μ)*x[1])
vᵢₙ(μ) = x -> (η₀*ω(μ)(x))*(cosh(k(μ)*x[2]) / sinh(k(μ)*H₀))*exp(im*k(μ)*x[1])
vzᵢₙ(μ) = x -> -im*ω(μ)(x)*η₀*exp(im*k(μ)*x[1])
αₕ(μ) = x -> -im*ω(μ)(x)/g * (1-βₕ)/βₕ
μ₂ᵢₙ(μ) = x -> μ₁ᵢₙ(x)*k(μ)
μ₂ₒᵤₜ(μ) = x -> μ₁ₒᵤₜ(x)*k(μ)
ηd(μ) = x -> μ₂ᵢₙ(μ)(x)*ηᵢₙ(μ)(x)
∇ₙϕd(μ) = x -> μ₁ᵢₙ(x)*vzᵢₙ(μ)(x)

ωμ(μ) = parameterise(ω,μ)
vμᵢₙ(μ) = parameterise(vᵢₙ,μ)
αμₕ(μ) = parameterise(αₕ,μ)
μμ₂ᵢₙ(μ) = parameterise(μ₂ᵢₙ,μ)
μμ₂ₒᵤₜ(μ) = parameterise(μ₂ₒᵤₜ,μ)
ηdμ(μ) = parameterise(ηd,μ)
∇ₙϕdμ(μ) = parameterise(∇ₙϕd,μ)
d₀μ(μ) = parameterise(d₀,μ)
a₁μ(μ) = parameterise(a₁,μ)

# I/O
dir = datadir("liu_freq_material")
mkpath(dir)
meshfile = datadir("models/Liu.msh")

# GmshDiscreteModel partitions purely by cell-graph balance (Metis.partition), with no
# awareness of tags. The "beam" tag is geometrically narrow relative to the whole mesh
# (300 of ~4500 length units): empirically, Metis puts ALL of its adjacent cells (and
# their immediate neighbourhood) on a single rank (out of 4), leaving the other 3 with a
# genuinely empty local Γb, which crashes downstream (Λb=Skeleton(Γb) has no cells to
# build a glue from there, and nothing else -- e.g. with_ghost -- reaches those ranks
# either, since they are not even adjacent to the beam-owning one).
#
# A first fix -- round-robin reassigning every beam cell's rank by index -- does
# guarantee each rank owns some beam cells, but destroys locality: physically adjacent
# beam cells end up on different ranks almost everywhere, so Γb's ghost layer balloons
# to 2-3x its owned-dof count on every rank (e.g. own/ghost of 41/109, 48/102, 48/149,
# 60/91), which overwhelms GridapDistributed's change_ghost! buffer sizing.
#
# liu_partition instead leaves Metis's own (already low-ghost) clustering untouched, and
# for each rank that ends up with zero beam cells, carves a single minimal corridor --
# the graph-shortest path from the beam cluster to that rank's own territory -- and
# reassigns only the cells on that path. This keeps every rank's ghost layer boundary-
# proportional (e.g. own/ghost of 4/5, 3/10, 185/12, 5/4) instead of beam-sized.
smodel_tmp = GmshDiscreteModel(meshfile)
beam_cells = get_glue(Boundary(smodel_tmp,tags="beam"),Val(num_cell_dims(smodel_tmp))).tface_to_mface

function _bfs_path_to_rank(g,start_cells,cell_to_part,r,maxdepth=400)
  n = size(g,1)
  dist = fill(-1,n)
  prev = fill(0,n)
  frontier = collect(start_cells)
  for c in frontier
    dist[c] = 0
  end
  d = 0
  while d < maxdepth
    next = Int[]
    for c in frontier
      for nb in g[:,c].nzind
        if dist[nb] == -1
          dist[nb] = d+1
          prev[nb] = c
          if cell_to_part[nb] == r
            path = [nb]
            cur = nb
            while dist[cur] > 0
              cur = prev[cur]
              push!(path,cur)
            end
            return path
          end
          push!(next,nb)
        end
      end
    end
    isempty(next) && break
    frontier = next
    d += 1
  end
  return nothing
end

function liu_partition(g,np)
  cell_to_part = GridapGmsh.Metis.partition(g,np)
  ranks_with_beam = Set(cell_to_part[beam_cells])
  missing_ranks = setdiff(1:np,ranks_with_beam)
  isempty(missing_ranks) && return cell_to_part
  claimed = Set{Int}()
  for r in missing_ranks
    avail_beam = setdiff(beam_cells,claimed)
    path = _bfs_path_to_rank(g,avail_beam,cell_to_part,r)
    @assert !isnothing(path) "liu_partition: no path found from the beam to rank $r"
    for c in path
      cell_to_part[c] = r
    end
    push!(claimed,path[end])
  end
  cell_to_part
end

function main(distribute,parts)
  ranks = distribute(LinearIndices((prod(parts),)))

  𝒯_Ω = GmshDiscreteModel(ranks,datadir("models/Liu.msh"))

  # Triangulations
  Ω = Interior(𝒯_Ω)
  Γᵢₙ = Boundary(𝒯_Ω,tags="inlet")

  # Γb (and Γb_mass) are now spread across every rank by liu_partition above, and are built
  # directly from the "beam" tag on the full distributed model (not as a masked view of one
  # combined boundary -- that combination is the one that hits a Gridap bug in Skeleton's glue
  # construction for this unstructured model, `PosNegPartition`/`get_glue` index out of bounds,
  # reproducible even in serial). They are owned-only: integrating on
  # a with_ghost triangulation counts the cells at the partition borders once per rank (7 of
  # the 49 beam cells twice: length 342.9 instead of 300). Skeleton adds back the ghost cells
  # it needs for the jump()/mean() at the partition borders
  Γb = Boundary(𝒯_Ω,tags="beam")
  # Separate (object-distinct) triangulation for the mass-type sub-term of the beam
  # jacobian, bundled elsewhere with the (now parameterised) bending sub-term in the
  # same weak form integral: this split is needed.
  Γb_mass = Boundary(𝒯_Ω,tags="beam")
  Λb = Skeleton(Γb)

  # the remaining boundary pieces are unaffected (they are not geometrically narrow,
  # and do not feed a Skeleton), and are still built per-tag, owned-only, as before
  Γd1,Γd2,Γf,Γκ = map(local_views(𝒯_Ω)) do 𝒯_Ω
    Γd1 = Boundary(𝒯_Ω,tags="damping_in")
    Γd2 = Boundary(𝒯_Ω,tags="damping_out")
    Γf = Boundary(𝒯_Ω,tags="free_surface")
    Γκ = Boundary(𝒯_Ω,tags=["free_surface","damping_in","damping_out"])
    Γd1,Γd2,Γf,Γκ
  end |> tuple_of_arrays
  Γd1 = DistributedTriangulation(Γd1,𝒯_Ω)
  Γd2 = DistributedTriangulation(Γd2,𝒯_Ω)
  Γf = DistributedTriangulation(Γf,𝒯_Ω)
  Γκ = DistributedTriangulation(Γκ,𝒯_Ω)

  # Measures
  degree = 2*order
  dΩ = Measure(Ω,degree)
  dΓb = Measure(Γb,degree)
  dΓb_mass = Measure(Γb_mass,degree)
  dΓd1 = Measure(Γd1,degree)
  dΓd2 = Measure(Γd2,degree)
  dΓf = Measure(Γf,degree)
  dΓᵢₙ = Measure(Γᵢₙ,degree)
  dΛb = Measure(Λb,degree)

  # Normals
  nΛb = get_normal_vector(Λb)

  # FE spaces
  reffe = ReferenceFE(lagrangian,Float64,order)
  # Built from 𝒯_Ω (the model) rather than Ω (its full-domain Interior
  # triangulation): under a genuine (n≥2-rank) distributed partition, FESpace
  # construction from a Triangulation routes through `get_active_model`,
  # which hits a Gridap bug (`compute_active_model`'s GridPortion branch
  # wrongly assumes the triangulation's glue is trivial/identity) whenever
  # the triangulation covers the entire -- already nontrivially partitioned
  # -- background model. Building directly from the model sidesteps that
  # code path entirely (FESpace(model,...) never calls get_active_model) and
  # is equivalent here since Ω is the unrestricted Interior of 𝒯_Ω.
  V_Ω  = TestFESpace(𝒯_Ω,reffe,conformity=:H1,vector_type=Vector{ComplexF64})
  V_Γκ = TestFESpace(Γκ,reffe,conformity=:H1,vector_type=Vector{ComplexF64})
  V_Γb = TestFESpace(Γb,reffe,conformity=:H1,vector_type=Vector{ComplexF64})
  U_Ω  = ParamTrialFESpace(V_Ω)
  U_Γκ = ParamTrialFESpace(V_Γκ)
  U_Γb = ParamTrialFESpace(V_Γb)
  style_p = BlockMultiFieldStyle(2,(1,2),(3,1,2))
  X = MultiFieldFESpace([U_Ω,U_Γκ,U_Γb];style=style_p)
  Y = MultiFieldFESpace([V_Ω,V_Γκ,V_Γb];style=style_p)

  # Weak form
  ∇ₙ(ϕ) = ∇(ϕ)⋅VectorValue(0.0,1.0)
  a(μ,(ϕ,κ,η),(w,u,v)) =
    ∫( ∇(ϕ)⋅∇(w) )dΩ +
    ∫( βₕ*(u + αμₕ(μ)*w)*(g*κ - im*ωμ(μ)*ϕ) + im*ωμ(μ)*w*κ )dΓf   +
    ∫( βₕ*(u + αμₕ(μ)*w)*(g*κ - im*ωμ(μ)*ϕ) + im*ωμ(μ)*w*κ - μμ₂ᵢₙ(μ)*κ*w + μ₁ᵢₙ*∇ₙ(ϕ)*(u + αμₕ(μ)*w) )dΓd1    +
    ∫( βₕ*(u + αμₕ(μ)*w)*(g*κ - im*ωμ(μ)*ϕ) + im*ωμ(μ)*w*κ - μμ₂ₒᵤₜ(μ)*κ*w + μ₁ₒᵤₜ*∇ₙ(ϕ)*(u + αμₕ(μ)*w) )dΓd2    +
    ∫( v*((-ωμ(μ)^2*d₀μ(μ) + g)*η - im*ωμ(μ)*ϕ) + im*ωμ(μ)*w*η )dΓb_mass +
    ∫( a₁μ(μ)*Δ(v)*Δ(η) )dΓb +
    ∫( a₁μ(μ)*(-jump(∇(v)⋅nΛb)*mean(Δ(η)) - mean(Δ(v))*jump(∇(η)⋅nΛb) + γ*(jump(∇(v)⋅nΛb)*jump(∇(η)⋅nΛb)) ) )dΛb

  l(μ,(w,u,v)) = ∫( vμᵢₙ(μ)*w )dΓᵢₙ - ∫( ηdμ(μ)*w - ∇ₙϕdμ(μ)*(u + αμₕ(μ)*w) )dΓd1

  trian_l = (Γᵢₙ,Γd1)
  trian_a = (Ω,Γf,Γd1,Γd2,Γb_mass,Γb,Λb)
  domains = FEDomains(trian_l,trian_a)

  op = LinearParamOperator(l,a,pspace,X,Y,domains)

  coeffs2 = [1.0 1.0;
             0.0 1.0]
  blocks2 = [LinearSystemBlock() LinearSystemBlock();
             LinearSystemBlock() LinearSystemBlock()]
  prec2 = BlockTriangularSolver(blocks2,[LUSolver(),LUSolver()],coeffs2,:upper)
  solver = FGMRESSolver(60,prec2;rtol=1.e-6,verbose=is_main(ranks))

  tol = 1e-4
  nparams = 50
  nparams_res = 30
  nparams_jac = 30
  _λ = 20*h
  _k = 2π/_λ
  _ω = √(g*_k*tanh(_k*H₀))

  dΓκ = Measure(Γκ,degree)
  energyϕ(ϕ,w) = ∫( ∇(ϕ)⋅∇(w) + ϕ*w )dΩ
  energyκ(κ,u) = ∫( βₕ*g*κ*u )dΓκ
  energyη(η,v) =
    ∫( (-_ω^2*d₀₀+g)*η*v + a₁₀*Δ(v)*Δ(η) )dΓb +
    ∫( γ*( jump(∇(v)⋅nΛb) * jump(∇(η)⋅nΛb) ) )dΛb
  bnorm = BlockNorm((EnergyNorm(energyϕ),EnergyNorm(energyκ),EnergyNorm(energyη)))

  state_reduction = Reduction(tol,bnorm;nparams)
  rbsolver = RBSolver(solver,state_reduction;nparams_res,nparams_jac,verbose=is_main(ranks))

  tols = [1e-1,1e-2,1e-3,1e-4]
  rom_study(dir,rbsolver,op,tols;nparams=10,ranks,warmup=true,diagnostics=false,plot_worst=false,singular_values=false)
end

with_mpi() do distribute
  main(distribute,(2,2))
end
