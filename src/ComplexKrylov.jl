# GridapSolvers' GMRESSolver/FGMRESSolver assume real scalars in three places:
#  1) get_solver_caches allocates the Hessenberg matrix H, residual vector g,
#     and Givens cosines/sines c,s as plain Float64, regardless of the system's
#     eltype.
#  2) The Arnoldi/modified-Gram-Schmidt projection coefficient is computed as
#     dot(V[j+1],V[i]); since LinearAlgebra.dot(x,y)=x'y is conjugate-linear in
#     its FIRST argument, this has the wrong conjugation for complex vectors
#     (invisible for real vectors, where dot is symmetric).
#  3) The Givens-rotation update of the Hessenberg matrix and residual vector is
#     missing the conjugate of the sine `s` that the complex Givens convention
#     (c real, s complex, second row uses -conj(s), matching LAPACK's zrotg)
#     requires.
#  4) The least-squares back-substitution uses dot(H[i,i+1:j],g[i+1:j]), which
#     again conjugates the wrong operand; back-substitution needs the plain
#     (non-conjugated) product H[i,k]*g[k].
# All four are no-ops for real systems (conj(x)==x), which is why the bug is
# invisible there and only breaks convergence for genuinely complex problems.

function LinearSolvers.get_solver_caches(solver::GMRESSolver,A::AbstractMatrix{T}) where T<:Complex
  m, Pl, Pr = solver.m, solver.Pl, solver.Pr

  V  = [allocate_in_domain(A) for i in 1:m+1]
  zr = !isnothing(Pr) ? allocate_in_domain(A) : nothing
  zl = allocate_in_domain(A)

  H = zeros(T,m+1,m)
  g = zeros(T,m+1)
  c = zeros(real(T),m)
  s = zeros(T,m)
  return (V,zr,zl,H,g,c,s)
end

function LinearSolvers.get_solver_caches(solver::FGMRESSolver,A::AbstractMatrix{T}) where T<:Complex
  m = solver.m

  V  = [allocate_in_domain(A) for i in 1:m+1]
  Z  = [allocate_in_domain(A) for i in 1:m]
  zl = allocate_in_domain(A)

  H = zeros(T,m+1,m)
  g = zeros(T,m+1)
  c = zeros(real(T),m)
  s = zeros(T,m)
  return (V,Z,zl,H,g,c,s)
end

function Gridap.Algebra.solve!(x::AbstractVector{T},ns::GMRESNumericalSetup,b::AbstractVector) where T<:Complex
  solver, A, Pl, Pr, caches = ns.solver, ns.mat, ns.Pl_ns, ns.Pr_ns, ns.caches
  V, zr, zl, H, g, c, s = caches
  m   = krylov_cache_length(ns)
  log = solver.log

  fill!(V[1],zero(eltype(V[1])))
  !isnothing(zr) && fill!(zr,zero(eltype(zr)))
  fill!(zl,zero(eltype(zl)))

  krylov_residual!(V[1],x,A,b,Pl,zl)
  β    = real(norm(V[1]))
  done = init!(log,β)
  while !done
    j = 1
    V[1] ./= β
    fill!(H,zero(eltype(H)))
    fill!(g,zero(eltype(g))); g[1] = β
    while !done && !LinearSolvers.restart(solver,j)
      if j > m
        H, g, c, s = expand_krylov_caches!(ns)
        m = krylov_cache_length(ns)
      end

      fill!(V[j+1],zero(eltype(V[j+1])))
      krylov_mul!(V[j+1],A,V[j],Pr,Pl,zr,zl)
      for i in 1:j
        H[i,j] = dot(V[i],V[j+1])
        V[j+1] .= V[j+1] .- H[i,j] .* V[i]
      end
      H[j+1,j] = norm(V[j+1])
      V[j+1] ./= H[j+1,j]

      for i in 1:j-1
        γ = c[i]*H[i,j] + s[i]*H[i+1,j]
        H[i+1,j] = -conj(s[i])*H[i,j] + c[i]*H[i+1,j]
        H[i,j] = γ
      end

      c[j], s[j], _ = LinearAlgebra.givensAlgorithm(H[j,j],H[j+1,j])
      H[j,j] = c[j]*H[j,j] + s[j]*H[j+1,j]; H[j+1,j] = zero(eltype(H))
      g[j+1] = -conj(s[j])*g[j]; g[j] = c[j]*g[j]

      β  = abs(g[j+1])
      j += 1
      done = update!(log,β)
    end
    j = j-1

    for i in j:-1:1
      g[i] = (g[i] - sum(H[i,i+1:j] .* g[i+1:j])) / H[i,i]
    end

    if isnothing(Pr)
      for i in 1:j
        x .+= g[i] .* V[i]
      end
    else
      fill!(zl,zero(eltype(zl)))
      for i in 1:j
        zl .+= g[i] .* V[i]
      end
      solve!(zr,Pr,zl)
      x .+= zr
    end
    krylov_residual!(V[1],x,A,b,Pl,zl)
    β = real(norm(V[1]))
  end

  finalize!(log,β)
  return x
end

function Gridap.Algebra.solve!(x::AbstractVector{T},ns::FGMRESNumericalSetup,b::AbstractVector) where T<:Complex
  solver, A, Pl, Pr, caches = ns.solver, ns.A, ns.Pl_ns, ns.Pr_ns, ns.caches
  V, Z, zl, H, g, c, s = caches
  m   = krylov_cache_length(ns)
  log = solver.log

  fill!(V[1],zero(eltype(V[1])))
  fill!(zl,zero(eltype(zl)))

  krylov_residual!(V[1],x,A,b,Pl,zl)
  β    = real(norm(V[1]))
  done = init!(log,β)
  while !done
    j = 1
    V[1] ./= β
    fill!(H,zero(eltype(H)))
    fill!(g,zero(eltype(g))); g[1] = β
    while !done && !LinearSolvers.restart(solver,j)
      if j > m
        H, g, c, s = expand_krylov_caches!(ns)
        m = krylov_cache_length(ns)
      end

      fill!(V[j+1],zero(eltype(V[j+1])))
      fill!(Z[j],zero(eltype(Z[j])))
      krylov_mul!(V[j+1],A,V[j],Pr,Pl,Z[j],zl)
      for i in 1:j
        H[i,j] = dot(V[i],V[j+1])
        V[j+1] .= V[j+1] .- H[i,j] .* V[i]
      end
      H[j+1,j] = norm(V[j+1])
      V[j+1] ./= H[j+1,j]

      for i in 1:j-1
        γ = c[i]*H[i,j] + s[i]*H[i+1,j]
        H[i+1,j] = -conj(s[i])*H[i,j] + c[i]*H[i+1,j]
        H[i,j] = γ
      end

      c[j], s[j], _ = LinearAlgebra.givensAlgorithm(H[j,j],H[j+1,j])
      H[j,j] = c[j]*H[j,j] + s[j]*H[j+1,j]; H[j+1,j] = zero(eltype(H))
      g[j+1] = -conj(s[j])*g[j]; g[j] = c[j]*g[j]

      β  = abs(g[j+1])
      j += 1
      done = update!(log,β)
    end
    j = j-1

    for i in j:-1:1
      g[i] = (g[i] - sum(H[i,i+1:j] .* g[i+1:j])) / H[i,i]
    end

    for i in 1:j
      x .+= g[i] .* Z[i]
    end
    krylov_residual!(V[1],x,A,b,Pl,zl)
    β = real(norm(V[1]))
  end

  finalize!(log,β)
  return x
end
