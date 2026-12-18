function Arrays.evaluate!(
  cache,
  k::LinearCombinationMap{<:Integer},
  v::AbstractArray,
  fx::AbstractVector{T}
  ) where T<:Number

  z = zero(Gridap.Fields.linear_combination_eltype(v,fx))
  if length(fx) != size(v,1)
    return z
  end
  @inbounds for i in eachindex(fx)
    z += outer(fx[i],v[i,k.column])
  end
  return z
end

function Arrays.evaluate!(
  cache,
  k::LinearCombinationMap{<:Integer},
  v::AbstractArray,
  fx::AbstractMatrix{T}
  ) where T<:Number

  setsize!(cache,(size(fx,1),))
  r = cache.array
  if size(fx,2) != size(v,1)
    fill!(r,zero(eltype(r)))
    return r
  end
  z = zero(eltype(r))
  @inbounds for p in 1:size(fx,1)
    rp = z
    for i in 1:size(fx,2)
      rp += outer(fx[p,i],v[i,k.column])
    end
    r[p] = rp
  end
  return r
end

function Arrays.evaluate!(
  cache,
  k::LinearCombinationMap{Colon},
  v::AbstractMatrix,
  fx::AbstractVector{T}
  ) where T<:Number

  setsize!(cache,(size(v,2),))
  r = cache.array
  if length(fx) != size(v,1)
    fill!(r,zero(eltype(r)))
    return r
  end
  @inbounds for j in eachindex(r)
    rj = zero(eltype(r))
    for i in eachindex(fx)
      rj += outer(fx[i],v[i,j])
    end
    r[j] = rj
  end
  return r
end

function Arrays.evaluate!(
  cache,
  k::LinearCombinationMap{Colon},
  v::AbstractMatrix,
  fx::AbstractMatrix{T}
  ) where T<:Number

  setsize!(cache,(size(fx,1),size(v,2)))
  r = cache.array
  if size(fx,2) != size(v,1)
    fill!(r,zero(eltype(r)))
    return r
  end
  @inbounds for p in 1:size(fx,1)
    for j in 1:size(r,2)
      rj = zero(eltype(r))
      for i in 1:size(fx,2)
        rj += outer(fx[p,i],v[i,j])
      end
      r[p,j] = rj
    end
  end
  return r
end

function Arrays.evaluate!(
  cache,
  f::BroadcastingFieldOpMap,
  a::AbstractArray{T,N},
  b::AbstractArray{S,N}
  ) where {T<:Number,S<:Number,N}

  ok = size(a) == size(b) || (length(a)==0 && length(b)==0)
  sz = length(a) >= length(b) ? size(a) : size(b)
  setsize!(cache,sz)
  r = cache.array
  if !ok
    fill!(r,zero(eltype(r)))
    return r
  end
  for i in eachindex(a)
    r[i] = f.op(a[i],b[i])
  end
  r
end

function Arrays.evaluate!(
  cache,
  f::BroadcastingFieldOpMap,
  a::AbstractMatrix{T},
  b::AbstractArray{S,3}
  ) where {T<:Number,S<:Number}

  np,ni = size(a)
  nj = size(b,3)
  setsize!(cache,(np,ni,nj))
  r = cache.array
  if size(a,1) != size(b,1) || !(size(b,2) == 1 || size(b,1) == 0)
    fill!(r,zero(eltype(r)))
    return r
  end
  for j in 1:nj
    for p in 1:np
      bpj = b[p,1,j]
      for i in 1:ni
        r[p,i,j] = f.op(a[p,i],bpj)
      end
    end
  end
  r
end

function Arrays.evaluate!(
  cache,
  f::BroadcastingFieldOpMap,
  b::AbstractArray{S,3},
  a::AbstractMatrix{T}
  ) where {T<:Number,S<:Number}

  np,ni = size(a)
  nj = size(b,3)
  setsize!(cache,(np,ni,nj))
  r = cache.array
  if size(a,1) != size(b,1) || !(size(b,2) == 1 || size(b,1) == 0)
    fill!(r,zero(eltype(r)))
    return r
  end
  for p in 1:np
    for j in 1:nj
      bpj = b[p,1,j]
      for i in 1:ni
        r[p,i,j] = f.op(bpj,a[p,i])
      end
    end
  end
  r
end

function Arrays.evaluate!(
  cache,
  f::BroadcastingFieldOpMap,
  a::AbstractVector{T},
  b::AbstractMatrix{S}
  ) where {T<:Number,S<:Number}

  np,ni = size(b)
  setsize!(cache,(np,ni))
  r = cache.array
  if size(a,1) != size(b,1)
    fill!(r,zero(eltype(r)))
    return r
  end
  for p in 1:np
    ap = a[p]
    for i in 1:ni
      r[p,i] = f.op(ap,b[p,i])
    end
  end
  r
end

function Arrays.evaluate!(
  cache,
  f::BroadcastingFieldOpMap,
  b::AbstractMatrix{S},
  a::AbstractVector{T}
  ) where {T<:Number,S<:Number}

  np,ni = size(b)
  setsize!(cache,(np,ni))
  r = cache.array
  if size(a,1) != size(b,1)
    fill!(r,zero(eltype(r)))
    return r
  end
  for p in 1:np
    ap = a[p]
    for i in 1:ni
      r[p,i] = f.op(b[p,i],ap)
    end
  end
  r
end

function Arrays.evaluate!(
  cache,
  f::BroadcastingFieldOpMap,
  a::AbstractVector{T},
  b::AbstractArray{S,3}
  ) where {T<:Number,S<:Number}

  np,ni,nj = size(b)
  setsize!(cache,(np,ni,nj))
  r = cache.array
  if size(a,1) != size(b,1)
    fill!(r,zero(eltype(r)))
    return r
  end
  for p in 1:np
    ap = a[p]
    for j in 1:nj
      for i in 1:ni
        r[p,i,j] = f.op(ap,b[p,i,j])
      end
    end
  end
  r
end

function Arrays.evaluate!(
  cache,
  f::BroadcastingFieldOpMap,
  b::AbstractArray{S,3},
  a::AbstractVector{T}
  ) where {T<:Number,S<:Number}

  np,ni,nj = size(b)
  setsize!(cache,(np,ni,nj))
  r = cache.array
  if size(a,1) != size(b,1)
    fill!(r,zero(eltype(r)))
    return r
  end
  for p in 1:np
    ap = a[p]
    for j in 1:nj
      for i in 1:ni
        r[p,i,j] = f.op(b[p,i,j],ap)
      end
    end
  end
  r
end
