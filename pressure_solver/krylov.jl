# Flexible GMRES and preconditioners.
#
# A preconditioner is a subtype of `Preconditioner` with a method
#     apply!(z, P, r)      # z ≈ A⁻¹ r
# FGMRES lets P change between calls, so a V-cycle or a CNN can be plugged in directly.

abstract type Preconditioner end


struct NoPreconditioner <: Preconditioner end
apply!(z, ::NoPreconditioner, r) = (z .= r)


# Exact solve of the singular Neumann Laplacian: remove the mean, pin one cell, sparse LU.
struct PoissonLU <: Preconditioner
    F
    pin::Int
end

function PoissonLU(L; pin=1)
    A = copy(L)
    A[pin, :] .= 0
    A[pin, pin] = 1
    return PoissonLU(lu(A), pin)
end

function apply!(z, P::PoissonLU, r)
    c = r .- sum(r) / length(r)
    c[P.pin] = 0
    z .= P.F \ c
end


struct DenseLU <: Preconditioner
    F
end
DenseLU(A::AbstractMatrix) = DenseLU(lu(A))
apply!(z, P::DenseLU, r) = (z .= P.F \ r)


# Block LU preconditioner for K = [L Bᵀ; B C], with S = C - B PL⁻¹ Bᵀ:
#     y_p = PL⁻¹ r_p
#     z_F = S⁻¹ (r_F - B y_p)
#     z_p = y_p - PL⁻¹ Bᵀ z_F
# This is K itself with L replaced by PL, so an exact PL converges in one iteration.
struct BlockPreconditioner <: Preconditioner
    PL::Preconditioner
    PS::Preconditioner
    B
    Bt
    w::Vector{Float64}
end
BlockPreconditioner(PL, PS, B, Bt) = BlockPreconditioner(PL, PS, B, Bt, zeros(size(B, 2)))

function apply!(z, P::BlockPreconditioner, r)
    n = size(P.B, 2)
    z_p, z_F = split_at(z, n)
    r_p, r_F = split_at(r, n)
    apply!(z_p, P.PL, r_p)
    apply!(z_F, P.PS, r_F .- P.B * z_p)
    apply!(P.w, P.PL, P.Bt * z_F)
    z_p .-= P.w
    return z
end

split_at(x, n) = (view(x, 1:n), view(x, n+1:length(x)))


# ---------------------------------------------------------------------------
# FGMRES (right preconditioned, restarted)
# ---------------------------------------------------------------------------

struct FGMRES
    V::Matrix{Float64}     # Krylov basis
    Z::Matrix{Float64}     # preconditioned basis, Z[:, j] = P⁻¹ V[:, j]
    H::Matrix{Float64}     # Hessenberg matrix (rotated to upper triangular)
    cs::Vector{Float64}    # Givens rotations
    sn::Vector{Float64}
    g::Vector{Float64}     # rotated residual vector
    w::Vector{Float64}
    restart::Int
    maxiter::Int
    reltol::Float64
end

FGMRES(n; restart=30, maxiter=300, reltol=1e-9) =
    FGMRES(zeros(n, restart + 1), zeros(n, restart), zeros(restart + 1, restart),
           zeros(restart), zeros(restart), zeros(restart + 1), zeros(n),
           restart, maxiter, reltol)

# Single-threaded dot product: BLAS threading is slower than the work for these sizes.
function dot1(a, b)
    s = 0.0
    @inbounds @simd for i in eachindex(a, b)
        s += a[i] * b[i]
    end
    return s
end
norm1(a) = sqrt(dot1(a, a))


"""Solve A x = b starting from x. Returns (iterations, relative residual)."""
function solve!(x, A, b, P, s::FGMRES)
    bnorm = norm1(b)
    bnorm == 0 && return (x .= 0; (0, 0.0))
    tol = s.reltol * bnorm

    iters = 0
    while true
        mul!(s.w, A, x)
        s.w .= b .- s.w
        β = norm1(s.w)
        (β <= tol || iters >= s.maxiter) && return iters, β / bnorm

        s.V[:, 1] .= s.w ./ β
        s.g .= 0
        s.g[1] = β
        k = 0
        while k < s.restart && iters < s.maxiter && abs(s.g[k+1]) > tol
            k += 1
            iters += 1
            arnoldi!(s, A, P, k)
            givens!(s, k)
        end

        y = UpperTriangular(s.H[1:k, 1:k]) \ s.g[1:k]
        mul!(x, view(s.Z, :, 1:k), y, 1.0, 1.0)
    end
end

# New column j of the Krylov basis (modified Gram-Schmidt).
function arnoldi!(s, A, P, j)
    V, H, w = s.V, s.H, s.w
    z = view(s.Z, :, j)
    apply!(z, P, view(V, :, j))
    mul!(w, A, z)
    for i in 1:j
        H[i, j] = dot1(view(V, :, i), w)
        w .-= H[i, j] .* view(V, :, i)
    end
    H[j+1, j] = norm1(w)
    H[j+1, j] > 0 && (V[:, j+1] .= w ./ H[j+1, j])
end

# Rotate column j of H to upper triangular; g[j+1] becomes the residual norm.
function givens!(s, j)
    H, cs, sn, g = s.H, s.cs, s.sn, s.g
    for i in 1:j-1
        H[i, j], H[i+1, j] = cs[i]*H[i, j] + sn[i]*H[i+1, j], -sn[i]*H[i, j] + cs[i]*H[i+1, j]
    end
    ρ = hypot(H[j, j], H[j+1, j])
    cs[j], sn[j] = H[j, j] / ρ, H[j+1, j] / ρ
    H[j, j], H[j+1, j] = ρ, 0.0
    g[j], g[j+1] = cs[j] * g[j], -sn[j] * g[j]
end
