# Multigrid V-cycle preconditioner for the cell-centred Neumann Laplacian on an Nx×Ny grid
# (unknowns ordered as vec of an (Nx, Ny) array).
#
#   coarsening   : 2×2 cell aggregates, smoothed-aggregation prolongation P
#   coarse matrix: Galerkin  A_c = Pᵀ A P
#   smoother     : Gauss-Seidel (forward before, backward after the coarse correction)
#   coarsest     : exact LU

struct Level
    A::SparseMatrixCSC{Float64,Int}
    lower::LowerTriangular{Float64,SparseMatrixCSC{Float64,Int}}
    upper::UpperTriangular{Float64,SparseMatrixCSC{Float64,Int}}
    P::SparseMatrixCSC{Float64,Int}      # coarse -> this level
end

struct VCycle <: Preconditioner
    levels::Vector{Level}
    coarse::PoissonLU
    sweeps::Int
end

# Piecewise-constant prolongation: fine cell (i, j) belongs to coarse cell (⌈i/2⌉, ⌈j/2⌉).
function aggregation(Nx, Ny)
    nx, ny = cld(Nx, 2), cld(Ny, 2)
    coarse_cell = [cld(i, 2) + (cld(j, 2) - 1) * nx for j in 1:Ny for i in 1:Nx]
    return sparse(1:Nx*Ny, coarse_cell, 1.0, Nx*Ny, nx*ny), nx, ny
end

function VCycle(L, Nx, Ny; sweeps=1, coarsest=500, ω=2/3)
    levels = Level[]
    A = sparse(L)
    while size(A, 1) > coarsest
        P0, Nx, Ny = aggregation(Nx, Ny)
        P = P0 - ω * (Diagonal(1 ./ diag(A)) * (A * P0))     # smoothed aggregation
        push!(levels, Level(A, LowerTriangular(tril(A)), UpperTriangular(triu(A)), P))
        A = P' * A * P
    end
    return VCycle(levels, PoissonLU(A), sweeps)
end

function vcycle!(x, V::VCycle, k, b)
    k > length(V.levels) && return apply!(x, V.coarse, b)
    (; A, lower, upper, P) = V.levels[k]

    x .= 0
    for _ in 1:V.sweeps
        x .+= lower \ (b .- A * x)
    end

    xc = zeros(size(P, 2))
    vcycle!(xc, V, k + 1, P' * (b .- A * x))
    x .+= P * xc

    for _ in 1:V.sweeps
        x .+= upper \ (b .- A * x)
    end
    return x
end

function apply!(z, V::VCycle, r)
    vcycle!(z, V, 1, r)
    z .-= sum(z) / length(z)
end
