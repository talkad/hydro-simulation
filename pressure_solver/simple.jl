module simple

    using SparseArrays, LinearAlgebra
    export simple_step, ib_setup, Preconditioner, apply!

    include("krylov.jl")
    include("multigrid.jl")

    # Pressure / IB-force system solved every time step:
    #
    #   [ L  Bᵀ ] [ p′ ]   [ rhs_p ]      L  = -L_p          Bᵀ = DIV·R
    #   [ B  C  ] [ F′ ] = [ rhs_F ]      B  = I·GRAD        C  = -I·R
    #
    # L has the constants as null space, so rhs_p and p′ are kept mean-free.

    struct SaddlePoint
        L; Bt; B; C
    end

    function LinearAlgebra.mul!(y, K::SaddlePoint, x)
        n = size(K.L, 1)
        x_p, x_F = split_at(x, n)
        y_p, y_F = split_at(y, n)
        y_p .= K.L * x_p .+ K.Bt * x_F
        y_F .= K.B * x_p .+ K.C  * x_F
        return y
    end

    struct IBSystem
        K::SaddlePoint
        P::BlockPreconditioner
        solver::FGMRES
        x::Vector{Float64}
        b::Vector{Float64}
    end

    # S = C - B PL⁻¹ Bᵀ, one pressure solve per force unknown.
    function schur_complement(PL, B, Bt, C)
        S = Matrix(C)
        z = zeros(size(B, 2))
        for j in axes(Bt, 2)
            apply!(z, PL, Vector(Bt[:, j]))
            S[:, j] .-= B * z
        end
        return S
    end

    # Preconditioner for the pressure block L:
    #   :lu      exact sparse LU (default)
    #   :vcycle  one multigrid V-cycle (2 Gauss-Seidel sweeps per level)
    #   :none    no preconditioner
    #   or any `Preconditioner` with `apply!` (e.g. a CNN).
    function pressure_preconditioner(P_L, L, ops)
        P_L isa Preconditioner && return P_L
        P_L === :lu     && return PoissonLU(L)
        P_L === :none   && return NoPreconditioner()
        P_L === :vcycle && return VCycle(L, grid_size(ops)...; sweeps=2)
        error("P_L must be :lu, :vcycle, :none or a Preconditioner")
    end

    # DIV_X maps (Nx+1)*Ny u-faces to Nx*Ny cells.
    function grid_size(ops)
        Nc, Nu = size(ops.DIV_X)
        Ny = Nu - Nc
        return Nc ÷ Ny, Ny
    end

    function ib_setup(ops, Iu, Ru, Iv, Rv; P_L=:lu, reltol=1e-9, restart=30, maxiter=1000)
        L  = -ops.L_p
        Bt = [ops.DIV_X*Ru  ops.DIV_Y*Rv]
        B  = [-(Iu*ops.DIV_X'); -(Iv*ops.DIV_Y')]
        C  = -blockdiag(sparse(Iu*Ru), sparse(Iv*Rv))

        PL = pressure_preconditioner(P_L, L, ops)
        PS = DenseLU(schur_complement(PL, B, Bt, C))

        n = size(L, 1) + size(C, 1)
        return IBSystem(SaddlePoint(L, Bt, B, C), BlockPreconditioner(PL, PS, B, Bt),
                        FGMRES(n; restart, maxiter, reltol), zeros(n), zeros(n))
    end

    function solve(ib::IBSystem, rhs_p, rhs_F)
        n = length(rhs_p)
        ib.b[1:n] .= rhs_p .- sum(rhs_p) / n
        ib.b[n+1:end] .= rhs_F
        ib.x .= 0

        iters, relres = solve!(ib.x, ib.K, ib.b, ib.P, ib.solver)
        println("FGMRES iteration count: ", iters)
        relres > ib.solver.reltol && @warn "FGMRES did not converge" iters relres

        p = ib.x[1:n]
        p .-= sum(p) / n
        return p, ib.x[n+1:end]
    end


    function simple_step(ib::IBSystem, ops, Iu, Ru, Iv, Rv, u_star, v_star, dt;
                         u_body=nothing, v_body=nothing)
        NL = size(Iu, 1)
        Ub = u_body === nothing ? zeros(NL) : u_body
        Vb = v_body === nothing ? zeros(NL) : v_body

        us = u_star[:]
        vs = v_star[:]

        rhs_p = -(3/(2dt)) .* (ops.DIV_X*us .+ ops.DIV_Y*vs .+ ops.DIV_X_bc*us)
        rhs_F =  (3/(2dt)) .* vcat(Iu*us .- Ub, Iv*vs .- Vb)

        pp, F = solve(ib, rhs_p, rhs_F)
        Fx, Fy = F[1:NL], F[NL+1:end]

        un = us .+ (2/3)*dt .* (ops.DIV_X'*pp .+ Ru*Fx)
        vn = vs .+ (2/3)*dt .* (ops.DIV_Y'*pp .+ Rv*Fy)

        return reshape(un, size(u_star)), reshape(vn, size(v_star)), pp, Fx, Fy
    end

end
