module convection

    export convective_terms

    # Convective terms for u (Nx+1, Ny) and v (Nx, Ny+1), returned as vectors.
    # The scheme is chosen in utils.build_operators(...; convection):
    #   :quick    WaterLily's scheme: flux form ∇·(u u) with limited QUICK face values
    #   :upwind3  third-order upwind-biased, advective form (u·∇)u
    #   :upwind1  first-order upwind, advective form
    function convective_terms(u, v, ops)
        if ops.conv_scheme === :quick
            cu, cv = quick_terms(u, v, ops.h)
            return vec(cu), vec(cv)
        end
        return upwind_terms(vec(u), vec(v), ops)
    end


    # ---------------------------------------------------------------------------
    # QUICK with WaterLily's limiter (WaterLily/src/util.jl: quick, ϕu)
    # ---------------------------------------------------------------------------
    median3(a, b, c) = max(min(a, b), min(max(a, b), c))

    # Face value from the far-upwind (fu), upwind (c) and downwind (d) values.
    quick(fu, c, d) = median3((5c + 2d - fu) / 6, c, median3(10c - 9fu, c, d))

    # Value on the face between f[k] and f[k+1], upwinded with the face velocity U.
    # If the far-upwind point is outside the line it is extrapolated linearly,
    # and quick() then returns the central average (as WaterLily does at boundaries).
    function face_value(U, f, k)
        if U > 0
            fu = k > 1 ? f[k-1] : 2f[k] - f[k+1]
            return quick(fu, f[k], f[k+1])
        else
            fu = k + 2 <= length(f) ? f[k+2] : 2f[k+1] - f[k]
            return quick(fu, f[k+1], f[k])
        end
    end

    function quick_terms(u, v, h)
        Nx, Ny = size(v, 1), size(u, 2)

        # u-momentum: x-fluxes at cell centres (padded with the boundary faces),
        #             y-fluxes at cell corners (zero on the walls)
        Fx = zeros(Nx + 2, Ny)
        Fx[1, :]   .= u[1, :] .^ 2
        Fx[end, :] .= u[end, :] .^ 2
        for j in 1:Ny, k in 1:Nx
            U = (u[k, j] + u[k+1, j]) / 2
            Fx[k+1, j] = U * face_value(U, view(u, :, j), k)
        end
        Fy = zeros(Nx + 1, Ny + 1)
        for jc in 2:Ny, i in 1:Nx+1
            V = (v[max(i-1, 1), jc] + v[min(i, Nx), jc]) / 2
            Fy[i, jc] = V * face_value(V, view(u, i, :), jc - 1)
        end
        cu = (diff(Fx, dims=1) .+ diff(Fy, dims=2)) ./ h

        # v-momentum: y-fluxes at cell centres (padded with the wall faces),
        #             x-fluxes at cell corners (v = 0 at the inlet, upwind at the outlet)
        Gy = zeros(Nx, Ny + 2)
        Gy[:, 1]   .= v[:, 1] .^ 2
        Gy[:, end] .= v[:, end] .^ 2
        for k in 1:Ny, i in 1:Nx
            V = (v[i, k] + v[i, k+1]) / 2
            Gy[i, k+1] = V * face_value(V, view(v, i, :), k)
        end
        Gx = zeros(Nx + 1, Ny + 1)
        for j in 2:Ny, ic in 2:Nx+1
            U = (u[ic, j-1] + u[ic, j]) / 2
            Gx[ic, j] = ic == Nx + 1 ? U * v[Nx, j] : U * face_value(U, view(v, :, j), ic - 1)
        end
        cv = (diff(Gx, dims=1) .+ diff(Gy, dims=2)) ./ h

        return cu, cv
    end


    # ---------------------------------------------------------------------------
    # Upwind, advective form (order set by the upwind matrices in ops)
    # ---------------------------------------------------------------------------
    function upwind_terms(u, v, ops)
        v_on_u = ops.INTERP_V2U * v
        cu = max.(u, 0) .* (ops.Dx_u_b * u) .+ min.(u, 0) .* (ops.Dx_u_f * u) .+
             max.(v_on_u, 0) .* (ops.Dy_u_b * u) .+ min.(v_on_u, 0) .* (ops.Dy_u_f * u)

        u_on_v = ops.INTERP_U2V * u
        cv = max.(u_on_v, 0) .* (ops.Dx_v_b * v) .+ min.(u_on_v, 0) .* (ops.Dx_v_f * v) .+
             max.(v, 0) .* (ops.Dy_v_b * v) .+ min.(v, 0) .* (ops.Dy_v_f * v)
        return cu, cv
    end

end
