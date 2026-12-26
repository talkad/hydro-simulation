module bdf2

    using ..convection
    export intermediate_velocity

    # BDF2 with second-order extrapolated (explicit) convection, a.k.a. SBDF2:
    #   (I - (2dt/3)*nu*L) * u* = (4/3)u^n - (1/3)u^{n-1}
    #                             - (2dt/3)*[2conv(u^n) - conv(u^{n-1}) + grad(p^n) - R F]
    # Using conv(u^n) alone (as before) makes the convective term only first-order in time.
    function intermediate_velocity(u, u_prev, v, v_prev, p, ops, Nx, Ny, dt, F_u, F_v, F, Ru, Rv)
        u_vec      = u[:]
        u_prev_vec = u_prev[:]
        v_vec      = v[:]
        v_prev_vec = v_prev[:]
        p_vec      = p[:]

        cu_n, cv_n = convective_terms(u, v, ops)
        cu_m, cv_m = convective_terms(u_prev, v_prev, ops)
        conv_u = 2 .* cu_n .- cu_m
        conv_v = 2 .* cv_n .- cv_m

        dt2 = 2dt / 3
        rhs_u = (4/3) .* u_vec - (1/3) .* u_prev_vec - dt2 .* (conv_u +  ops.GRAD_X * p_vec - Ru * F[:, 1])
        rhs_v = (4/3) .* v_vec - (1/3) .* v_prev_vec - dt2 .* (conv_v + ops.GRAD_Y * p_vec - Rv * F[:, 2])

        u_star_vec = F_u \ rhs_u
        v_star_vec = F_v \ rhs_v

        return reshape(u_star_vec, Nx+1, Ny), reshape(v_star_vec, Nx, Ny+1)
    end

end
