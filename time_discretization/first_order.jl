module first_order

    using ..convection
    export intermediate_velocity


    # Backward Euler
    #   (I - dt*nu*L) * u* = u^n - dt*conv(u^n) - grad(p^n)
    function intermediate_velocity(u, v, p, ops, Nx, Ny, dt, F_u, F_v)
        u_vec = u[:]
        v_vec = v[:]
        p_vec = p[:] 

        conv_u, conv_v = convective_terms(u, v, ops)

        rhs_u = u_vec - dt * (conv_u + ops.GRAD_X * p_vec)
        rhs_v = v_vec - dt * (conv_v + ops.GRAD_Y * p_vec)

        u_star_vec = F_u \ rhs_u
        v_star_vec = F_v \ rhs_v

        return reshape(u_star_vec, Nx+1, Ny), reshape(v_star_vec, Nx, Ny+1)
    end

end
