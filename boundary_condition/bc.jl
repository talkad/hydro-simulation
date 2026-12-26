module bc

    export apply_vel_derichlet!

    function apply_vel_derichlet!(u, v, horizontal_velocity)
        # u[:, 1] and u[:, end] live at y = h/2 and y = Ly - h/2 (staggered grid), i.e. they are
        # interior unknowns, not wall values. No-slip for u at the top/bottom walls is imposed
        # through the ghost-cell Laplacian in utils.build_operators. Zeroing these rows here
        # created a persistent mass source in the inlet corner cells (inflow 5, outflow 0),
        # which made the accumulated pressure drift every step.
        u[1, :] .= horizontal_velocity
        u[end, :] .= u[end-1, :]

        v[1, :] .= 0.0
        v[end, :] .= v[end-1, :]  
        v[:, 1] .= 0.0
        v[:, end] .= 0.0
    end

    
end