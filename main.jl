# import Pkg; Pkg.add("FileIO")
# import Pkg; Pkg.add("CairoMakie")
# import Pkg; Pkg.add("Interpolations")
# import Pkg; Pkg.add("IterativeSolvers")
# import Pkg; Pkg.add("ProfileView")

ENV["GKSwstype"] = "100"
using SparseArrays
using LinearAlgebra
using SuiteSparse
# using ProfileView

include("utils.jl");                             using .utils
include("initial_condition.jl");                 using .ic
include("boundary_condition/bc.jl");             using .bc
include("convection.jl");                        using .convection
include("time_discretization/bdf2.jl");          using .bdf2
include("time_discretization/first_order.jl");   using .first_order
include("pressure_solver/simple.jl");            using .simple
include("plot.jl");                              using .plot_utils


function calculate_stable_dt(u, v, grid; CFL=0.5)
    # The convective term handles explicit while the diffusive term is handled implicitly. 
    # Therefore, the CFL condition is based on the convective term only.
    h = grid.h
    u_max = maximum(abs.(u)) + 1e-10
    v_max = maximum(abs.(v)) + 1e-10

    return CFL / (u_max/h + v_max/h)
end


function main()
    # Set simulation parameters
    h = 0.05
    Lx, Ly = 12, 4.1
    Nx, Ny = round(Int, Lx / h), round(Int, Ly / h)

    U_max   = 5
    total_time = 20.0

    cylinder_obj = (4, 2, 0.5)  # (x_center, y_center, radius)

    D  = 2 * cylinder_obj[3]   # cylinder diameter
    nu = 0.015
    Re = U_max * D / nu        # Reynolds number based on diameter

    println("Reynolds number: ", Re)
    println("Viscosity: ", nu)

    horizontal_velocity = horizontal_velocity_profile(Ny, U_max)
    grid, u, v, p, u_star, v_star, cylinder_lagrangian = initial_condition(Nx, Ny, horizontal_velocity, cylinder_obj; domain_size=(Lx, Ly))
    dt = calculate_stable_dt(u, v, grid; CFL=0.5)
    dt = 0.001     # 3rd-order explicit convection needs Courant (|u|+|v|) dt/h <~ 0.35; peak |u|+|v| ~ 16 in the wake
    println("Time step: ", dt)

    orbit_radius = 0.0 #1.0
    omega        = 2π / 5.0

    # Define common operators
    n_u = Ny * (Nx + 1)
    n_v = (Ny + 1) * Nx
    ops = utils.build_operators(Nx, Ny, grid.h; convection=:quick)    # :quick (WaterLily), :upwind3, :upwind1

    A_u = sparse(I, n_u, n_u) - (2dt / 3) * nu * ops.L_u    # Second order backward differentiation formula (BDF2) for time discretization
    A_v = sparse(I, n_v, n_v) - (2dt / 3) * nu * ops.L_v
    A_u = lu(A_u)
    A_v = lu(A_v)

    # Time-stepping loop
    t    = 0.0
    step = 0

    u_prev = copy(u)
    v_prev = copy(v)

    # Lagrangian forces
    F = zeros(length(cylinder_lagrangian.X), 2)  # (Fx, Fy) for each marker

    plot_every =  round(Int, 0.005 / dt) # Plot every 0.1 seconds

    # Pressure cells just upstream / downstream of the cylinder on its centerline
    xc, yc, R = cylinder_obj
    i_front = argmin(abs.(grid.x_p .- (xc - R - grid.h)))
    i_rear  = argmin(abs.(grid.x_p .- (xc + R + grid.h)))
    j_mid   = argmin(abs.(grid.y_p .- yc))

    # Static IB
    vx, vy = circular_orbit_velocity(orbit_radius, omega, 0, t)
    move_cylinder!(cylinder_lagrangian, vx, vy, dt)
    Iu, Ru, Iv, Rv = ib_operators(cylinder_lagrangian, grid)
    ib_schur = ib_setup(ops, Iu, Ru, Iv, Rv; P_L=:vcycle)
    
    while t < total_time

        if step % plot_every == 0
            # plot_streamlines(u, v, grid, step, t, cylinder_lagrangian)
            # plot_horizontal_velocity(u, grid, step, t, cylinder_lagrangian)
            # plot_vertical_velocity(v, grid, step, t, cylinder_lagrangian)
            # plot_pressure(p, grid, step, t, cylinder_lagrangian)

            save_vti(u, v, p, grid, step, t, cylinder_lagrangian)
            println("Progress: ", round(t / total_time * 100, digits=2), "%")
        end
        
        # # Dynamic IB
        # vx, vy = circular_orbit_velocity(orbit_radius, omega, 0, t)
        # move_cylinder!(cylinder_lagrangian, vx, vy, dt)
        # Iu, Ru, Iv, Rv = ib_operators(cylinder_lagrangian, grid)
        # ib_schur = ib_setup(ops, Iu, Ru, Iv, Rv)

        if step == 0
            u_star, v_star = first_order.intermediate_velocity(u, v, p, ops, Nx, Ny, dt,
                                                                sparse(I, n_u, n_u) - dt * nu * ops.L_u,
                                                                sparse(I, n_v, n_v) - dt * nu * ops.L_v)  # Lagrangian forces at t=0 are zero
        else
            u_star, v_star = bdf2.intermediate_velocity(u, u_prev, v, v_prev, p, ops, Nx, Ny, dt, A_u, A_v, F, Ru, Rv)
        end
        apply_vel_derichlet!(u_star, v_star, horizontal_velocity)

        u_prev .= u
        v_prev .= v

        # Debug diagnostics (pressure level is arbitrary, so report differences only)
        Fx_body = -grid.h * cylinder_lagrangian.ds * sum(F[:, 1])   # force of fluid on body = -(IB force on fluid)
        Fy_body = -grid.h * cylinder_lagrangian.ds * sum(F[:, 2])
        q_inf   = 0.5 * U_max^2 * D                                  # rho = 1
        dp_fr   = p[i_front, j_mid] - p[i_rear, j_mid]
        println("----- step ", step, "  t=", round(t, digits=4),
                "  max u=", maximum(u), "  max |v|=", maximum(abs, v))
        println("P  front-rear=", dp_fr, "  range=", maximum(p) - minimum(p))
        println("F  drag=", Fx_body, "  lift=", Fy_body, "  Cd=", Fx_body / q_inf, "  Cl=", Fy_body / q_inf)

        u, v, delta_p, delta_Fx, delta_Fy = simple.simple_step(ib_schur, ops, Iu, Ru, Iv, Rv, u_star, v_star, dt; u_body=vx, v_body=vy)
        apply_vel_derichlet!(u, v, horizontal_velocity)
        p .+= reshape(delta_p, size(p))
        F[:, 1] .+= reshape(delta_Fx, size(F[:, 1]))
        F[:, 2] .+= reshape(delta_Fy, size(F[:, 2]))

        t    += dt
        step += 1
    end
end


if abspath(PROGRAM_FILE) == @__FILE__
    main()
end

