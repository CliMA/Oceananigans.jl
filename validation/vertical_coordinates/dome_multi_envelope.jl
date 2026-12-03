using Oceananigans
using Oceananigans.Units

using Oceananigans.BoundaryConditions: NormalRadiation
using Printf

function dome_model(; Nx = 110, Ny = 80, Nz = 24, Δt = 20minutes, 
                      arch = CPU(), 
                      tracer_advection = nothing,
                      momentum_advection = nothing, 
                      open_boundaries = true, 
                      outflow_timescale = Inf, 
                      weno_order = 7, 
                      coordinate = :zstar,
                      explicit_closure = false, 
                      f = 1e-4,
                      partial_cells = true, 
                      uniform_levels = false, 
                      hand_written_drag = true, 
                      halo = 8, 
                      bounded_tracer = false, 
                      coriolis_scheme = nothing, 
                      mitgcm_shape = true, 
                      timestepper = :SplitRungeKutta3, 
                      bottom_type = GridFittedBottom, 
                      closure = nothing)

    Lx, Ly, H = 1100kilometers, 800kilometers, 3600

    top_spacing, bottom_spacing = 50.0, 250.0
    spacings = [top_spacing + (bottom_spacing - top_spacing) * (k - 1) / (Nz - 1) for k in Nz:-1:1]
    uniform_levels && fill!(spacings, H / Nz)
    spacings .*= H / sum(spacings)
    z_faces = vcat(-H, -H .+ cumsum(spacings))
    z_faces[end] = 0

    common = (; size = (Nx, Ny, Nz), halo = (halo, halo, 5), x = (0, Lx), y = (0, Ly), topology = (Bounded, Bounded, Bounded))

    function bottom_height(x, y)
        in_embayment = (x > 800kilometers) & (x < 900kilometers)
        (y > 600kilometers) & !in_embayment && return 0.0
        depth = clamp(6600 - 0.01y, 600, 3600)
        return -depth
    end

    bottom = bottom_type(bottom_height)

    if coordinate === :zstar
        ug = RectilinearGrid(; common..., z=MutableVerticalDiscretization(z_faces))
        return ImmersedBoundaryGrid(ug, bottom)
    elseif coordinate === :sigma
        ug = RectilinearGrid(; common..., z=MultiEnvelopeVerticalDiscretization(z_faces; formulation=LinearEnvelope()))
        materialize_envelopes!(ug, bottom)   # follow the large-scale shape; the sill punches above → immersed
        return ug # ImmersedBoundaryGrid(ug, bottom)
    end

    g, α = 9.80616, 2e-4
    b₀, h₀, hₑ = 0.019, 300.0, 600.0
    u₀ = sqrt(h₀ * b₀)
    N² = 2.3e-3^2

    shape(ζ) = ζ ≥ 1/5 ? 1.0 : ζ > -1/7 ? (mitgcm_shape ? 3ζ / (ζ + 1) : ζ / (3 * (ζ + 1))) + 1/2 : 0.0
    plume_height(x) = h₀ * exp(-(x - 800kilometers) * f / u₀)
    plume_coordinate(x, z) = (z - plume_height(x) + hₑ + 1e-3) / plume_height(x)

    inflow_v(x, z) = -u₀ * exp(-(x - 800kilometers) * f / u₀) * (1 - shape(plume_coordinate(x, z)))
    inflow_buoyancy(x, z) = min(-b₀ * (1 - shape(plume_coordinate(x, z))), N² * z)
    background_temperature(z) = z / 360 + 20
    inflow_temperature(x, z) = inflow_buoyancy(x, z) / (g * α) + 20

    inflow_mask(x, y, z) = (x > 800kilometers) & (x < 900kilometers) & (y > 780kilometers) ? 1.0 : 0.0
    sponge_mask(x, y, z) = max(0, 1 - x / 50kilometers)

    inflow_rate = 1 / 3hours
    sponge_rate = 1 / 1day

    v_forcing = (Relaxation(rate = inflow_rate, mask = inflow_mask, target = (x, y, z, t) -> inflow_v(x, z)), Relaxation(rate = sponge_rate, mask = sponge_mask))
    u_forcing = Relaxation(rate = sponge_rate, mask = sponge_mask)
    T_forcing = (Relaxation(rate = inflow_rate, mask = inflow_mask, target = (x, y, z, t) -> inflow_temperature(x, z)), Relaxation(rate = sponge_rate, mask = sponge_mask, target = (x, y, z, t) -> background_temperature(z)))
    c_forcing = (Relaxation(rate = inflow_rate, mask = inflow_mask, target = 1), Relaxation(rate = sponge_rate, mask = sponge_mask))

    drag = BulkDrag(coefficient = 2e-3)

    Cᴰ = 2e-3

    @inline ϕ²(i, j, k, grid, u) = @inbounds u[i, j, k]^2
    @inline speedU(i, j, k, grid, fields) = sqrt(fields.u[i, j, k]^2 + Oceananigans.Operators.active_weighted_ℑxyᶠᶜᶜ(i, j, k, grid, ϕ², fields.v))
    @inline speedV(i, j, k, grid, fields) = sqrt(fields.v[i, j, k]^2 + Oceananigans.Operators.active_weighted_ℑxyᶜᶠᶜ(i, j, k, grid, ϕ², fields.u))
    @inline u_bed(i, j, grid, clock, fields, Cᴰ) = @inbounds -Cᴰ * fields.u[i, j, 1] * speedU(i, j, 1, grid, fields)
    @inline v_bed(i, j, grid, clock, fields, Cᴰ) = @inbounds -Cᴰ * fields.v[i, j, 1] * speedV(i, j, 1, grid, fields)
    @inline u_immersed(i, j, k, grid, clock, fields, Cᴰ) = @inbounds -Cᴰ * fields.u[i, j, k] * speedU(i, j, k, grid, fields)
    @inline v_immersed(i, j, k, grid, clock, fields, Cᴰ) = @inbounds -Cᴰ * fields.v[i, j, k] * speedV(i, j, k, grid, fields)

    if hand_written_drag
        u_bed_bc = FluxBoundaryCondition(u_bed, discrete_form = true, parameters = Cᴰ)
        v_bed_bc = FluxBoundaryCondition(v_bed, discrete_form = true, parameters = Cᴰ)
        u_immersed_bc = ImmersedBoundaryCondition(bottom = FluxBoundaryCondition(u_immersed, discrete_form = true, parameters = Cᴰ))
        v_immersed_bc = ImmersedBoundaryCondition(bottom = FluxBoundaryCondition(v_immersed, discrete_form = true, parameters = Cᴰ))
    end

    if open_boundaries
        radiation = NormalRadiation(inflow_timescale = 0, outflow_timescale = outflow_timescale)

        inflow_transport(x) = sum(inflow_v(x, zᶜ) * Δz for (zᶜ, Δz) in zip((z_faces[1:end-1] .+ z_faces[2:end]) ./ 2, diff(z_faces)) if zᶜ > -hₑ)
        in_channel(x) = (x > 800kilometers) & (x < 900kilometers)

        v_north = NormalFlowBoundaryCondition((x, z, t) -> in_channel(x) ? inflow_v(x, z) : 0.0; scheme = radiation)
        u_west = NormalFlowBoundaryCondition(0; scheme = radiation)
        T_north = ValueBoundaryCondition((x, z, t) -> inflow_temperature(x, z))
        T_west = ValueBoundaryCondition((y, z, t) -> background_temperature(z); scheme = radiation)
        c_north = ValueBoundaryCondition(1; scheme = radiation)
        c_west = ValueBoundaryCondition(0; scheme = radiation)

        xᶜ = xnodes(underlying_grid, Center())
        external_transport = reshape([in_channel(x) ? inflow_transport(x) : 0.0 for x in xᶜ], Nx, 1, 1)
        V_north = GravityWaveRadiationBoundaryCondition((external_transport, 0); gravitational_acceleration = g)
        U_west = GravityWaveRadiationBoundaryCondition((0, 0); gravitational_acceleration = g)

        u_north = ValueBoundaryCondition(0; scheme = radiation)
        v_west = ValueBoundaryCondition(0; scheme = radiation)

        bed_drag = ImmersedBoundaryCondition(bottom = drag)
        if hand_written_drag
            u_bcs = FieldBoundaryConditions(bottom = u_bed_bc, immersed = u_immersed_bc, west = u_west, north = u_north)
            v_bcs = FieldBoundaryConditions(bottom = v_bed_bc, immersed = v_immersed_bc, north = v_north, west = v_west)
        else
            u_bcs = FieldBoundaryConditions(bottom = drag, immersed = bed_drag, west = u_west, north = u_north)
            v_bcs = FieldBoundaryConditions(bottom = drag, immersed = bed_drag, north = v_north, west = v_west)
        end
        T_bcs = FieldBoundaryConditions(north = T_north, west = T_west)
        c_bcs = FieldBoundaryConditions(north = c_north, west = c_west)
        U_bcs = FieldBoundaryConditions(underlying_grid, (Face(), Center(), nothing); west = U_west)
        V_bcs = FieldBoundaryConditions(underlying_grid, (Center(), Face(), nothing); north = V_north)
        boundary_conditions = (u = u_bcs, v = v_bcs, T = T_bcs, c = c_bcs, U = U_bcs, V = V_bcs)
        forcing = NamedTuple()
    else
        u_bcs = FieldBoundaryConditions(bottom = drag, immersed = drag)
        v_bcs = FieldBoundaryConditions(bottom = drag, immersed = drag)
        boundary_conditions = (u = u_bcs, v = v_bcs)
        forcing = (u = u_forcing, v = v_forcing, T = T_forcing, c = c_forcing)
    end

    weno = WENO(order = weno_order)
    tracer_weno = bounded_tracer ? WENO(order = weno_order, bounds = (0, 1)) : weno
    tracer_advection = something(tracer_advection, tracer_weno)
    momentum_advection = momentum_advection === :none ? nothing : something(momentum_advection, weno)

    closure = !isnothing(closure) ? closure :  explicit_closure ? (HorizontalScalarDiffusivity(ν = 5, κ = (T = 10, c = 0)), VerticalScalarDiffusivity(ν = 5e-2, κ = 0)) : nothing

    buoyancy = SeawaterBuoyancy(gravitational_acceleration = g, constant_salinity = 0, equation_of_state = LinearEquationOfState(thermal_expansion = α, haline_contraction = 0))
    free_surface = SplitExplicitFreeSurface(grid; substeps=100, gravitational_acceleration = g)

    model = HydrostaticFreeSurfaceModel(grid; momentum_advection, tracer_advection, closure, buoyancy, free_surface,
                                        coriolis = isnothing(coriolis_scheme) ? FPlane(; f) : FPlane(; f, scheme = coriolis_scheme), tracers = (:T, :c), timestepper,
                                        vertical_coordinate = ZStarCoordinate(),
                                        boundary_conditions)

    set!(model, T = (x, y, z) -> background_temperature(z))

    return model
end

function dome_simulation(model, filename; stop_time = 20days, save_interval = 3hours, Δt = 10minutes)
    sim = Simulation(model; stop_time, Δt)
    out = merge(model.velocities, model.tracers, (; η = model.free_surface.displacement))
    sim.output_writers[:fields] = JLD2Writer(model, out; schedule = TimeInterval(save_interval), filename, overwrite_files=true)
    return sim
end
