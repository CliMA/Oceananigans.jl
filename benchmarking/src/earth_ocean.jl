#####
##### Earth ocean benchmark case
#####
##### Global ocean simulation using HydrostaticFreeSurfaceModel
##### with a TripolarGrid and realistic Earth bathymetry.
#####

using SeawaterPolynomials.TEOS10: TEOS10EquationOfState

using Oceananigans.DistributedComputations: Distributed, SimplifiedGeneralizedBlockDistribution, create_cost_map, create_balanced_partition

"""
    earth_ocean(arch = CPU();
                float_type = Float32,
                Nx = 360, Ny = 180, Nz = 50,
                grid_type = "tripolar",
                momentum_advection = WENOVectorInvariant(float_type),
                tracer_advection = WENO(float_type; order=7),
                zstar_coordinate = false,
                closure = CATKEVerticalDiffusivity(float_type),
                timestepper = :SplitRungeKutta3,
                tracers = (:T, :S),
                load_balanced_partition = false)

Create a `HydrostaticFreeSurfaceModel` for the Earth ocean benchmark case
with realistic Earth bathymetry.

# Arguments
- `arch`: Architecture to run on (`CPU()` or `GPU()`)

# Keyword Arguments
- `float_type`: Floating point precision (`Float32` or `Float64`)
- `Nx, Ny, Nz`: Grid resolution (longitude, latitude, vertical)
- `grid_type`: `"tripolar"` for a TripolarGrid, `"lat_lon"` for a plain LatitudeLongitudeGrid, `"immersed_lat_lon"` for a LatitudeLongitudeGrid with bathymetry,
  or one of the grids compared with idealized bathymetry, prefixed with `"immersed_"` to add it:
  `"idealized_lat_lon"` (a LatitudeLongitudeGrid), `"rotated_lat_lon"` (a LatitudeLongitudeGrid with its pole moved,
  where supported), `"rotated_shell"` (a RotatedLatitudeLongitudeGrid with the same pole) and `"yin_yang"` (a YinYangGrid,
  with `Nx = 3Ny` cells in the core of each of its two panels)
- `zstar_coordinate`: zstar if `true`, z coordinate if `false`
- `momentum_advection`: Momentum advection scheme (default: `WENOVectorInvariant(float_type)`)
- `tracer_advection`: Tracer advection scheme (default: `WENO(float_type; order=7)`)
- `closure`: Turbulence closure (default: `CATKEVerticalDiffusivity(float_type)`)
- `timestepper`: Time stepping scheme (default: `:SplitRungeKutta3`)
- `tracers`: Tuple of tracer names (default: `(:T, :S)`)
- `load_balanced_partition`: Whether to create a load balanced partition
"""
function earth_ocean(arch = CPU();
                     float_type = Float32,
                     Nx = 360, Ny = 180, Nz = 50,
                     grid_type = "tripolar",
                     zstar_coordinate = false,
                     momentum_advection = WENOVectorInvariant(float_type),
                     tracer_advection = WENO(float_type; order=7),
                     closure = CATKEVerticalDiffusivity(float_type),
                     timestepper = :SplitRungeKutta3,
                     tracers = (:T, :S),
                     load_balanced_partition = false)

    Oceananigans.defaults.FloatType = float_type

    idealized = ("idealized_lat_lon", "rotated_lat_lon", "rotated_shell", "yin_yang")
    grid_types = ("tripolar", "lat_lon", "immersed_lat_lon", idealized..., ("immersed_" .* idealized)...)
    grid_type in grid_types || error("Unknown grid_type: $grid_type. Use one of $(join(repr.(grid_types), ", ")).")

    if load_balanced_partition && arch isa Distributed
        underlying_grid = create_underlying_grid(arch.child_architecture, grid_type, (Nx, Ny, Nz), zstar_coordinate)
    else
        underlying_grid = create_underlying_grid(arch, grid_type, (Nx, Ny, Nz), zstar_coordinate)
    end

    if grid_type in ("lat_lon", idealized...)
        grid = underlying_grid
    elseif startswith(grid_type, "immersed_") && grid_type[10:end] in idealized
        # The same bathymetry on every grid; regridded bathymetry exists only for lat-lon and tripolar grids
        grid = ImmersedBoundaryGrid(underlying_grid, PartialCellBottom(idealized_bottom_height(grid_type)); active_cells_map = true)
    else
        type_str = grid_type == "tripolar" ? "tripolar" : "latlon"
        filename = "bathymetry_$(type_str)_$(Nx)x$(Ny).jld2"
        filepath = joinpath(datadep"benchmark_bathymetry", filename)
        bottom_height = jldopen(filepath) do file
            bh = file["bottom_height"]
            ndims(bh) == 3 ? dropdims(bh, dims=3) : bh
        end

        if load_balanced_partition
            ib = PartialCellBottom(bottom_height)
            partition = arch.partition
            cost_map = create_cost_map(underlying_grid, ib)
            new_partition = create_balanced_partition(SimplifiedGeneralizedBlockDistribution(), partition, cost_map)
            new_arch = Distributed(arch.child_architecture; partition=new_partition)
            new_grid = create_underlying_grid(new_arch, grid_type, (Nx, Ny, Nz), zstar_coordinate)
            grid = ImmersedBoundaryGrid(new_grid, ib;
                active_cells_map = true
            )

        else
            grid = ImmersedBoundaryGrid(underlying_grid, PartialCellBottom(bottom_height);
                active_cells_map = true
            )
        end
    end

    # Yin-Yang panels fill their halos by interpolation from the other panel, not by extending them
    extend_halos = !contains(grid_type, "yin_yang")
    free_surface = SplitExplicitFreeSurface(; substeps=30, extend_halos)
    buoyancy = SeawaterBuoyancy(equation_of_state=TEOS10EquationOfState())
    coriolis = HydrostaticSphericalCoriolis()

    model = HydrostaticFreeSurfaceModel(grid;
        momentum_advection,
        tracer_advection,
        coriolis,
        buoyancy,
        closure,
        free_surface,
        tracers,
        timestepper
    )

    # Initial conditions: baroclinic wave excitation, with the meridional
    # temperature contrast confined to a thermocline of e-folding depth 500 m
    Tᵢ(λ, φ, z) = 30 * (1 - tanh((abs(φ) - 45) / 8)) / 2 * exp(z / 500) + rand()
    Sᵢ(λ, φ, z) = 28 - 5e-3 * z + rand()

    ic = Dict{Symbol,Any}()
    :T in tracers && (ic[:T] = Tᵢ)
    :S in tracers && (ic[:S] = Sᵢ)
    # Extra tracers beyond T/S get zero (default)

    set!(model; ic...)

    return model
end

function create_underlying_grid(arch, grid_type, (Nx, Ny, Nz), zstar_coordinate)

    depth = 5000  # meters
    z = ExponentialDiscretization(Nz, -depth, 0; scale=depth/4, mutable=zstar_coordinate)

    if grid_type == "tripolar"
        underlying_grid = TripolarGrid(arch;
            size = (Nx, Ny, Nz),
            halo = (7, 7, 7),
            z
        )
    elseif contains(grid_type, "yin_yang")
        underlying_grid = YinYangGrid(arch;
            size = (Nx, Ny, Nz),
            halo = (7, 7, 7),
            z
        )
    elseif contains(grid_type, "rotated_shell")
        underlying_grid = RotatedLatitudeLongitudeGrid(arch;
            rotated_grid_kwargs((Nx, Ny, Nz), z)...,
            north_pole = rotated_north_pole
        )
    elseif contains(grid_type, "rotated_lat_lon")
        rotation = latitude_longitude_rotation(rotated_north_pole)
        underlying_grid = LatitudeLongitudeGrid(arch; rotated_grid_kwargs((Nx, Ny, Nz), z)..., rotation)
    elseif contains(grid_type, "idealized_lat_lon")
        underlying_grid = LatitudeLongitudeGrid(arch; rotated_grid_kwargs((Nx, Ny, Nz), z)...)
    else # lat_lon or immersed_lat_lon
        underlying_grid = LatitudeLongitudeGrid(arch;
            size = (Nx, Ny, Nz),
            halo = (7, 7, 7),
            longitude = (0, 360),
            latitude = (-80, 85),
            z
        )
    end
end

# A 5000 m deep ocean with three meridional continents, a southern one, and seamounts
function idealized_bottom_height(λ, φ)
    continents = sum(exp(-((mod(λ - λc + 180, 360) - 180) / 15)^2) for λc in (20, 140, 290)) * (1 - exp(-(φ / 20)^2) * 0.5)
    antarctica = (1 + tanh((-φ - 70) / 3)) / 2
    seamounts = cosd(4λ) * cosd(6φ)
    land = max(continents, antarctica)
    return -5000 + 5200 * land + 500 * seamounts * (1 - land)
end

# The rotated grids and their unrotated counterpart span the same latitudes and longitudes in their own frames
rotated_grid_kwargs(size, z) = (; size, z, halo = (7, 7, 7), longitude = (0, 360), latitude = (-75, 75))
const rotated_north_pole = (70, 55)

# `LatitudeLongitudeGrid` takes a rotation from Oceananigans#6917 on
function latitude_longitude_rotation(north_pole)
    isdefined(Oceananigans.Grids, :LatitudeLongitudeRotation) ||
        error("This version of Oceananigans has no rotated LatitudeLongitudeGrid.")
    return Oceananigans.Grids.LatitudeLongitudeRotation(north_pole)
end

# The rotated grids receive geographic coordinates; their bathymetry is evaluated in the grids' own coordinates,
# so that every latitude-longitude grid, rotated or not, has the same wet cells
idealized_bottom_height(grid_type) =
    contains(grid_type, "rotated") ? (λ, φ) -> idealized_bottom_height(unrotate(λ, φ, rotated_north_pole)...) : idealized_bottom_height

# The longitude and latitude, in the frame whose north pole is at the geographic (λ₀, φ₀), of the geographic point (λ, φ)
function unrotate(λ, φ, (λ₀, φ₀))
    x, y, z = cosd(φ) * cosd(λ - λ₀), cosd(φ) * sind(λ - λ₀), sind(φ)
    x′ = sind(φ₀) * x - cosd(φ₀) * z
    z′ = cosd(φ₀) * x + sind(φ₀) * z
    return atand(y, x′), asind(clamp(z′, -1, 1))
end
