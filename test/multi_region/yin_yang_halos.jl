include(joinpath(@__DIR__, "..", "setup", "dependencies_for_runtests.jl"))
include(joinpath(@__DIR__, "..", "setup", "yin_yang_test_utils.jl"))

using Oceananigans.MultiRegion: YinYangInterpolationTable, yin_yang_interpolation, interpolation_table,
                                stencil_start, lagrange_weight, fill_dependent_nodes!, dependent_node_interpolation,
                                owned_weights, halo_strips

# Geographic velocity of a wavenumber-4 Rossby-Haurwitz wave
rossby_haurwitz_velocity(λ, φ; R = 4) = (cosd(φ) + cosd(φ)^(R-1) * (R * sind(φ)^2 - cosd(φ)^2) * cosd(R * λ),
                                         -R * cosd(φ)^(R-1) * sind(φ) * sind(R * λ))

function scalar_halo_error(grid, ℓx, ℓy, f = spherical_harmonics)
    c = location_field(ℓx, ℓy, grid)
    set!(c, (λ, φ, z) -> f(λ, φ))
    fill_halo_regions!(c)
    return panel_error(c, (λ, φ, r) -> f(λ, φ))
end

function vector_halo_error(grid, velocity)
    u, v = XFaceField(grid), YFaceField(grid)
    set_panel_components!(u, v, velocity)
    fill_halo_regions!((u, v))
    return max(panel_error(u, panel_u(velocity, grid)), panel_error(v, panel_v(velocity, grid)))
end

# The receivers of the dependent-node table of `field`'s location, as a function of the grid for `panel_error`
function dependent_receivers(field)
    ℓx, ℓy, _ = instantiated_location(field)
    table = on_architecture(CPU(), interpolation_table(dependent_node_interpolation(field.grid), ℓx, ℓy))
    receivers = collect(zip(table.receivers.i, table.receivers.j))
    return grid -> receivers
end

function corrupt_dependent_nodes!(field)
    for r in 1:2
        data = Array(interior(getregion(field, r)))
        for (i, j) in dependent_receivers(field)(field.grid)
            data[i, j, :] .= 1e3
        end
        set!(getregion(field, r), data)
    end
    return field
end

function scalar_dependent_error(grid, ℓx, ℓy, f = spherical_harmonics)
    c = location_field(ℓx, ℓy, grid)
    set!(c, (λ, φ, z) -> f(λ, φ))
    fill_dependent_nodes!(corrupt_dependent_nodes!(c))
    return panel_error(c, (λ, φ, r) -> f(λ, φ); nodes = dependent_receivers(c))
end

@testset "Yin-Yang halo filling [$(typeof(arch))]" for arch in archs
    grid = YinYangGrid(arch; size=(48, 16, 2), z=(-1, 0))
    typed_grid = YinYangGrid(arch, Float32; size=(48, 16, 1), z=(-1, 0))
    Nx, Ny, _ = size(grid)

    @testset "Interpolation tables" begin
        interpolation = yin_yang_interpolation(grid)
        receivers = halo_nodes(grid)
        N = length(receivers)
        panels = (on_architecture(CPU(), grid[1]), on_architecture(CPU(), grid[2]))

        # Every table lists the halo nodes of either panel, with a stencil of interior donors of the other panel
        # that brackets the node, and the weights and rotation angle of the node's position in the donor panel
        for (ℓʳ, ℓᵈ, name) in (((Center(), Center()), (Center(), Center()), :center_center),
                               ((Face(), Face()), (Face(), Face()), :face_face),
                               ((Face(), Center()), (Center(), Face()), :face_center_from_center_face)),
            (receiver, donor) in ((1, 2), (2, 1))

            table = on_architecture(CPU(), getproperty(interpolation, name))
            @test table isa YinYangInterpolationTable{4}
            @test collect(zip(table.receivers.i, table.receivers.j)) == receivers
            @test all(1 .≤ table.donors.i .≤ Nx - 3) && all(1 .≤ table.donors.j .≤ Ny - 3)

            λφ = [node_coordinates(i, j, panels[receiver], ℓʳ...) for (i, j) in receivers]
            indices = [geographic_fractional_indices(λ, φ, grid, donor, ℓᵈ...) for (λ, φ) in λφ]
            i★, j★ = first.(indices), last.(indices)
            poles = north_pole(panels[receiver]), north_pole(panels[donor])
            ψ = [rotated_basis_angle(λ, φ, poles[1]...) - rotated_basis_angle(λ, φ, poles[2]...) for (λ, φ) in λφ]
            @test maximum(abs.(stencil_start.(i★, 4) .- table.donors.i)) ≤ 1
            @test maximum(abs.(stencil_start.(j★, 4) .- table.donors.j)) ≤ 1
            @test table.weights.x ≈ [lagrange_weight(i★[n], table.donors.i[n], 4, a) for n in 1:N, a in 1:4] rtol=1e-6
            @test table.weights.y ≈ [lagrange_weight(j★[n], table.donors.j[n], 4, a) for n in 1:N, a in 1:4] rtol=1e-6
            @test table.rotation.cosψ ≈ cos.(ψ) rtol=1e-10
            @test table.rotation.sinψ ≈ sin.(ψ) rtol=1e-10
        end

        @test interpolation_table(interpolation, Center(), Center()) === interpolation.center_center
        @test interpolation_table(interpolation, Face(), Center(), Center(), Face()) === interpolation.face_center_from_center_face
        @test eltype(yin_yang_interpolation(typed_grid).face_center.weights.x) == Float32

        # Halo nodes are ordered strip by strip (south, north, west, east), disjoint and covering all horizontal halos
        Hx, Hy, _ = Oceananigans.Grids.halo_size(grid)
        strips = halo_strips((Nx, Ny), (Hx, Hy))
        @test length(strips) == 4
        strip_nodes = [(i, j) for (is, js) in strips for j in js for i in is]
        @test receivers == strip_nodes
        @test length(unique(receivers)) == length(receivers) == (Nx + 2Hx) * (Ny + 2Hy) - Nx * Ny
        @test all(((i, j),) -> !(1 ≤ i ≤ Nx && 1 ≤ j ≤ Ny), receivers)
    end

    @testset "Panel-order independence" begin
        # Swapping the two panels' initial states swaps the filled halos and dependent nodes identically,
        # verifying that neither panel's donor reads depend on the other panel's writes
        Nz = size(grid, 3)
        A₁ = [1 + 0.3 * sin(0.2 * i) * cos(0.3 * j) + 0.1 * k for i in 1:Nx, j in 1:Ny, k in 1:Nz]
        A₂ = [-2 + 0.5 * cos(0.15 * i) - 0.4 * sin(0.25 * j) - 0.2 * k for i in 1:Nx, j in 1:Ny, k in 1:Nz]

        c = CenterField(grid)
        c_swapped = CenterField(grid)
        fill!(parent(getregion(c, 1)), 999)
        fill!(parent(getregion(c, 2)), -999)
        set!(getregion(c, 1), A₁)
        set!(getregion(c, 2), A₂)
        set!(getregion(c_swapped, 1), A₂)
        set!(getregion(c_swapped, 2), A₁)
        fill_halo_regions!(c)
        fill_halo_regions!(c_swapped)
        # Vertical BCs fill 1:Nz plus the adjacent bottom/top halo levels; compare all populated levels including horizontal halos
        Hz = Oceananigans.Grids.halo_size(grid)[3]
        populated_z = Hz:(Hz + Nz + 1)
        @test Array(parent(getregion(c, 1)))[:, :, populated_z] == Array(parent(getregion(c_swapped, 2)))[:, :, populated_z]
        @test Array(parent(getregion(c, 2)))[:, :, populated_z] == Array(parent(getregion(c_swapped, 1)))[:, :, populated_z]

        fill_dependent_nodes!(c)
        fill_dependent_nodes!(c_swapped)
        @test Array(interior(getregion(c, 1))) == Array(interior(getregion(c_swapped, 2)))
        @test Array(interior(getregion(c, 2))) == Array(interior(getregion(c_swapped, 1)))

        u, v = XFaceField(grid), YFaceField(grid)
        u_swapped, v_swapped = XFaceField(grid), YFaceField(grid)
        set!(getregion(u, 1), A₁)
        set!(getregion(v, 1), A₂)
        set!(getregion(u, 2), A₂)
        set!(getregion(v, 2), A₁)
        set!(getregion(u_swapped, 1), A₂)
        set!(getregion(v_swapped, 1), A₁)
        set!(getregion(u_swapped, 2), A₁)
        set!(getregion(v_swapped, 2), A₂)
        fill_halo_regions!((u, v))
        fill_halo_regions!((u_swapped, v_swapped))
        @test Array(parent(getregion(u, 1))) == Array(parent(getregion(u_swapped, 2)))
        @test Array(parent(getregion(u, 2))) == Array(parent(getregion(u_swapped, 1)))
        @test Array(parent(getregion(v, 1))) == Array(parent(getregion(v_swapped, 2)))
        @test Array(parent(getregion(v, 2))) == Array(parent(getregion(v_swapped, 1)))

        fill_dependent_nodes!((u, v))
        fill_dependent_nodes!((u_swapped, v_swapped))
        @test Array(interior(getregion(u, 1))) == Array(interior(getregion(u_swapped, 2)))
        @test Array(interior(getregion(u, 2))) == Array(interior(getregion(u_swapped, 1)))
        @test Array(interior(getregion(v, 1))) == Array(interior(getregion(v_swapped, 2)))
        @test Array(interior(getregion(v, 2))) == Array(interior(getregion(v_swapped, 1)))
    end

    @testset "Scalar halo fills" begin
        errors = [scalar_halo_error(YinYangGrid(arch; size=(3Nφ, Nφ, 1), z=(-1, 0)), Center(), Center())
                  for Nφ in (16, 32)]
        @test errors[1] < 1e-3
        @test only(convergence_rates(errors)) > 3.5
        @test all(scalar_halo_error(grid, ℓx, ℓy) < 1e-3 for (ℓx, ℓy) in yin_yang_locations)
        @test scalar_halo_error(typed_grid, Face(), Center()) < 1e-3

        bilinear = YinYangGrid(arch; size=(48, 16, 1), z=(-1, 0), stencil_width=2)
        @test yin_yang_interpolation(bilinear).center_center isa YinYangInterpolationTable{2}
        @test errors[1] < scalar_halo_error(bilinear, Center(), Center()) < 1e-1

        # The fill reaches the vertical halos, and ignores the extra arguments and keywords
        c = CenterField(grid)
        set!(c, (λ, φ, z) -> spherical_harmonics(λ, φ))
        fill_halo_regions!(c, nothing, nothing; async=true, only_local_halos=true)
        for r in 1:2
            data = on_architecture(CPU(), getregion(c, r))
            @test data[1, 1, 0] == data[1, 1, 1]
            @test data[-2, 25, 3] == data[-2, 25, 2]
        end
        @test c.communication_buffers === nothing

        # Fields windowed in x or y get only their vertical halos
        for indices in ((1:10, :, :), (:, 1:5, :), (:, :, 2:2))
            d = CenterField(grid; indices)
            set!(d, 1)
            fill_halo_regions!(d)
            @test all(==(1), interior(getregion(d, 2)))
        end
    end

    @testset "Vector halo fills" begin
        @test vector_halo_error(grid, solid_body_velocity) < 1e-5
        @test vector_halo_error(grid, rossby_haurwitz_velocity) < 2e-3

        # Fields without boundary conditions have no halos to fill
        u, v = XFaceField(grid; boundary_conditions=nothing), YFaceField(grid; boundary_conditions=nothing)
        @test fill_halo_regions!((u, v)) === nothing
    end

    @testset "Dependent node fills" begin
        # The receivers are interior nodes whose cells the panel owns no part of, and the donors exclude
        # the nodes that the other panel receives
        interpolation = dependent_node_interpolation(grid)
        weights = Array(interior(getregion(owned_weights(grid), 1)))[:, :, 1]
        table = on_architecture(CPU(), interpolation.center_center)
        receivers = collect(zip(table.receivers.i, table.receivers.j))
        @test !isempty(receivers)
        @test all(weights[i, j] == 0 for (i, j) in receivers)
        @test all(weights[i, j] > 0 for j in 1:Ny, i in 1:Nx if !((i, j) in receivers))
        received = Set(receivers)
        @test !any((i₀ + a, j₀ + b) in received for (i₀, j₀) in zip(table.donors.i, table.donors.j), a in 0:3, b in 0:3)
        @test all(1 .≤ table.donors.i .≤ Nx - 3) && all(1 .≤ table.donors.j .≤ Ny - 3)

        # Corrupted dependent nodes are restored to the interpolation error, which converges at fourth order
        errors = [scalar_dependent_error(YinYangGrid(arch; size=(3Nφ, Nφ, 1), z=(-1, 0)), Center(), Center())
                  for Nφ in (16, 32)]
        @test errors[1] < 1e-3
        @test only(convergence_rates(errors)) > 3.5
        @test all(scalar_dependent_error(grid, ℓx, ℓy) < 1e-3 for (ℓx, ℓy) in yin_yang_locations)

        # Owned values, and the sums weighted by the owned area fractions, do not change
        c = CenterField(grid)
        set!(c, (λ, φ, z) -> spherical_harmonics(λ, φ))
        before = map(r -> Array(interior(getregion(c, r))), (1, 2))
        total = sum(c)
        fill_dependent_nodes!(corrupt_dependent_nodes!(c))
        dependent = Set(dependent_receivers(c)(grid))
        @test all(Array(interior(getregion(c, r)))[i, j, k] == before[r][i, j, k]
                  for r in 1:2, k in 1:size(grid, 3), j in 1:Ny, i in 1:Nx if !((i, j) in dependent))
        @test sum(c) == total

        # Both components of a vector are interpolated from both donor components and rotated
        u, v = XFaceField(grid), YFaceField(grid)
        set_panel_components!(u, v, solid_body_velocity)
        fill_dependent_nodes!((corrupt_dependent_nodes!(u), corrupt_dependent_nodes!(v)))
        @test panel_error(u, panel_u(solid_body_velocity, grid); nodes = dependent_receivers(u)) < 1e-5
        @test panel_error(v, panel_v(solid_body_velocity, grid); nodes = dependent_receivers(v)) < 1e-5

        # Fields on other grids, and fields windowed in x or y, are left alone
        @test fill_dependent_nodes!(CenterField(RectilinearGrid(arch; size=(2, 2, 2), extent=(1, 1, 1)))) === nothing
        d = CenterField(grid; indices=(1:10, :, :))
        set!(d, 1)
        fill_dependent_nodes!(d)
        @test all(==(1), interior(getregion(d, 2)))
    end
end
