using Test
using Random
using LinearAlgebra: dot, cross, norm, normalize
using Oceananigans
using Oceananigans.BoundaryConditions: fill_halo_regions!
using Oceananigans.Grids: halo_size, with_halo
using Oceananigans.MultiRegion: ConformalCubedSphereGrid, Circumcentric, save_cubed_sphere_grid
using Oceananigans.Operators: ζ₃ᶠᶠᶜ, Γᶠᶠᶜ
using Oceananigans.OrthogonalSphericalShellGrids: orthogonalization
using Oceananigans.Utils: getregion

const metric_names = (:Δxᶜᶜᵃ, :Δxᶠᶜᵃ, :Δxᶜᶠᵃ, :Δxᶠᶠᵃ, :Δyᶜᶜᵃ, :Δyᶠᶜᵃ, :Δyᶜᶠᵃ, :Δyᶠᶠᵃ, :Azᶜᶜᵃ, :Azᶠᶜᵃ, :Azᶜᶠᵃ, :Azᶠᶠᵃ)
const coordinate_names = (:λᶜᶜᵃ, :λᶠᶜᵃ, :λᶜᶠᵃ, :λᶠᶠᵃ, :φᶜᶜᵃ, :φᶠᶜᵃ, :φᶜᶠᵃ, :φᶠᶠᵃ)

cube_grid(N; FT=Float64, H=4, radius=1, orthogonalization=Circumcentric(), kw...) =
    ConformalCubedSphereGrid(CPU(), FT; panel_size=(N, N, 1), z=(-1, 0), horizontal_direction_halo=H,
                             radius, orthogonalization, kw...)

point(λ, φ) = [cosd(φ) * cosd(λ), cosd(φ) * sind(λ), sind(φ)]
arc(a, b) = atan(norm(cross(a, b)), dot(a, b))
triangle(a, b, c) = 2atan(dot(a, cross(b, c)), 1 + dot(a, b) + dot(b, c) + dot(c, a))

centre(g, i, j) = point(g.λᶜᶜᵃ[i, j], g.φᶜᶜᵃ[i, j])
vertex(g, i, j) = point(g.λᶠᶠᵃ[i, j], g.φᶠᶠᵃ[i, j])

# Every face of every panel, shared ones included: cells a → b, vertices p → q, face point and metrics
function faces(grid)
    list = []
    for panel in 1:6
        g = getregion(grid, panel)
        N = g.Nx
        for j in 1:N, i in 1:N+1
            push!(list, (; a = centre(g, i-1, j), b = centre(g, i, j), p = vertex(g, i, j), q = vertex(g, i, j+1),
                           m = point(g.λᶠᶜᵃ[i, j], g.φᶠᶜᵃ[i, j]), dual = g.Δxᶠᶜᵃ[i, j], side = g.Δyᶠᶜᵃ[i, j],
                           area = g.Azᶠᶜᵃ[i, j]))
        end
        for j in 1:N+1, i in 1:N
            push!(list, (; a = centre(g, i, j-1), b = centre(g, i, j), p = vertex(g, i, j), q = vertex(g, i+1, j),
                           m = point(g.λᶜᶠᵃ[i, j], g.φᶜᶠᵃ[i, j]), dual = g.Δyᶜᶠᵃ[i, j], side = g.Δxᶜᶠᵃ[i, j],
                           area = g.Azᶜᶠᵃ[i, j]))
        end
    end
    return list
end

# Cosine of the angle between the dual arc and the cell side of each face
skew(f) = abs(dot(normalize(cross(f.a, f.b)), normalize(cross(f.p, f.q))))

# The two cube vertices that no panel owns: north-west of panel 1 and south-east of panel 2
unowned_vertex_areas(grid) = (N = getregion(grid, 1).Nx;
                              getregion(grid, 1).Azᶠᶠᵃ[1, N+1] + getregion(grid, 2).Azᶠᶠᵃ[N+1, 1])

owned_sum(grid, name) = sum(sum(getproperty(getregion(grid, p), name)[i, j] for i in 1:getregion(grid, p).Nx,
                                                                             j in 1:getregion(grid, p).Ny) for p in 1:6)

# Dual-arc mean of solid body rotation with angular velocity Ω on a sphere of radius R: R Ω ⋅ k, exactly,
# with k the pole of the arc a → b
rotation_speed(Ω, R, a, b) = R * dot(Ω, normalize(cross(a, b)))

function set_rotation!(u, v, grid, Ω)
    for p in 1:6
        g = getregion(grid, p)
        N = g.Nx
        for j in 1:N, i in 1:N
            getregion(u, p)[i, j, 1] = rotation_speed(Ω, g.radius, centre(g, i-1, j), centre(g, i, j))
            getregion(v, p)[i, j, 1] = rotation_speed(Ω, g.radius, centre(g, i, j-1), centre(g, i, j))
        end
    end
    fill_halo_regions!((u, v))
    return nothing
end

@testset "Circumcentric cubed sphere" begin
    @testset "Orthogonality, lengths and concyclicity [N = $N, non-uniform = $nonuniform]" for N in (8, 24), nonuniform in (false, true)
        grid = cube_grid(N; non_uniform_conformal_mapping=nonuniform)
        @test orthogonalization(grid) isa Circumcentric
        list = faces(grid)
        @test maximum(skew, list) < 1e-9
        @test maximum(abs(f.dual / arc(f.a, f.b) - 1) for f in list) < 1e-9
        @test maximum(abs(f.side / arc(f.p, f.q) - 1) for f in list) < 1e-9
        @test maximum(norm(f.m - normalize(f.a + f.b)) for f in list) < 1e-9
        # both ends of a side are equidistant from the two centres
        @test maximum(max(abs(arc(f.p, f.a) - arc(f.p, f.b)), abs(arc(f.q, f.a) - arc(f.q, f.b))) / f.dual for f in list) < 1e-9
        @test all(f.area ≈ f.dual * f.side for f in list)
        @test all(all(>(0), getproperty(getregion(grid, p), name)[i, j] for i in 1:N, j in 1:N)
                  for p in 1:6, name in metric_names)
    end

    @testset "The conformal grid is skewed where the circumcentric one is not" begin
        grid = cube_grid(24; orthogonalization=nothing)
        @test isnothing(orthogonalization(grid))
        @test maximum(skew, faces(grid)) > 5e-3
    end

    @testset "Area sums [N = $N]" for N in (8, 24)
        R = 6.371e6
        grid = cube_grid(N; radius=R)
        @test owned_sum(grid, :Azᶜᶜᵃ) ≈ 4π * R^2 rtol=1e-12
        @test owned_sum(grid, :Azᶠᶠᵃ) + unowned_vertex_areas(grid) ≈ 4π * R^2 rtol=1e-12
        # Δx Δy is twice the kite of a face to second order; the kites of all faces tile the sphere
        @test owned_sum(grid, :Azᶠᶜᵃ) + owned_sum(grid, :Azᶜᶠᵃ) ≈ 8π * R^2 rtol=2/N^2
    end

    @testset "Cube vertex areas are the triangles of the three centres" begin
        N = 12
        grid = cube_grid(N)
        for p in 1:6
            g = getregion(grid, p)
            for (i, j, di, dj) in ((1, 1, 1, 1), (N+1, 1, -1, 1), (N+1, N+1, -1, -1), (1, N+1, 1, -1))
                # the cell of this panel at the corner and its two neighbours across the panel sides
                ci, cj = di > 0 ? i : i-1, dj > 0 ? j : j-1
                a, b, c = centre(g, ci, cj), centre(g, ci - di, cj), centre(g, ci, cj - dj)
                @test g.Azᶠᶠᵃ[i, j] ≈ abs(triangle(a, b, c)) rtol=1e-10
            end
        end
    end

    @testset "Seam equality" begin
        N = 16
        grid = cube_grid(N)
        seen = Dict{NTuple{3, Int}, Any}()
        shared = 0
        for f in faces(grid)
            key = Tuple(round.(Int, f.m .* 1e7))
            if haskey(seen, key)
                g = seen[key]
                shared += 1
                @test isapprox(f.dual, g.dual; rtol=1e-12) && isapprox(f.side, g.side; rtol=1e-12)
            else
                seen[key] = f
            end
        end
        @test length(seen) == 12N^2
        @test shared == 12N

        # vertex and cell-centred metrics agree between the panels that see the same point
        for (names, λ, φ, range) in (((:Azᶠᶠᵃ,), :λᶠᶠᵃ, :φᶠᶠᵃ, 1:N+1), ((:Azᶜᶜᵃ,), :λᶜᶜᵃ, :φᶜᶜᵃ, 0:N+1))
            values = Dict{NTuple{3, Int}, Float64}()
            for p in 1:6, i in range, j in range
                (i in (0, N+1) && j in (0, N+1) && λ == :λᶜᶜᵃ) && continue # no cell there
                g = getregion(grid, p)
                key = Tuple(round.(Int, point(getproperty(g, λ)[i, j], getproperty(g, φ)[i, j]) .* 1e7))
                area = getproperty(g, names[1])[i, j]
                @test area ≈ get!(values, key, area) rtol=1e-12
            end
        end
    end

    @testset "Signed velocity halos and the stock operators" begin
        N = 24
        grid = cube_grid(N)
        Ω = normalize([0.3, -0.5, 0.8])
        u, v = XFaceField(grid), YFaceField(grid)
        set_rotation!(u, v, grid, Ω)
        H = halo_size(grid)[1]
        halo_error = 0.0
        vorticity_error = 0.0
        vertex_error = 0.0
        for p in 1:6
            g = getregion(grid, p)
            uₚ, vₚ = getregion(u, p), getregion(v, p)
            # halo faces, away from the cube corners, hold the velocity in the receiving panel's own directions
            for j in 1:N, i in (-H+2:0..., N+1:N+H...)
                exact = rotation_speed(Ω, 1, centre(g, i-1, j), centre(g, i, j))
                halo_error = max(halo_error, abs(uₚ[i, j, 1] - exact))
                exact = rotation_speed(Ω, 1, centre(g, j, i-1), centre(g, j, i))
                halo_error = max(halo_error, abs(vₚ[j, i, 1] - exact))
            end
            for j in 1:N+1, i in 1:N+1
                error = abs(ζ₃ᶠᶠᶜ(i, j, 1, g, uₚ, vₚ) - 2dot(Ω, vertex(g, i, j)))
                vorticity_error = max(vorticity_error, error)
                i in (1, N+1) && j in (1, N+1) && (vertex_error = max(vertex_error, error))
            end
        end
        @test halo_error < 1e-10
        # a polygon mean against a point value; the 4/3 of the conformal grid would be an error of order 0.5 here
        @test vorticity_error < 2e-2
        @test vertex_error < 2e-2

        # curl(grad) = 0, cube vertices included
        c = CenterField(grid)
        Random.seed!(1234)
        for p in 1:6
            data = getregion(c, p)
            data[1:N, 1:N, 1] .= rand(N, N)
        end
        fill_halo_regions!(c)
        for p in 1:6
            g = getregion(grid, p)
            cₚ = getregion(c, p)
            for j in 1:N, i in 1:N
                getregion(u, p)[i, j, 1] = (cₚ[i, j, 1] - cₚ[i-1, j, 1]) / g.Δxᶠᶜᵃ[i, j]
                getregion(v, p)[i, j, 1] = (cₚ[i, j, 1] - cₚ[i, j-1, 1]) / g.Δyᶜᶠᵃ[i, j]
            end
        end
        fill_halo_regions!((u, v))
        curl = maximum(abs(Γᶠᶠᶜ(i, j, 1, getregion(grid, p), getregion(u, p), getregion(v, p)))
                       for p in 1:6, i in 1:N+1, j in 1:N+1)
        @test curl < 1e-12
    end

    @testset "with_halo" begin
        old = cube_grid(12; H=3)
        new = with_halo((7, 7, 3), old)
        reference = cube_grid(12; H=7)
        @test orthogonalization(new) isa Circumcentric
        for p in 1:6, name in (metric_names..., coordinate_names...)
            a = getproperty(getregion(new, p), name)
            b = getproperty(getregion(reference, p), name)
            @test axes(a) == axes(b)
            # the halo blocks beyond both sides of a panel corner belong to no panel
            @test all(a[i, j] ≈ b[i, j] for i in axes(a, 1), j in axes(a, 2) if 1 ≤ i ≤ 12 || 1 ≤ j ≤ 12)
        end
    end

    @testset "Save and load [$FT]" for FT in (Float64, Float32)
        grid = cube_grid(12; FT, radius=6.371e6)
        mktempdir() do dir
            path = joinpath(dir, "cube.jld2")
            save_cubed_sphere_grid(path, grid)
            loaded = ConformalCubedSphereGrid(path, CPU(), FT; Nz=1, z=(-1, 0), panel_halo=halo_size(getregion(grid, 1)),
                                              radius=6.371e6)
            @test orthogonalization(loaded) isa Circumcentric
            for p in 1:6, name in (metric_names..., coordinate_names...)
                @test parent(getproperty(getregion(loaded, p), name)) == parent(getproperty(getregion(grid, p), name))
            end
            @test parent(getregion(loaded, 1).Az⁻¹ᶠᶠᵃ) == parent(getregion(grid, 1).Az⁻¹ᶠᶠᵃ)
            @test_throws ArgumentError ConformalCubedSphereGrid(path, CPU(), FT; Nz=1, z=(-1, 0), panel_halo=(2, 2, 2))
        end
    end

    @testset "Float32 and immersed grids" begin
        grid = cube_grid(12; FT=Float32)
        reference = cube_grid(12)
        for p in 1:6, name in metric_names
            @test parent(getproperty(getregion(grid, p), name)) ≈ Float32.(parent(getproperty(getregion(reference, p), name)))
        end
        immersed = ImmersedBoundaryGrid(reference, GridFittedBottom((x, y) -> -1))
        @test orthogonalization(immersed) isa Circumcentric
    end

    @testset "Hydrostatic model with split-explicit free surface" begin
        grid = cube_grid(16; radius=6.371e6)
        model = HydrostaticFreeSurfaceModel(grid; momentum_advection=WENOVectorInvariant(order=5),
                                            free_surface=SplitExplicitFreeSurface(grid; substeps=20),
                                            coriolis=HydrostaticSphericalCoriolis(), tracers=(), buoyancy=nothing)
        set!(model, u=(λ, φ, z) -> 10cosd(φ))
        for _ in 1:10
            time_step!(model, 600)
        end
        @test all(isfinite, (maximum(abs, parent(getregion(model.velocities.u, p))) for p in 1:6))
        @test maximum(maximum(abs, interior(getregion(model.velocities.u, p))) for p in 1:6) < 20
    end
end
