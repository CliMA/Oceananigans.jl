include(joinpath(@__DIR__, "..", "setup", "dependencies_for_runtests.jl"))

using Oceananigans.Advection: bernoulli_head_U, bernoulli_head_V, self_bernoulli_head_U, self_bernoulli_head_V,
                              upwinded_divergence_flux_Uᶠᶜᶜ, upwinded_divergence_flux_Vᶜᶠᶜ,
                              self_upwinded_divergence_flux_Uᶠᶜᶜ, self_upwinded_divergence_flux_Vᶜᶠᶜ,
                              horizontal_advection_U, horizontal_advection_V, materialize_advection, U_dot_∇u, U_dot_∇v
using Oceananigans.Utils: getregion

@testset "Cube corner upwinding limited to cells near the vertices" begin
    @info "Testing the cube_corner_cells option..."

    @test isnothing(WENOVectorInvariant().upwinding.cube_corner_cells)
    @test_throws ArgumentError WENOVectorInvariant(upwinding = Oceananigans.Advection.OnlySelfUpwinding(), cube_corner_cells = 4)

    N, cells = 16, 2
    grid = ConformalCubedSphereGrid(CPU(); panel_size = (N, N, 1), z = (-1000, 0), horizontal_direction_halo = 6)
    u, v, w = XFaceField(grid), YFaceField(grid), ZFaceField(grid)
    Random.seed!(1234)

    for region in 1:6
        interior(getregion(u, region)) .= rand.()
        interior(getregion(v, region)) .= rand.()
    end

    fill_halo_regions!((u, v))

    everywhere_differs, stock_differs = false, false

    for region in 1:6
        panel = getregion(grid, region)
        U = (u = getregion(u, region).data, v = getregion(v, region).data, w = getregion(w, region).data)
        whole   = materialize_advection(WENOVectorInvariant(), panel)
        limited = materialize_advection(WENOVectorInvariant(cube_corner_cells = cells), panel)
        all_near = materialize_advection(WENOVectorInvariant(cube_corner_cells = N), panel)

        for (term, stock, at_u) in ((bernoulli_head_U,               self_bernoulli_head_U,               true),
                                    (bernoulli_head_V,               self_bernoulli_head_V,               false),
                                    (upwinded_divergence_flux_Uᶠᶜᶜ,  self_upwinded_divergence_flux_Uᶠᶜᶜ,  true),
                                    (upwinded_divergence_flux_Vᶜᶠᶜ,  self_upwinded_divergence_flux_Vᶜᶠᶜ,  false))
            for j in 1:N, i in 1:N
                # distance, in cells, from the nearest grid line or cell that touches a vertex
                di = at_u ? min(i - 1, N + 1 - i) : min(i - 1, N - i)
                dj = at_u ? min(j - 1, N - j)     : min(j - 1, N + 1 - j)
                near = max(di, dj) <= cells

                value(t, s) = t(i, j, 1, panel, s, U.u, U.v)
                expected = near ? value(term, whole) : value(stock, whole)

                # the same up to the roundoff of the branch in the limited kernel
                @test value(term, limited) ≈ expected rtol=1e-11
                @test value(term, all_near) == value(term, whole)

                everywhere_differs |= !near && !isapprox(value(term, whole), value(term, limited), rtol=1e-8)
                stock_differs      |=  near && !isapprox(value(stock, whole), value(term, limited), rtol=1e-8)
            end
        end

        for j in 1:N, i in 1:N
            @test horizontal_advection_U(i, j, 1, panel, limited, U.u, U.v) == horizontal_advection_U(i, j, 1, panel, whole, U.u, U.v)
            @test horizontal_advection_V(i, j, 1, panel, limited, U.u, U.v) == horizontal_advection_V(i, j, 1, panel, whole, U.u, U.v)
        end
    end

    @test everywhere_differs
    @test stock_differs

    # Away from the cubed sphere the option changes nothing
    plane = RectilinearGrid(CPU(), size = (16, 16, 1), x = (0, 1), y = (0, 1), z = (-1, 0),
                            halo = (6, 6, 3), topology = (Periodic, Periodic, Bounded))
    sphere = LatitudeLongitudeGrid(CPU(), size = (16, 16, 1), longitude = (-180, 180), latitude = (-60, 60),
                                   z = (-1000, 0), halo = (6, 6, 3))

    for flat in (plane, sphere)
        U = (u = XFaceField(flat), v = YFaceField(flat), w = ZFaceField(flat))
        set!(U.u, (x, y, z) -> rand())
        set!(U.v, (x, y, z) -> rand())
        fill_halo_regions!((U.u, U.v))
        whole   = materialize_advection(WENOVectorInvariant(), flat)
        limited = materialize_advection(WENOVectorInvariant(cube_corner_cells = cells), flat)

        for j in 1:16, i in 1:16
            @test U_dot_∇u(i, j, 1, flat, limited, U) == U_dot_∇u(i, j, 1, flat, whole, U)
            @test U_dot_∇v(i, j, 1, flat, limited, U) == U_dot_∇v(i, j, 1, flat, whole, U)
        end
    end
end
