include(joinpath(@__DIR__, "..", "setup", "reactant_test_utils.jl"))

using Oceananigans.Utils: getregion

# The halo fills of `ReactantState` take their own path: check its values and that it emits no scatters
@testset "Yin-Yang halo fills on ReactantState [immersed = $immersed]" for immersed in (false, true)
    grids = map((CPU(), ReactantState())) do arch
        grid = YinYangGrid(arch; size=(48, 16, 4), z=(-1, 0))
        bottom(λ, φ) = -0.5 + 0.55 * sind(3λ) * cosd(4φ)
        return immersed ? ImmersedBoundaryGrid(grid, GridFittedBottom(bottom)) : grid
    end

    fields = map(grid -> (CenterField(grid), XFaceField(grid), YFaceField(grid)), grids)

    for (cpu_field, reactant_field) in zip(fields...), r in 1:2
        data = rand(size(parent(getregion(cpu_field, r)))...)
        copyto!(parent(getregion(cpu_field, r)), data)
        copyto!(parent(getregion(reactant_field, r)), Reactant.to_rarray(data))
    end

    (c, u, v), (rc, ru, rv) = fields

    for (cpu_argument, reactant_argument) in ((c, rc), ((u, v), (ru, rv)))
        hlo = string(@code_hlo raise=true raise_first=true fill_halo_regions!(reactant_argument))
        @test !occursin("stablehlo.scatter", hlo)

        fill_halo_regions!(cpu_argument)
        @jit raise=true raise_first=true fill_halo_regions!(reactant_argument)
    end

    for (cpu_field, reactant_field) in zip(fields...), r in 1:2
        @test Array(parent(getregion(reactant_field, r))) ≈ parent(getregion(cpu_field, r))
    end
end
