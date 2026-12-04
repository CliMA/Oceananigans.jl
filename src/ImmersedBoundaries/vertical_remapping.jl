using Oceananigans.Architectures: synchronize
using Oceananigans.Fields: Field, fill_halo_regions!, instantiated_location
using Oceananigans.Operators: Δz

#####
##### Conservative vertical remapping of a field between two vertical discretizations
#####

@inline wet_vertical_spacing(i, j, k, grid, ℓx, ℓy, ℓz) =
    ifelse(peripheral_node(i, j, k, grid, ℓx, ℓy, ℓz), zero(grid), Δz(i, j, k, grid, ℓx, ℓy, ℓz))

"""
$(TYPEDSIGNATURES)

Return a `Field` at the location of `field` that holds the vertical spacing of the wet cells of
`field.grid`, and zero at peripheral nodes. Computed before the grid changes, it holds the
`old_spacings` that `remap_vertically!` remaps from.
"""
function wet_vertical_spacings(field)
    grid = field.grid
    ℓx, ℓy, ℓz = instantiated_location(field)
    spacings = Field(instantiated_location(field), grid)
    launch!(architecture(grid), grid, :xyz, _compute_wet_vertical_spacings!, spacings, grid, ℓx, ℓy, ℓz)
    return spacings
end

@kernel function _compute_wet_vertical_spacings!(spacings, grid, ℓx, ℓy, ℓz)
    i, j, k = @index(Global, NTuple)
    @inbounds spacings[i, j, k] = wet_vertical_spacing(i, j, k, grid, ℓx, ℓy, ℓz)
end

"""
$(TYPEDSIGNATURES)

Remap `field` conservatively in the vertical from the wet cells with vertical spacings
`old_spacings`, as returned by `wet_vertical_spacings`, to the current wet cells of `field.grid`.

Each column is remapped with piecewise-constant reconstruction in the height above the bottom
divided by the column thickness. This conserves the column integral of `field` exactly, also if
the column thickness changes, and preserves uniform fields in columns whose thickness does not change.
Columns whose wet spacings are unchanged are left untouched, and peripheral nodes are set to zero.
"""
function remap_vertically!(field::Field{<:Any, <:Any, Center}, old_spacings)
    grid = field.grid
    ℓx, ℓy, ℓz = instantiated_location(field)
    arch = architecture(grid)
    old_data = copy(field.data)
    Nx, Ny, _ = size(field)

    # Without a stream-ordered memory pool the GC may free these temporaries while the kernel still reads them
    GC.@preserve old_data old_spacings begin
        launch!(arch, grid, (Nx, Ny), _remap_vertically!, field, old_data, old_spacings, grid, ℓx, ℓy, ℓz)
        synchronize(arch)
    end

    fill_halo_regions!(field)
    return field
end

@kernel function _remap_vertically!(q, q⁻, Δz⁻, grid, ℓx, ℓy, ℓz)
    i, j = @index(Global, NTuple)
    Nz = size(grid, 3)

    H⁻ = zero(grid)
    H⁺ = zero(grid)
    unchanged = true
    for k in 1:Nz
        Δz⁻ᵏ = @inbounds Δz⁻[i, j, k]
        Δz⁺ᵏ = wet_vertical_spacing(i, j, k, grid, ℓx, ℓy, ℓz)
        H⁻ += Δz⁻ᵏ
        H⁺ += Δz⁺ᵏ
        unchanged &= Δz⁻ᵏ == Δz⁺ᵏ
    end

    # Avoid NaNs in dry columns, where every spacing is zero
    H⁻⁻¹ = ifelse(H⁻ == 0, zero(grid), 1 / H⁻)
    H⁺⁻¹ = ifelse(H⁺ == 0, zero(grid), 1 / H⁺)

    s⁺ᵇ = zero(grid)
    for k in 1:Nz
        Δz⁺ᵏ = wet_vertical_spacing(i, j, k, grid, ℓx, ℓy, ℓz)
        s⁺ᵗ = s⁺ᵇ + Δz⁺ᵏ * H⁺⁻¹

        Q = zero(grid)
        s⁻ᵇ = zero(grid)
        for m in 1:Nz
            s⁻ᵗ = s⁻ᵇ + @inbounds(Δz⁻[i, j, m]) * H⁻⁻¹
            overlap = max(zero(grid), min(s⁺ᵗ, s⁻ᵗ) - max(s⁺ᵇ, s⁻ᵇ))
            Q += overlap * @inbounds(q⁻[i, j, m])
            s⁻ᵇ = s⁻ᵗ
        end

        qᵏ = ifelse(Δz⁺ᵏ == 0, zero(grid), H⁻ * Q / Δz⁺ᵏ)
        @inbounds q[i, j, k] = ifelse(unchanged, q⁻[i, j, k], qᵏ)
        s⁺ᵇ = s⁺ᵗ
    end
end
