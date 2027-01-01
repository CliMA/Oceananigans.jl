# Immersed boundaries on cubed sphere panels.
#
# A corner block of a panel's halo has no cell of its own. Along x it continues into the panel across the y-edge, and
# along y into the panel across the x-edge, as in the corner halos of velocity pairs. The two faces of the third cube
# edge that leaves each vertex separate cells of those two panels. So the columns of a face are looked up here, and
# the corner columns of the immersed boundary's arrays hold the x-direction data.

using Oceananigans.Grids: Grids
using Oceananigans.ImmersedBoundaries: ImmersedBoundaryGrid
using Oceananigans.Utils: KernelParameters, launch!
using Oceananigans.Architectures: architecture

const ImmersedCubedSpherePanel = ImmersedBoundaryGrid{<:Any, <:Any, <:Any, <:Any, <:ConformalCubedSpherePanelGrid}

# Depth of an index into the halo (0 inside), the index `n` cells inside from the side of `i`, and `n` cells outside it
@inline halo_depth(i, N) = ifelse(i < 1, 1 - i, ifelse(i > N, i - N, 0))
@inline inside(i, n, N)  = ifelse(2i ≤ N + 1, n, N + 1 - n)
@inline outside(i, n, N) = ifelse(2i ≤ N + 1, 1 - n, N + n)

@inline function Grids.x_face_columns(i, j, grid::ImmersedCubedSpherePanel)
    Nx, Ny = grid.Nx, grid.Ny
    q = halo_depth(j, Ny)
    third_edge = (q > 0) & ((i == 1) | (i == Nx+1))
    beyond, within, row = outside(i, q, Nx), inside(i, 1, Nx), inside(j, 1, Ny)
    west = i == 1
    i⁻ = ifelse(third_edge, ifelse(west, beyond, within), i-1)
    j⁻ = ifelse(third_edge, ifelse(west, row, j), j)
    i⁺ = ifelse(third_edge, ifelse(west, within, beyond), i)
    j⁺ = ifelse(third_edge, ifelse(west, j, row), j)
    return i⁻, j⁻, i⁺, j⁺
end

# The column that `(i, j)` stands for along y
@inline function y_direction_column(i, j, Nx, Ny)
    p, q = halo_depth(i, Nx), halo_depth(j, Ny)
    corner = (p > 0) & (q > 0)
    return ifelse(corner, outside(i, q, Nx), i), ifelse(corner, inside(j, p, Ny), j)
end

@inline function Grids.y_face_columns(i, j, grid::ImmersedCubedSpherePanel)
    Nx, Ny = grid.Nx, grid.Ny
    p = halo_depth(i, Nx)
    third_edge = (p > 0) & ((j == 1) | (j == Ny+1))
    a, b = y_direction_column(i, j-1, Nx, Ny)
    c, d = y_direction_column(i, j, Nx, Ny)
    beyond, within, column = outside(j, p, Ny), inside(j, 1, Ny), inside(i, 1, Nx)
    south = j == 1
    i⁻ = ifelse(third_edge, ifelse(south, column, i), a)
    j⁻ = ifelse(third_edge, ifelse(south, beyond, within), b)
    i⁺ = ifelse(third_edge, ifelse(south, i, column), c)
    j⁺ = ifelse(third_edge, ifelse(south, within, beyond), d)
    return i⁻, j⁻, i⁺, j⁺
end

# The corner block at depths `(p, q)` takes the column that it stands for along x
@kernel function _fill_corner_columns!(data, Nx, Ny)
    p, q, k = @index(Global, NTuple)
    @inbounds begin
        data[1-p,  1-q,  k] = data[q,      1-p,  k]
        data[Nx+p, 1-q,  k] = data[Nx+1-q, 1-p,  k]
        data[1-p,  Ny+q, k] = data[q,      Ny+p, k]
        data[Nx+p, Ny+q, k] = data[Nx+1-q, Ny+p, k]
    end
end

function ImmersedBoundaries.fill_ownerless_corner_columns!(field, grid::ConformalCubedSpherePanelGrid)
    Hx, Hy, _ = halo_size(grid)
    Hx == Hy || throw(ArgumentError("immersed boundaries on cubed sphere panels need equal x and y halos"))
    parameters = KernelParameters(1:Hx, 1:Hy, axes(field.data, 3))
    launch!(architecture(grid), grid, parameters, _fill_corner_columns!, field.data, grid.Nx, grid.Ny)
    return nothing
end
