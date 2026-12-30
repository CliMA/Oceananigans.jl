##### Kernel functions that ensure 'no-flux' from second-order diffusion operators.
##### Note that flux divergence associated with a flux boundary condition is added
##### in a separate step.

@inline _fill_west_halo!(j, k, grid, c, ::FBC, args...)   = @inbounds c[0, j, k] = c[1, j, k]
@inline _fill_east_halo!(j, k, grid, c, ::FBC, args...)   = @inbounds c[grid.Nx+1, j, k] = c[grid.Nx, j, k]
@inline _fill_south_halo!(i, k, grid, c, ::FBC, args...)  = @inbounds c[i, 0, k] = c[i, 1, k]
@inline _fill_north_halo!(i, k, grid, c, ::FBC, args...)  = @inbounds c[i, grid.Ny+1, k] = c[i, grid.Ny, k]
@inline _fill_bottom_halo!(i, j, grid, c, ::FBC, args...) = @inbounds c[i, j, 0] = c[i, j, 1]
@inline _fill_top_halo!(i, j, grid, c, ::FBC, args...)    = @inbounds c[i, j, grid.Nz+1] = c[i, j, grid.Nz]
