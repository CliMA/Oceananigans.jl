"""
$(TYPEDSIGNATURES)

Return the value of `a` at index `(i, j, k)`: `a` itself if it is a `Number` or `nothing`,
`a[i, j, k]` otherwise (an array or `Field`), and `a(i, j, k, grid, args...)` if it is a `Function`.
A `Tuple` or `NamedTuple` returns the value of each of its elements.

```jldoctest
using Oceananigans
using Oceananigans.Utils: getvalue

grid = RectilinearGrid(size=(2, 2, 2), extent=(1, 1, 1))
c = CenterField(grid)
set!(c, 3)
f(i, j, k, grid, a) = a * k

(getvalue(7, 1, 1, 2, grid), getvalue(c, 1, 1, 2, grid), getvalue(f, 1, 1, 2, grid, 10), getvalue((; c, a=7), 1, 1, 2, grid))

# output

(7, 3.0, 20, (c = 3.0, a = 7))
```
"""
@inline getvalue(::Nothing,        i, j, k, grid, args...) = nothing
@inline getvalue(a::Number,        i, j, k, grid, args...) = a
@inline getvalue(a,                i, j, k, grid, args...) = @inbounds a[i, j, k]
@inline getvalue(a::F,             i, j, k, grid, args...) where F<:Function = a(i, j, k, grid, args...)
@inline getvalue(a::Tuple, i, j, k, grid, args...) = ntuple(@inline(n -> getvalue(a[n], i, j, k, grid, args...)), Val(length(a)))
@inline getvalue(a::NamedTuple{names}, i, j, k, grid, args...) where names = NamedTuple{names}(getvalue(Tuple(a), i, j, k, grid, args...))
