using Oceananigans.Fields: AbstractField

# Flavors of CubedSphereField
const CubedSphereField{LX, LY, LZ} =
    Union{Field{LX, LY, LZ, <:Any, <:ConformalCubedSphereGrid},
          Field{LX, LY, LZ, <:Any, <:ImmersedBoundaryGrid{<:Any, <:Any, <:Any, <:Any, <:ConformalCubedSphereGrid}}}

const CubedSphereAbstractField{LX, LY, LZ} =
    Union{AbstractField{LX, LY, LZ, <:ConformalCubedSphereGrid},
          AbstractField{LX, LY, LZ, <:ImmersedBoundaryGrid{<:Any, <:Any, <:Any, <:Any, <:ConformalCubedSphereGrid}}}

Base.summary(::CubedSphereAbstractField{LX, LY, LZ}) where {LX, LY, LZ} =
    "CubedSphereField{$(nameof(LX)), $(nameof(LY)), $(nameof(LZ))}"
