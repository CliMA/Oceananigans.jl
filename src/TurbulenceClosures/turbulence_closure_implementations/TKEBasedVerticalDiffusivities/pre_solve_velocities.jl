#####
##### Velocities before the vertically-implicit solve, for energy-consistent shear production
#####

const XFaceVelocity = Field{Face, Center, Center}
const YFaceVelocity = Field{Center, Face, Center}
const ImplicitTKEClosure = Union{FlavorOfCATKE{<:VITD}, FlavorOfTD{<:VITD}}

function TurbulenceClosures.store_pre_solve_field!(u::XFaceVelocity, ::ImplicitTKEClosure, closure_fields, ::Nothing)
    parent(closure_fields.previous_velocities.u) .= parent(u)
    return nothing
end

function TurbulenceClosures.store_pre_solve_field!(v::YFaceVelocity, ::ImplicitTKEClosure, closure_fields, ::Nothing)
    parent(closure_fields.previous_velocities.v) .= parent(v)
    return nothing
end

store_current_velocities!(previous_velocities, ::ImplicitTKEClosure, velocities) = nothing

function store_current_velocities!(previous_velocities, closure, velocities)
    parent(previous_velocities.u) .= parent(velocities.u)
    parent(previous_velocities.v) .= parent(velocities.v)
    return nothing
end
