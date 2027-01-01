using Oceananigans.TimeSteppers: TimeSteppers,
                                 ExplicitTimeDiscretization,
                                 AdaptiveVerticallyImplicitDiscretization

const AdaptiveImplicitVerticalAdvection = AbstractAdvectionScheme{<:Any, <:Any, <:AdaptiveVerticallyImplicitDiscretization}

const AIVA = AdaptiveImplicitVerticalAdvection
const ETD = ExplicitTimeDiscretization

@inline TimeSteppers.time_discretization(scheme::AbstractAdvectionScheme) = scheme.time_discretization
