#####
##### Updating particle "field properties"
#####

@kernel function update_property!(particle_property, particles, grid, field, ℓx, ℓy, ℓz)
    p = @index(Global)
    @inbounds begin
        x = particles.x[p]
        y = particles.y[p]
        z = particles.z[p]
        X = flattened_node((x, y, z), grid)
        particle_property[p] = interpolate(X, field, (ℓx, ℓy, ℓz), grid)
    end
end

TimeSteppers.update_lagrangian_particle_state!(particles, model) = nothing

function TimeSteppers.update_lagrangian_particle_state!(particles::LagrangianParticles, model)
    grid = model.grid
    arch = architecture(grid)

    # Update particle "properties"
    for (name, field) in pairs(particles.tracked_fields)
        compute!(field)
        particle_property = getproperty(particles.properties, name)
        ℓx, ℓy, ℓz = map(instantiate, location(field))

        launch_over_particles!(arch, length(particles), update_property!,
                               particle_property, particles.properties, grid, datatuple(field), ℓx, ℓy, ℓz)
    end

    return nothing
end
