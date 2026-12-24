using Test

# In a subprocess, because the number of virtual devices is fixed when Reactant starts
@testset "Test sharded TripolarGrid..." begin
    script = joinpath(@__DIR__, "..", "setup", "run_tripolar_sharding_tests.jl")
    @test success(pipeline(`$(Base.julia_cmd()) --project=$(Base.active_project()) --check-bounds=auto -O0 $script`; stdout, stderr))
end
