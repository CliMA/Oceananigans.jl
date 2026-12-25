# Disable pattern optimization that matches while operations because on every operation queued to the optimization worklist,
# these while operations patterns try to match on the parent while operations first. Similarly, zero_extent_tensor_canon
# tries to match every stablehlo operation. The pattern dus_reshape inserts constants before it gives up on an array update
# that it cannot rewrite, which counts as a change, so that the pass never ends.
const disabled_passes = ["remove_loop_carried_dependencies_from_while_load_operations",
                         "while_is_copy_simplify",
                         "loop_unswitch",
                         "while_elementwise_reduction_to_reduce",
                         "greedy_while_loop_batch_fission",
                         "zero_extent_tensor_canon",
                         "dus_reshape"]

# The pattern broadcast_reshape spreads one level of a vertical array over a horizontal plane as if its vertical dimension were
# a horizontal one, which XLA splits on a sharded architecture, with messages between all devices of a row or column.
passes_to_exclude(arch) = disabled_passes
passes_to_exclude(::Architectures.ShardedDistributed) = [disabled_passes; "broadcast_reshape"]

# Shardings are exported to MHLO because the default `shardy_passes` of Reactant 0.2.318 fail to compile an all-to-all
# that comes from a sharding constraint. Programs without sharded arguments run no Shardy passes.
reactant_compile_options(arch = Architectures.ReactantState(); kwargs...) =
    Reactant.CompileOptions(; raise = true,
                              raise_first = true,
                              sync = true,
                              shardy_passes = :to_mhlo_shardings,
                              excluded_passes = passes_to_exclude(arch),
                              kwargs...)
