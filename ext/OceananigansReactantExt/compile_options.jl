# Disable pattern optimization that matches while operations because on every operation queued to the optimization worklist,
# these while operations patterns try to match on the parent while operations first. Similarly, zero_extent_tensor_canon
# tries to match every stablehlo operation.
const disabled_passes = ["while_dus_ds_simplify",
                         "while_dus_dus_simplify",
                         "remove_loop_carried_dependencies_from_while_load_operations",
                         "while_is_copy_simplify",
                         "loop_unswitch",
                         "while_elementwise_reduction_to_reduce",
                         "enzyme_hlo_unroll",
                         "greedy_while_loop_batch_fission",
                         "zero_extent_tensor_canon"]

reactant_compile_options(; kwargs...) = Reactant.CompileOptions(; raise = true,
                                                                  raise_first = true,
                                                                  sync = true,
                                                                  excluded_passes = disabled_passes,
                                                                  kwargs...)
