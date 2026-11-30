const disabled_passes = ["while_dus_ds_simplify",
                         "while_dus_dus_simplify",
                         "remove_loop_carried_dependencies_from_while_load_operations",
                         "while_is_copy_simplify",
                         "loop_unswitch",
                         "while_elementwise_reduction_to_reduce",
                         "enzyme_hlo_unroll"]

reactant_compile_options(; kwargs...) = Reactant.CompileOptions(; raise = true,
                                                                  raise_first = true,
                                                                  sync = true,
                                                                  excluded_passes = disabled_passes,
                                                                  kwargs...)
