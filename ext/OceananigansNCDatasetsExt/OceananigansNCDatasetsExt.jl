"""
    OceananigansNCDatasetsExt

Extension that adds NetCDF (via NCDatasets.jl) read/write support to Oceananigans.jl.

# Features

- NetCDFWriter: Saves model output and metadata to NetCDF files.
- Grid reconstruction: Saves all grid construction and boundary info for accurate grid reconstruction.
- FieldTimeSeries: Loads time series from NetCDF files.
"""
module OceananigansNCDatasetsExt

using NCDatasets: NCDataset, defDim, defGroup, defVar, dimnames, name, sync
using NCDatasets.CommonDataModel: CommonDataModel, AbstractDataset
using NCDatasets.DiskArrays: AbstractDiskArray

using Dates: AbstractTime, UTC, now, DateTime
using Printf: @sprintf
using OrderedCollections: OrderedDict
using Statistics: mean

using Oceananigans: Oceananigans, prettytime, pretty_filesize, AbstractModel, initialize!, instantiated_location
using Oceananigans.AbstractOperations: AbstractOperation
using Oceananigans.Architectures: Architectures, CPU, GPU, architecture, child_architecture, on_architecture
using Oceananigans.Fields: Fields, AbstractField, Field, data, interior, set!, Reduction, location, indices
using Oceananigans.Grids:
    Center, Face, TwoSided, grid, topology, nodes, λnodes, φnodes, rnodes, constructor_arguments,
    generate_coordinate, validate_topology, AbstractVerticalCoordinate, OrthogonalSphericalShellGrid, LatitudeLongitudeRotation
using Oceananigans.OrthogonalSphericalShellGrids:
    TripolarGrid, RotatedLatitudeLongitudeGrid,
    Tripolar,
    conformal_mapping_info
using Oceananigans.ImmersedBoundaries:
    ImmersedBoundaryGrid, GridFittedBottom, GridFittedBoundary, PartialCellBottom,
    GridFittedVerticalBoundaries, PartialCellVerticalBoundaries,
    CenterImmersedCondition, InterfaceImmersedCondition, bottom_height_field
using Oceananigans.DistributedComputations: DistributedGrid
using Oceananigans.Models: LagrangianParticles
using Oceananigans.OutputReaders:
    OutputReaders,
    FieldTimeSeries,
    auto_extension,
    InMemoryFTS,
    time_indices,
    InMemory,
    Linear,
    time_indices_length,
    new_data,
    UnspecifiedBoundaryConditions,
    NetCDFPath
using Oceananigans.OutputWriters:
    OutputWriters,
    NetCDFWriter,
    validate_dimensions_grid,
    write_grid_reconstruction_data!,
    convert_for_netcdf,
    materialize_from_netcdf,
    reconstruct_grid,
    trilocation_dim_name,
    output_averaging_schedule,
    show_averaging_schedule,
    WindowedTimeAverage,
    TimeDerivative,
    TimeFilteredOutput,
    NoFileSplitting,
    update_file_splitting_schedule!,
    construct_output,
    written_output,
    slice_fetched_output,
    output_names,
    time_average_outputs,
    has_initial_output,
    output_time,
    write_to_disk!,
    with_architecture_suffix,
    fetch_output,
    convert_output,
    fetch_and_convert_output,
    show_array_type,
    default_dimension_attributes,
    gather_dimensions,
    gather_grid_metrics,
    gather_immersed_boundary,
    field_dimensions,
    field_auxiliary_coordinates,
    squeeze_reduced_dimensions,
    restrict_to_interior,
    inflate_reduced_dimensions,
    materialize_serialized_output,
    materialize_grid_arguments,
    serialize_vertical_coordinate,
    construct_ossg_halo_padded_array,
    halo_fill_2d_metric
using Oceananigans.Utils:
    materialize_schedule, versioninfo_with_gpu, oceananigans_versioninfo, prettykeys,
    time_difference_in_seconds

#####
##### Include scripts
#####

# Both Oceananigans and DiskArrays define a `copyto!` for this pair; the Oceananigans
# semantics (copy into the interior) apply.
Base.copyto!(f::Field, src::AbstractDiskArray) = copyto!(interior(f), src)

include("utils.jl")
include("dimensions.jl")
include("grid_reconstruction.jl")
include("netcdf_writer.jl")
include("output_readers.jl")

end # module
