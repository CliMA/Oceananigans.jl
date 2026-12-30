using Oceananigans.Fields: Fields, flatten_tuple

Fields.flatten_tuple(mro::MultiRegionObject) = flatten_tuple(mro.regional_objects)
