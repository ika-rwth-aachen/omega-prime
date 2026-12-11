# 0.3.11

Long recordings (a continuous drive of several minutes on a long ASAM OpenDRIVE road) no longer run out of time or
memory. Results without the new parameters are unchanged (for equal predicted timegaps the reported object
timestamp `p_timegaps.total_nanos` depends on row order, as it did before).

- `Locator`: building it and locating points take time linear in the vertices of a lane, not quadratic. Lanes are
  tested as prepared geometries after a bounding-box query of the tree. `needs_angle_adjustment` was decided by the
  first vertex of the line, which lies at distance 0, so it is now the test `lon_distances >= epsi` itself; the vertex
  distances are no longer computed. Breaking: `needs_angle_adjustment(lon_distances)` takes only the distances along
  the line, `xy2st` has no parameter `line_point_distances`, and `Locator.lane_point_distances` and
  `ShapelyTrajectoryTools.get_line_point_distances` are gone. Results are unchanged.
- `timegaps`: only the columns it uses go into the cross join with the time window (which polars runs as a
  range join); it carried every column of both sides before. The expression is unchanged, so are the results.
  The intermediate property `crossed` therefore only holds `idx`, `total_nanos`, `geometry`, `distance_traveled`
  and `vel` of both sides (the ego's with the suffix `_ego`).
- `p_timegaps`: new parameter `overlap_horizon` [ns]. With it only overlaps within the horizon of the ego timestamp
  are used, computed block by block; without it (default) every overlap of the pair is used, as before.
- `Recording.from_file(step_size=...)` also reaches an ASAM OpenDRIVE map embedded in an MCAP file.
- `Recording.cut_to_timespan(start, end)`: the part of a recording between two timestamps (both included) as a new
  recording of the same class. Traffic light states, environmental conditions and the frame offsets of the projections
  are cut with the moving objects, and a projected recording keeps its `*_original` columns together with the
  projection metadata, so its export stays correct.
- `Recording.from_file(raise_projection_errors=True)` raises if applying the projections fails. By default it
  issues a `UserWarning` and goes on with the unprojected recording, as before.

# 0.3.10

- `Recording` reads, stores and writes the OSI `EnvironmentalConditions` of a recording (MCAP and Parquet), see `Recording.environmental_conditions`, `Recording.set_environmental_conditions` and `Recording.environmental_conditions_df`.
  `environmental_conditions_df` gives null for a field that is not set and the value for a field set to 0; `omega_prime.environmental_conditions.from_row` turns a row back into conditions, `runs` merges equal consecutive conditions and `precipitation_references` builds the `source_reference` entries of a measured precipitation.
  Breaking: `from_file`, `from_osi_gts` and `from_parquet` pass the conditions to `__init__` as keyword argument `environmental_conditions`, and `interpolate` passes `projections`, `traffic_light_states` and `environmental_conditions` (in 0.3.9 only `df`, `map` and `host_vehicle_idx`).
  A subclass of `Recording` has to accept these arguments, e.g. by passing `**kwargs` on to `Recording.__init__`.
- `Recording.interpolate` returns the recording and keeps traffic light states, environmental conditions and projections.
  The original pose and motion (`x/y/z/yaw/vel_x/vel_y/acc_x/acc_y_original`) are interpolated in the source CRS and kept, so a normal export after `interpolate` restores all of them.
- `Recording.interpolate` takes type, subtype and role from the nearest sample in time linear in the samples of a track; the distance matrix of all pairs did not fit into memory for a long track.
  The resampling lives in `omega_prime.interpolation`; breaking: `omega_prime.recording.nearest_interp` is replaced by `omega_prime.interpolation.nearest`.

# 0.3.9

- `Recording.apply_projections` (also run by `Recording.from_file` with `apply_proj=True`) transforms `yaw`, `vel_x`/`vel_y`, `acc_x`/`acc_y` and the bounding box polygons together with the positions.
  Directions go through the local derivative (Jacobian) of the projection chain, so they follow the projected positions.
  For conformal projections this is a rotation by the frame offset yaw, the map offset heading and the grid convergence between the source and the map projection (e.g. about 2.3 deg between UTM zone 32N and a local transverse Mercator at 6 deg E).
  Velocities and accelerations keep their length.
  Before, only `x`/`y` were transformed, so headings and motion vectors no longer matched the projected positions, and `materialize_projection` wrote this mismatch into the exported file.
- `Recording.apply_projections` warns if the transformation changes lengths by more than 1 % in any direction, e.g. to or from Web Mercator (EPSG:3857) or an equirectangular projection: directions follow the projected positions, but dimensions, speeds and accelerations are not scaled.
- `Recording.apply_projections` supports recordings in degrees (`x` longitude, `y` latitude, e.g. `+proj=longlat` or `OGC:CRS84`): `yaw`, `vel_*` and `acc_*` are metric, with x pointing east and y north.
- `Recording.apply_projections` raises a `ValueError` (and leaves the recording unchanged) if
  - the transformation mirrors the coordinates, e.g. a CRS with northing or latitude first on one side; before, the positions were silently mirrored,
  - the map projection is in degrees and differs from the projection of the recording,
  - a projection offset with a yaw is given for coordinates in degrees.
- `yaw_original`, `vel_x_original`, `vel_y_original`, `acc_x_original` and `acc_y_original` keep the values from before the projection; a normal export restores them like `x_original`/`y_original`/`z_original`.
- `Recording.apply_projections` warns if some rows carry a projection offset and others have none (rows without an offset are projected as source CRS coordinates).
  It decides per row: a frame's own offset, an explicit `None` (no offset, even with a default offset) or the default offset for frames without an entry.
- `Recording.apply_projections` computes from the `*_original` columns: a repeated call (e.g. after `Recording.from_file` with `apply_proj=True`) gives the same result.
  Before, a second call shifted and transformed the already projected positions again.
- `Recording.from_file` with `apply_proj=True` issues a `UserWarning` that names the file if the projection fails; before, it only logged the error, and the recording silently kept values that do not fit the map.
- `Recording.apply_projections` keeps nulls in `x`, `y`, `yaw`, `vel_*` and `acc_*`; a vector with a missing component is null in both components.
  Rows without a position get null directions: the rotation at their position is unknown.
- `Recording.apply_projections` stores the source CRS in `projections["proj_string"]` when it was taken from the map.
  Before, projecting onto another map took the CRS of the new map as the CRS of the original columns (B -> B instead of A -> B) and the export named it.
- Frame numbers follow `total_nanos` in ascending order.
- `Recording.to_osi_gts` (`.mcap` export) writes the map's `proj_string` for a recording without an own `proj_string` also when the map was not parsed before.

# 0.3.8

- `ShapelyTrajectoryTools.trajectory_axis(x, y, yaw, l_append, still)`: the reference axis of a trajectory, its path extended at both ends.
  A trajectory standing throughout (`still`) or with a path shorter than `min_length` gets an axis through its first valid position along its first valid yaw; None without path and yaw.
  `curvilinear_projection` uses it.
- Breaking: `extend_linestring(heading=..., min_length=...)` extends a point, an empty line or a path shorter than `min_length` (0.1 m) along `heading` and raises `ValueError` without one.
  Before, a point or an empty line was extended by 1 along the y-axis and a short path along its own geometry.
- `curvilinear_projection`: an ego without path and yaw gives NaN instead of an axis in a made-up direction.
- `Locator`: a lane is extended along its own geometry however short; a lane without a centerline direction (a point, an empty line or coinciding points) is skipped with a warning, so there are fewer lanes and the internal lane indices shift.
  Routes through a skipped lane are lost.
- `MapOdr`: lanes without geometry are dropped with a warning and their predecessors linked to their successors.
  pyxodr gives a lane section shorter than `step_size` (at most one sample) zero coordinates, a lane at the origin.
  The `Locator` therefore no longer skips any lane of an ASAM OpenDRIVE map.

# 0.3.7

- Cap `polars<2`: polars-st is not yet compatible with polars 2 (metaclass conflict on import).

# 0.3.6

- Calculate TTC (Time to Collision) and THW (Time Headway) in omega-prime with Polars.

# 0.3.4

 - Add the `qualify` command to CLI.
 - Added metrics to the qualification methodology
   - Attribute completeness
   - Non-default attribute accuracy
   - Object type coverage
   - Record completeness
   - Temporal completeness
   - Class completeness
   - Duplicate record rate
- Refactored metrics to be more modular and reusable
- Added tests for existing metrics, metric-class and metrics-manager
