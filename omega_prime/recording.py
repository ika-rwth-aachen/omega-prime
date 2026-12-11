import copy
import itertools
import typing
from pathlib import Path
from warnings import warn

import altair as alt
import betterosi
import numpy as np
import polars as pl
import polars_st as st
import pyarrow
import pyarrow.parquet as pq
import pyproj
import shapely
from matplotlib import pyplot as plt
from matplotlib.patches import Polygon as PltPolygon

from . import environmental_conditions as envc
from .environmental_conditions import (  # noqa: F401
    PRECIPITATION_AMOUNT_REFERENCE_TYPE,
    PRECIPITATION_INTENSITY_REFERENCE_TYPE,
)
from .map import MapOsi, MapOsiCenterline, ProjectionOffset
from .map_odr import MapOdr
from .maposicenterlinesegmentation import MapOsiCenterlineSegmentation
from .mapodrsegmentation import MapODRSegmentation
from . import interpolation
from .projection import (
    ORIGINAL_COLUMNS,
    decode_projections,
    encode_projections,
    has_originals,
    offset_for_timestamp,
    originals_to_source,
    project_moving_objects,
    restore_originals,
    row_offsets,
    source_to_originals,
    validate_projections,
)
from .schemas import polars_schema, recording_moving_object_schema
from . import types


def timestamp2ts(timestamp: betterosi.Timestamp):
    return timestamp.seconds * 1_000_000_000 + timestamp.nanos


class MovingObject:
    def __init__(self, recording, idx):
        super().__init__()
        self.idx = int(idx)
        self._recording = recording
        self._df = self._recording._df.filter(idx=self.idx)
        self._mv_df = self._recording._mv_df.filter(idx=self.idx)

    @property
    def df(self):
        return self._df

    @property
    def polygon(self):
        return self._df["polygon"]

    @property
    def nanos(self):
        return self._df["total_nanos"]

    def plot(self, ax: plt.Axes | None = None):
        if ax is None:
            fig, ax = plt.subplots(1, 1)
            ax.set_aspect(1)
        ax.plot(self.x, self.y, label=str(self.idx), c="red", alpha=0.5)

    def plot_mv_frame(self, ax: plt.Axes, frame: int):
        polys = self._df.filter(pl.col("frame") == frame)["polygon"]
        for p in polys:
            ax.add_patch(PltPolygon(p.exterior.coords, fc="red", alpha=0.2))

    def __getattr__(self, k):
        try:
            return self._mv_df[k].first()
        except:
            try:
                return self._df[k]
            except:
                return self._df[k[:-1]]


MAP_CLASSES = [
    MapOdr,
    MapOsi,
    MapOsiCenterline,
]


def bbx_to_polygon(df):
    dxl = (pl.col("length") / 2) * pl.col("yaw").cos()
    dxw = (pl.col("width") / 2) * pl.col("yaw").sin()
    dyl = (pl.col("length") / 2) * pl.col("yaw").sin()
    dyw = (pl.col("width") / 2) * pl.col("yaw").cos()
    df = df.with_columns(
        pl.concat_list(
            pl.concat_list(pl.col("x") + dx, pl.col("y") + dy)
            for dx, dy in [
                (dxl - dxw, dyl + dyw),
                (dxl + dxw, dyl - dyw),
                (-dxl + dxw, -dyl - dyw),
                (-dxl - dxw, -dyl + dyw),
                (dxl - dxw, dyl + dyw),
            ]
        )
        .reshape((df.height, 1, 5, 2))
        .alias("coords")
    )
    df = df.with_columns(st.polygon(pl.col("coords")).alias("geometry"))
    df = df.with_columns(pl.col("geometry").st.to_shapely().alias("polygon"))
    return df


class Recording:
    """Class representing a continuous traffic observation. Usually corresponds to one omega-prime file.

    Internally, the Recording uses a Polars DataFrame to store moving object data. Each row in the DataFrame
    represents the state of a moving object at a specific timestamp.

    Attributes:
        df (pl.DataFrame): Polars DataFrame containing the moving object data.
        map (MapOsi | MapOsiCenterline | MapOdr | None): Map associated with the recording.
        projections (dict): Projection metadata with structure
            `{"proj_string": str | None, None: ProjectionOffset | None, int: ProjectionOffset | None}`.
        traffic_light_states (dict): Dictionary mapping timestamps to traffic light states.
        environmental_conditions (dict): Dictionary mapping timestamps (`total_nanos`) to
            `betterosi.EnvironmentalConditions`. Only timestamps that carry conditions have an entry.
            Conditions of timestamps without moving objects are kept in the dictionary but not exported.
        host_vehicle_idx (int | None): Index of the host vehicle, if applicable.
    """

    _MovingObjectClass: typing.ClassVar = MovingObject

    def _source_proj_string(self) -> str | None:
        "CRS of the coordinates: the `proj_string` of the projections, otherwise the one of the attached map."
        proj_string = self.projections.get("proj_string")
        if proj_string is None and self.map is not None:
            self._parse_map_projection()
            proj_string = getattr(self.map, "proj_string", None)
        return proj_string

    @staticmethod
    def get_moving_object_ground_truth(
        nanos: int,
        df: pl.DataFrame,
        host_vehicle_idx: int | None = None,
        validate: bool = False,
    ) -> betterosi.GroundTruth:
        if validate:
            recording_moving_object_schema.validate(df, lazy=True)

        def get_object(row):
            return betterosi.MovingObject(
                id=betterosi.Identifier(value=row["idx"]),
                type=betterosi.MovingObject.Type(row["type"]),
                base=betterosi.BaseMoving(
                    dimension=betterosi.Dimension3d(length=row["length"], width=row["width"], height=row["height"]),
                    position=betterosi.Vector3d(x=row["x"], y=row["y"], z=row["z"]),
                    orientation=betterosi.Orientation3d(roll=row["roll"], pitch=row["pitch"], yaw=row["yaw"]),
                    velocity=betterosi.Vector3d(x=row["vel_x"], y=row["vel_y"], z=row["vel_z"]),
                    acceleration=betterosi.Vector3d(x=row["acc_x"], y=row["acc_y"], z=row["acc_z"]),
                ),
                vehicle_classification=betterosi.MovingObject.VehicleClassification(
                    type=row["subtype"] if row["subtype"] != -1 else None,
                    role=row["role"] if row["role"] != -1 else None,
                ),
            )

        mvs = [get_object(r) for r in df.iter_rows(named=True)]
        gt = betterosi.GroundTruth(
            version=betterosi.InterfaceVersion(
                version_major=types.version_major, version_minor=types.version_minor, version_patch=types.version_patch
            ),
            timestamp=betterosi.Timestamp(seconds=int(nanos // int(1e9)), nanos=int(nanos % int(1e9))),
            host_vehicle_id=(None if host_vehicle_idx is None else betterosi.Identifier(value=host_vehicle_idx)),
            moving_object=mvs,
        )
        return gt

    @staticmethod
    def _ensure_polars_dataframe(df: typing.Any) -> pl.DataFrame:
        "Ensure that the input data is a Polars DataFrame with the correct schema, converting if necessary."
        if isinstance(df, pl.DataFrame):
            return df
        return pl.DataFrame(df, schema_overrides=polars_schema)

    @staticmethod
    def _build_frame_mapping(df: pl.DataFrame) -> tuple[dict[int, int], pl.DataFrame]:
        "Build a mapping from `total_nanos` to frame numbers and return both the mapping and a DataFrame for joining."
        nanos2frame = {n: i for i, n in enumerate(df["total_nanos"].unique().sort())}
        mapping = pl.DataFrame(
            {
                "total_nanos": list(nanos2frame.keys()),
                "frame": list(nanos2frame.values()),
            },
            schema=dict(total_nanos=polars_schema["total_nanos"], frame=pl.UInt32),
        )
        return nanos2frame, mapping

    @staticmethod
    def _attach_frame_column(df: pl.DataFrame, mapping: pl.DataFrame) -> pl.DataFrame:
        if "frame" in df.columns:
            df = df.drop("frame")
        return df.join(mapping, on="total_nanos", how="left")

    @staticmethod
    def _ensure_motion_norm_columns(df: pl.DataFrame) -> pl.DataFrame:
        exprs = []
        if "vel" not in df.columns:
            exprs.append((pl.col("vel_x") ** 2 + pl.col("vel_y") ** 2).sqrt().alias("vel"))
        if "acc" not in df.columns:
            exprs.append((pl.col("acc_x") ** 2 + pl.col("acc_y") ** 2).sqrt().alias("acc"))
        if exprs:
            df = df.with_columns(*exprs)
        return df

    def __init__(
        self,
        df,
        map=None,
        projections=None,
        host_vehicle_idx: int | None = None,
        validate=False,
        traffic_light_states: dict | None = None,
        environmental_conditions: dict | None = None,
    ):
        "Initialize a Recording instance."
        df = self._ensure_polars_dataframe(df)
        if "total_nanos" not in df.columns:
            raise ValueError("df must contain column `total_nanos`.")
        nanos2frame, mapping = self._build_frame_mapping(df)
        df = self._attach_frame_column(df, mapping)
        df = self._ensure_polars_dataframe(df)
        if validate:
            recording_moving_object_schema.validate(df, lazy=True)

        super().__init__()
        self.nanos2frame = nanos2frame

        df = self._ensure_motion_norm_columns(df)
        self.projections = validate_projections(projections)
        self.traffic_light_states = traffic_light_states if traffic_light_states is not None else {}
        self.environmental_conditions = environmental_conditions if environmental_conditions is not None else {}

        df = bbx_to_polygon(df)

        self._df = df
        self.map = map
        self._moving_objects = None
        self.host_vehicle_idx = host_vehicle_idx
        self.mapsegment = None

    @property
    def df(self):
        return self._df

    @property
    def host_vehicle(self):
        return self.moving_objects.get(self.host_vehicle_idx, None)

    @property
    def moving_objects(self):
        if self._moving_objects is None:
            self._mv_df = (
                self._df.group_by("idx")
                .agg(
                    pl.col("length", "width", "height").mean(),
                    pl.col("type", "subtype", "role").mode().sort().first(),
                    pl.col("frame").min().alias("birth"),
                    pl.col("frame").max().alias("end"),
                    pl.col("total_nanos").min().alias("t_birth"),
                    pl.col("total_nanos").max().alias("t_end"),
                )
                .with_columns(
                    pl.col("type").map_elements(lambda x: betterosi.MovingObject.Type(x), return_dtype=object),
                    pl.col("subtype").map_elements(
                        lambda x: betterosi.MovingObject.VehicleClassification.Type(x) if x != -1 else None,
                        return_dtype=object,
                    ),
                    pl.col("role").map_elements(
                        lambda x: betterosi.MovingObject.VehicleClassification.Role(x).name if x != -1 else None,
                        return_dtype=object,
                    ),
                )
            )
            self._moving_objects = {int(idx): self._MovingObjectClass(self, idx) for idx in self._df["idx"].unique()}

        return self._moving_objects

    def set_environmental_conditions(
        self, conditions: betterosi.EnvironmentalConditions, nanos: typing.Iterable[int] | None = None
    ):
        """
        Set environmental conditions for the given timestamps (default: all frames of the recording).
        Each timestamp gets its own copy of `conditions`.
        """
        for n in self.nanos2frame if nanos is None else nanos:
            self.environmental_conditions[int(n)] = copy.deepcopy(conditions)

    @property
    def environmental_conditions_df(self) -> pl.DataFrame:
        """
        Environmental conditions as a DataFrame with one row per timestamp that carries conditions.
        Enumerations are given as their integer value. A field that is not set (also one of an unset sub-message
        `time_of_day`, `clouds`, `wind`, `sun`) is null; a field set to 0 is 0 (calm wind, sun on the horizon).
        `precipitation_intensity` (mm/h) and `precipitation_amount` (mm) are measured values taken from
        `source_reference` and null if there is no such reference. `environmental_conditions.from_row` is the inverse.
        """
        return envc.to_df(self.environmental_conditions, self.nanos2frame)

    def _parse_map_projection(self):
        if self.map is None:
            raise ValueError("A map is required to apply or materialize a projection.")
        if isinstance(self.map, MapOdr):
            self.map.parse_projection()
        elif hasattr(self.map, "parse_projection"):
            self.map.parse_projection()
        elif hasattr(self.map, "parse"):
            self.map.parse()

    @property
    def _is_projected(self) -> bool:
        "Whether `apply_projections` ran: it keeps the values from before in the `*_original` columns."
        return "x_original" in self._df.columns

    def _materialized_projection_metadata(self) -> dict[typing.Any, typing.Any]:
        if not self._is_projected:
            raise ValueError(
                "No applied projection found. Load with `apply_proj=True` or call `apply_projections()` first."
            )

        self._parse_map_projection()
        target_proj_string = getattr(self.map, "proj_string", None)
        if target_proj_string is None:
            raise ValueError("The attached map does not define a target projection.")

        projections: dict[typing.Any, typing.Any] = {"proj_string": target_proj_string}
        target_offset = getattr(self.map, "proj_offset", None)
        if target_offset is not None:
            # The current coordinates are map-local. Reusing the map offset ensures that
            # loading the exported file and applying projections is idempotent.
            projections[None] = target_offset
        return projections

    def _export_view(self, materialize_projection: bool) -> tuple[pl.DataFrame, dict[typing.Any, typing.Any]]:
        """
        Moving objects and projection metadata to export: the projected coordinates described by the map's projection
        if `materialize_projection`, otherwise the values from before the projection with the recording's metadata.
        """
        if materialize_projection:
            return self._df, self._materialized_projection_metadata()
        return restore_originals(self._df), self.projections

    def to_osi_gts(
        self, *, materialize_projection: bool = False
    ) -> typing.Generator[betterosi.GroundTruth, None, None]:
        """Yield OSI GroundTruth messages.

        By default, any temporary projection is reversed for export. Set
        ``materialize_projection=True`` to export the currently projected coordinates and
        describe them using the attached map's projection metadata.
        """
        first_iteration = True
        df_export, projections = self._export_view(materialize_projection)
        # The materialized metadata always names the map's CRS; the recording's may leave it to the map.
        source_proj_string = projections.get("proj_string") or self._source_proj_string()
        for [nanos], group_df in df_export.sort(["total_nanos"]).group_by("total_nanos", maintain_order=True):
            gt = self.get_moving_object_ground_truth(
                nanos, group_df, host_vehicle_idx=self.host_vehicle_idx, validate=False
            )
            proj_offset = offset_for_timestamp(projections, int(nanos))
            if source_proj_string is not None:
                gt.proj_string = source_proj_string
            if proj_offset is not None:
                gt.proj_frame_offset = betterosi.GroundTruth.ProjFrameOffset(
                    position=betterosi.Vector3d(x=proj_offset.x, y=proj_offset.y, z=proj_offset.z),
                    yaw=proj_offset.yaw,
                )
            if first_iteration:
                first_iteration = False
                if self.map is not None and isinstance(self.map, MapOsi | MapOsiCenterline):
                    gt.lane_boundary = [b._osi for b in self.map.lane_boundaries.values()]
                    gt.lane = [l._osi for l in self.map.lanes.values()]
            if nanos in self.traffic_light_states:
                gt.traffic_light = self.traffic_light_states[nanos]
            if nanos in self.environmental_conditions:
                gt.environmental_conditions = self.environmental_conditions[nanos]
            yield gt

    @classmethod
    def from_osi_gts(cls, gts: list[betterosi.GroundTruth], **kwargs):
        projs: dict[typing.Any, typing.Any] = {"proj_string": None}
        traffic_light_states = {}
        environmental_conditions = {}

        gts, tmp_gts = itertools.tee(gts, 2)
        first_gt = next(tmp_gts)
        if first_gt.host_vehicle_id is not None:
            host_vehicle_idx = first_gt.host_vehicle_id.value
        else:
            host_vehicle_idx = None

        def get_gts():
            for i, gt in enumerate(gts):
                total_nanos = gt.timestamp.seconds * 1_000_000_000 + gt.timestamp.nanos
                if gt.proj_frame_offset is not None and gt.proj_frame_offset.position is None:
                    raise ValueError(
                        f"Offset of {i}th ground truth message (total_nanos={total_nanos}) is set without position."
                    )

                projs[total_nanos] = (
                    ProjectionOffset(
                        x=gt.proj_frame_offset.position.x,
                        y=gt.proj_frame_offset.position.y,
                        z=gt.proj_frame_offset.position.z,
                        yaw=gt.proj_frame_offset.yaw,
                    )
                    if gt.proj_frame_offset is not None
                    else None
                )

                if gt.proj_string is not None:
                    normalized_proj_string = gt.proj_string.strip()
                    if normalized_proj_string:
                        if projs["proj_string"] is None:
                            projs["proj_string"] = normalized_proj_string
                        elif projs["proj_string"] != normalized_proj_string:
                            raise ValueError(
                                f"Conflicting projection strings: {projs['proj_string']} vs {normalized_proj_string} at gt index {i} (total_nanos={total_nanos})."
                            )

                traffic_light_states[total_nanos] = gt.traffic_light
                if gt.environmental_conditions is not None:
                    environmental_conditions[total_nanos] = gt.environmental_conditions

                for mv in gt.moving_object:
                    yield dict(
                        total_nanos=total_nanos,
                        idx=mv.id.value,
                        x=mv.base.position.x,
                        y=mv.base.position.y,
                        z=mv.base.position.z,
                        vel_x=mv.base.velocity.x,
                        vel_y=mv.base.velocity.y,
                        vel_z=mv.base.velocity.z,
                        acc_x=mv.base.acceleration.x,
                        acc_y=mv.base.acceleration.y,
                        acc_z=mv.base.acceleration.z,
                        length=mv.base.dimension.length,
                        width=mv.base.dimension.width,
                        height=mv.base.dimension.height,
                        roll=mv.base.orientation.roll,
                        pitch=mv.base.orientation.pitch,
                        yaw=mv.base.orientation.yaw,
                        type=mv.type,
                        role=(mv.vehicle_classification.role if mv.type == betterosi.MovingObject.Type.VEHICLE else -1),
                        subtype=(
                            mv.vehicle_classification.type if mv.type == betterosi.MovingObject.Type.VEHICLE else -1
                        ),
                    )

        df_mv = pl.DataFrame(get_gts(), schema=polars_schema).sort(["total_nanos", "idx"])
        # conditions given explicitly (not None) take precedence over those of the ground truths
        if kwargs.get("environmental_conditions") is None:
            kwargs["environmental_conditions"] = environmental_conditions
        return cls(
            df_mv,
            projections=projs,
            host_vehicle_idx=host_vehicle_idx,
            traffic_light_states=traffic_light_states,
            **kwargs,
        )

    def to_mcap(self, filepath, *, materialize_projection: bool = False):
        """Store Recording as an MCAP file.

        Set ``materialize_projection=True`` to store the currently projected coordinates
        instead of restoring the original pose columns.
        """
        if Path(filepath).suffix != ".mcap":
            raise ValueError()
        map_time = 0
        if self._df.height != 0:
            min_total_nanos = self._df["total_nanos"].drop_nulls().min()
            if min_total_nanos is not None:
                map_time = int(min_total_nanos)
        with betterosi.Writer(filepath) as w:
            for gt in self.to_osi_gts(materialize_projection=materialize_projection):
                w.add(gt)
            if isinstance(self.map, MapOdr):
                w.add(self.map.to_osi(), topic="ground_truth_map", log_time=map_time)
            elif (
                self.map is not None and not isinstance(self.map, MapOsi) and not isinstance(self.map, MapOsiCenterline)
            ):
                warn(f"The map {self.map} could not be saved to `mcap`")

    @classmethod
    def from_parquet(cls, filename, parse_map: bool = False, step_size: float = 0.01, **kwargs):
        t = pq.read_table(filename)
        df = pl.DataFrame(t, schema_overrides=polars_schema)
        host_vehicle_idx = None
        projections: dict[typing.Any, typing.Any] = {}
        environmental_conditions: dict[int, betterosi.EnvironmentalConditions] = {}
        map = None
        metadata = t.schema.metadata or {}
        if metadata:
            if b"host_vehicle_idx" in metadata:
                host_vehicle_idx = int(metadata[b"host_vehicle_idx"].decode())

            projections = decode_projections(metadata.get(b"projections_json"))
            try:
                environmental_conditions = envc.decode(
                    metadata.get(b"environmental_conditions_json"), df["total_nanos"].unique()
                )
            except Exception as e:
                warn(f"The environmental conditions could not be read: {e!r}")

            map_parsing = {}
            for MC in MAP_CLASSES:
                if MC._binary_json_identifier in metadata:
                    try:
                        map = MC._from_binary_json(
                            metadata,
                            parse_map=parse_map,
                            step_size=step_size,
                        )
                    except Exception as e:
                        map_parsing[MC.__name__] = str(e)
                    else:
                        if map is not None:
                            break

        # conditions given explicitly (not None) take precedence over those of the file
        if kwargs.get("environmental_conditions") is None:
            kwargs["environmental_conditions"] = environmental_conditions
        return cls(
            df,
            map=map,
            host_vehicle_idx=host_vehicle_idx,
            projections=projections,
            **kwargs,
        )

    def to_parquet(self, filename, *, materialize_projection: bool = False):
        """Store Recording as a Parquet file.

        Set ``materialize_projection=True`` to store the currently projected coordinates
        instead of restoring the original pose columns.
        """
        metadata = {}
        if self.host_vehicle_idx is not None:
            metadata[b"host_vehicle_idx"] = str(self.host_vehicle_idx).encode()
        proj_meta = {}
        df_export, projections = self._export_view(materialize_projection)
        encoded_projections = encode_projections(projections)
        if encoded_projections:
            proj_meta[b"projections_json"] = encoded_projections
        encoded_conditions = envc.encode(self.environmental_conditions, self.nanos2frame)
        if encoded_conditions:
            metadata[b"environmental_conditions_json"] = encoded_conditions
        to_drop = ["frame"]
        optional_cols = [
            "polygon",
            "global_lat",
            "global_lon",
            "global_alt",
            "global_yaw",
            "proj_string",
            *ORIGINAL_COLUMNS,
        ]
        to_drop.extend([c for c in optional_cols if c in df_export.columns])
        t = pyarrow.table(df_export.drop(*to_drop))
        map_meta = self.map._to_binary_json() if self.map is not None else {}

        t = t.cast(t.schema.with_metadata(metadata | proj_meta | map_meta))
        pq.write_table(t, filename)

    @classmethod
    def from_file(
        cls,
        filepath,
        map_path: str | None = None,
        validate: bool = False,
        parse_map: bool = False,
        step_size: float = 0.01,
        apply_proj: bool = True,
        raise_projection_errors: bool = False,
        **kwargs,
    ) -> "Recording":
        """Load a Recording from a file. Supports `.parquet`, `.osi` and `.mcap` files.

        Parameters:
            filepath (str): Path to the input file.
            map_path (str | None): Optional path to a map file. If None, the map will be loaded from the recording if available.
            validate (bool): Whether to validate the data against the schema.
            parse_map (bool): Whether to create python objects from the map data or just load it.
            step_size (float): Step size for map parsing, if applicable (Used for ASAM OpenDRIVE).
            apply_proj (bool): Whether to apply projection transformations to the recording's moving object data.
                They are applied if the recording carries projection metadata and its source CRS is known (its own
                `proj_string` or that of the map).
            raise_projection_errors (bool): Raise if applying the projections fails, instead of issuing a warning
                and returning the unprojected recording.

        Returns:
            Recording (Recording): The loaded Recording object.
        """
        if filepath is None and map_path is None:
            raise ValueError("Either `filepath` or `map_path` must be provided.")

        if filepath is not None and Path(filepath).suffix == ".parquet":
            r = cls.from_parquet(filepath, parse_map=parse_map, validate=validate, step_size=step_size)
        elif filepath is not None:
            gts = betterosi.read(filepath, return_ground_truth=True)
            r = cls.from_osi_gts(gts, validate=validate)
        if map_path is not None or r.map is None:
            map_path = Path(map_path if map_path is not None else filepath)
            map_parsing = {}
            map = None
            for MC in MAP_CLASSES:
                if map_path.suffix in MC._supported_file_suffixes:
                    try:
                        # the sampling distance only exists for ASAM OpenDRIVE; the OSI maps take no step_size
                        step = {"step_size": step_size} if MC is MapOdr else {}
                        map = MC.from_file(map_path, parse_map=parse_map, **step, **kwargs)
                    except Exception as e:
                        map_parsing[MC.__name__] = str(e)
                    else:
                        break
            if map is not None:
                r.map = map
            elif r.map is None:
                warn(f"No map could be found: {map_parsing}")

        if apply_proj and r._can_apply_projections:
            try:
                r.apply_projections()
            except Exception as e:
                if raise_projection_errors:
                    raise
                # Loading still succeeds, but the unprojected values do not fit the map: make that visible.
                # Python shows a repeated text only once, so name the file.
                warn(
                    f"Failed to apply projections of {filepath}, the recording keeps its unprojected values: "
                    f"{type(e).__name__}: {e}",
                    stacklevel=2,
                )
        return r

    def to_file(self, filepath, *, materialize_projection: bool = False):
        "Store Recording to a file based on its suffix (`.parquet`, `.mcap`)."
        suffix = Path(filepath).suffix.lower()
        if suffix == ".parquet":
            self.to_parquet(filepath, materialize_projection=materialize_projection)
            return
        if suffix == ".mcap":
            self.to_mcap(filepath, materialize_projection=materialize_projection)
            return
        raise ValueError(f"Unsupported file suffix `{suffix}`. Expected one of: `.parquet`, `.mcap`.")

    @property
    def _can_apply_projections(self) -> bool:
        "Whether the recording carries projection metadata and its source CRS is known (`from_file(apply_proj=True)`)."

        return bool(self.projections) and self._source_proj_string() is not None

    def apply_projections(self):
        """
        Project the moving objects from the CRS of the recording into the local frame of the map, based on the
        projection metadata of the recording and the projection of the map.
        Updates the positions `x`, `y`, `z`, the directions `yaw`, `vel_x`/`vel_y`, `acc_x`/`acc_y` and the bounding box
        polygons. The values from before are kept in `<column>_original` columns for export or reference. The
        projection is always computed from these, so calling this method again (e.g. after changing the map) does not
        project twice. A source CRS taken from the map is stored in `projections["proj_string"]`, so it stays the CRS of
        the original columns after the map is replaced.
        See `omega_prime.projection.project_moving_objects` for the handling of directions, units and nulls, and for the
        transformations that warn or raise a `ValueError`. The recording is unchanged if it raises.
        """
        if self._df.height == 0:
            return self

        source_proj_string = self._source_proj_string()
        if source_proj_string is None:
            raise ValueError("No proj_string information available on the recording or attached map.")

        self._parse_map_projection()
        target_crs = self.map.projection
        if not target_crs:
            raise ValueError("Map does not have a valid projection defined.")
        df = project_moving_objects(
            self._df, self.projections, pyproj.CRS.from_string(source_proj_string), target_crs, self.map.proj_offset
        )
        self._df = bbx_to_polygon(df)
        # The originals stay in the source CRS. Keep it, also when it came from this map: a later projection onto
        # another map and the export must not take the CRS of that map instead.
        self.projections["proj_string"] = source_proj_string
        return self

    def interpolate(self, new_nanos: list[int] | None = None, hz: float | None = None):
        """
        Interpolate the recording to new timestamps or a given frequency and return it.
        Traffic light states, environmental conditions and projection offsets are taken from the nearest original
        timestamp. If several original timestamps fall onto one new timestamp (downsampling), the nearest one that
        carries the information is used. When the whole recording is resampled (`new_nanos` not given), this includes
        the original timestamps after the last new one; explicitly given `new_nanos` crop the information to their range.
        The original pose and motion (`<column>_original`, before `apply_projections()`) are interpolated in the source
        coordinate reference system, since the projection offsets can change from one timestamp to the next.
        """
        df = self._df
        originals = has_originals(df)
        if originals:
            df = originals_to_source(df, row_offsets(self.projections, df["total_nanos"]))
        crop = new_nanos is not None
        new_df = interpolation.interpolate_tracks(
            df, np.array(new_nanos) if crop else interpolation.default_nanos(df, hz)
        )

        move = interpolation.carry_over(
            np.array(sorted(self.nanos2frame), dtype=np.int64),
            new_df["total_nanos"].unique().sort().to_numpy(),
            crop,
        )
        per_timestamp = self._per_timestamp_kwargs(move)
        if originals:
            new_df = source_to_originals(new_df, row_offsets(per_timestamp["projections"], new_df["total_nanos"]))
        self.__init__(df=new_df, map=self.map, host_vehicle_idx=self.host_vehicle_idx, **per_timestamp)
        return self

    def cut_to_timespan(self, start: int | None = None, end: int | None = None) -> "Recording":
        """
        The part of the recording from `start` to `end` (`total_nanos`, both included, None for no bound) as a new
        recording of the same class with the same map and host vehicle. The moving objects keep all their columns, also
        the `*_original` ones of a projected recording. Traffic light states, environmental conditions and the frame
        offsets of the projections are cut to the same timestamps; the cut shares their values with this recording.
        """

        def cut(per_nanos: dict) -> dict:
            return {n: v for n, v in per_nanos.items() if (start is None or n >= start) and (end is None or n <= end)}

        df = self._df
        if start is not None:
            df = df.filter(pl.col("total_nanos") >= start)
        if end is not None:
            df = df.filter(pl.col("total_nanos") <= end)
        return type(self)(
            # the shapely polygons are built again from the bounding boxes
            df.drop("polygon", strict=False),
            map=self.map,
            host_vehicle_idx=self.host_vehicle_idx,
            **self._per_timestamp_kwargs(cut),
        )

    def _per_timestamp_kwargs(self, transform: typing.Callable[[dict], dict]) -> dict[str, dict]:
        """
        The information of the recording that is keyed by `total_nanos`, with `transform` applied to each mapping, as
        keyword arguments of `__init__`: the frame offsets of the projections (their `proj_string` and default offset
        are kept), the traffic light states and the environmental conditions.
        """
        frame_offsets = {k: v for k, v in self.projections.items() if isinstance(k, int)}
        other = {k: v for k, v in self.projections.items() if not isinstance(k, int)}
        return dict(
            projections=other | transform(frame_offsets),
            traffic_light_states=transform(self.traffic_light_states),
            environmental_conditions=transform(self.environmental_conditions),
        )

    def _create_legend(self, ax):
        handles, labels = ax.get_legend_handles_labels()
        host_label = f"{self.host_vehicle_idx} - HV"

        def sort_key(item):
            label = item[1]
            if label == host_label:
                return (-1, -1)
            try:
                return (0, int(label))
            except ValueError:
                return (0, float("inf"))  # non-numeric labels go last

        items = sorted(zip(handles, labels), key=sort_key)
        handles, labels = zip(*items)
        ax.legend(handles, labels, loc="center left", bbox_to_anchor=(1, 0.5))
        return ax

    def plot(self, ax=None, legend=False, mvs_plt_type: str = "scatter") -> plt.Axes:
        "Generate a static plot of the recording using Matplotlib. Plots the map (if available), moving objects, and traffic light states."
        if ax is None:
            fig, ax = plt.subplots(1, 1)
            ax.set_aspect(1)
        if self.map:
            self.map.plot(ax)
        self.plot_mvs(ax=ax, mvs_plt_type=mvs_plt_type)
        self.plot_tl(ax=ax)
        if legend:
            ax = self._create_legend(ax)
        return ax

    def plot_mvs(self, ax=None, legend=False, mvs_plt_type: str = "scatter"):
        "Generate a static plot of the moving objects in the recording using Matplotlib."
        if ax is None:
            fig, ax = plt.subplots(1, 1)
            ax.set_aspect(1)
        plot_fn = {"scatter": ax.scatter, "plot": ax.plot}.get(mvs_plt_type)
        if plot_fn is None:
            raise ValueError("`mvs_plt_type` must be one of: 'scatter', 'plot'.")

        plot_df = self._df["idx", "x", "y"]
        base_kwargs = {"alpha": 0.5}
        for [idx], mv in plot_df.group_by("idx"):
            if idx == self.host_vehicle_idx:
                ax.plot(*mv["x", "y"], c="red", label=f"{idx} - HV")
                continue
            plot_fn(*mv["x", "y"], label=str(idx), **base_kwargs)

        if legend:
            ax = self._create_legend(ax)
        return ax

    def plot_tl(self, ax=None):
        "Generate a static plot of the traffic lights in the recording using Matplotlib."
        if ax is None:
            fig, ax = plt.subplots(1, 1)
            ax.set_aspect(1)
        tl_dict = {}
        for tl_states in self.traffic_light_states:
            for tl in self.traffic_light_states[tl_states]:
                if tl.id.value not in tl_dict.keys():
                    tl_dict[tl.id.value] = tl

        for tl in tl_dict:
            try:
                x = tl_dict[tl].base.position.x
                y = tl_dict[tl].base.position.y
                ax.plot(
                    x,
                    y,
                    marker="s",
                    label=f"Traffic Light {tl_dict[tl].id.value}",
                    c="blue",
                    alpha=0.7,
                    markersize=2,
                )
            except AttributeError as e:
                print(f"Warning: Skipping traffic light {tl.id.value} due to missing position data: {e}")
                continue
        return ax

    def plot_frame(self, frame: int, ax=None):
        "Generate a static plot of a specific frame in the recording using Matplotlib."
        ax = self.plot(ax=ax)
        self.plot_mv_frame(ax, frame=frame)
        return ax

    def plot_mv_frame(self, ax: plt.Axes, frame: int):
        polys = self._df.filter(pl.col("frame") == frame)["polygon"]
        for p in polys:
            ax.add_patch(PltPolygon(p.exterior.coords, fc="red"))

    def plot_altair(
        self,
        start_frame: int = 0,
        end_frame: int = -1,
        plot_map: bool = True,
        plot_map_polys: bool = True,
        metric_column: str | None = None,
        plot_wedges: bool = True,
        idx=None,
        height: float | None = None,
        width: float | None = None,
    ) -> alt.Chart:
        "Generate an interactive plot of the recording using Altair."
        if end_frame != -1:
            df = self._df.filter(pl.col("frame") < end_frame, pl.col("frame") >= start_frame)
        else:
            df = self._df.filter(pl.col("frame") >= start_frame)

        [frame_min], [frame_max] = df.select(
            pl.col("frame").min().alias("min"),
            pl.col("frame").max().alias("max"),
        )[0]
        slider = alt.binding_range(min=frame_min, max=frame_max, step=1, name="frame")
        op_var = alt.param(value=0, bind=slider)

        df = df.with_columns(
            pl.concat_str(
                pl.col("type").map_elements(lambda x: betterosi.MovingObject.Type(x).name, return_dtype=pl.String),
                pl.col("subtype").map_elements(
                    lambda x: betterosi.MovingObject.VehicleClassification.Type(x).name if x != -1 else None,
                    return_dtype=pl.String,
                ),
                separator="-",
                ignore_nulls=True,
            ).alias("type")
        )
        buffer = pl.col("length").max()
        xmin, xmax, ymin, ymax = df.select(
            (pl.col("x").min() - buffer).alias("xmin"),
            (pl.col("x").max() + buffer).alias("xmax"),
            (pl.col("y").min() - buffer).alias("ymin"),
            (pl.col("y").max() + buffer).alias("ymax"),
        ).row(0)
        pov_df = pl.DataFrame({"polygon": [shapely.Polygon([[xmax, ymax], [xmax, ymin], [xmin, ymin], [xmin, ymax]])]})
        pov_df = pov_df.select(geometry=st.from_shapely("polygon"))
        pov = alt.Chart({"values": pov_df.st.to_dicts()}).mark_geoshape(fillOpacity=0, filled=False, opacity=0)

        plots = [pov]
        if plot_map and self.map is not None:
            plots.append(self.map.plot_altair(recording=self, plot_polys=plot_map_polys))

        mv_dict = {"values": df["geometry", "idx", "frame", "type"].st.to_dicts()}
        plots.append(
            alt.Chart(mv_dict)
            .mark_geoshape()
            .encode(
                color=(
                    alt.when(alt.FieldEqualPredicate(equal=self.host_vehicle_idx or -1, field="properties.idx"))
                    .then(alt.value("red"))
                    .when(alt.FieldEqualPredicate(equal=-1 if idx is None else idx, field="properties.idx"))
                    .then(alt.value("red"))
                    .otherwise(alt.value("blue"))
                ),
                tooltip=["properties.idx:N", "properties.frame:N", "properties.type:O"],
            )
            .transform_filter(alt.FieldEqualPredicate(field="properties.frame", equal=op_var))
        )
        if plot_wedges:
            wedges_df = df["idx", "frame", "type", "x", "y", "yaw", "length"].with_columns(
                pl.col("yaw").degrees().alias("deg"),
                (pl.col("length") / 4).alias("size"),
            )
            plots.append(
                alt.Chart(wedges_df)
                .mark_point(shape="wedge", color="white", strokeWidth=2)
                .encode(
                    alt.Longitude("x:Q"),
                    alt.Latitude("y:Q"),
                    alt.Angle("deg").scale(domain=[180, -180], range=[-90, 270]),
                    alt.Size("size", legend=None),
                    tooltip=["idx:N", "frame:N", "type:O"],
                )
                .transform_filter(alt.FieldEqualPredicate(field="frame", equal=op_var))
            )

        view = (
            alt.layer(*plots)
            .properties(
                title="Map",
                **({"height": height} if height is not None else {}),
                **({"width": width} if width is not None else {}),
            )
            .project("identity", reflectY=True)
        )

        if metric_column is not None and idx is not None:
            metric = (
                df["idx", metric_column, "frame"]
                .filter(idx=idx)
                .plot.line(x="frame", y=metric_column, color=alt.value("red"))
                .properties(title=f"{metric_column} of object {idx}")
            )
            vertline = (
                alt.Chart()
                .mark_rule()
                .encode(
                    x=alt.datum(
                        op_var,
                        type="quantitative",
                        scale=alt.Scale(domain=[frame_min, frame_max]),
                    )
                )
            )
            view = view | (metric + vertline)
        return view.add_params(op_var)

    def create_mapsegments(self):
        if isinstance(self.map, MapOsiCenterline):
            self.mapsegment = MapOsiCenterlineSegmentation(self)
            self.mapsegment.init_intersections()
        elif isinstance(self.map, MapOdr):
            self.mapsegment = MapODRSegmentation(self)
            self.mapsegment.identify_segments()
