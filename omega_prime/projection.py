"""Projection metadata of a recording and the transformation of moving objects into the map frame.

Projection metadata is a dictionary
`{"proj_string": str | None, None: ProjectionOffset | None, int: ProjectionOffset | None}`: the source CRS, the
default offset and the offsets of single frames (keyed by `total_nanos`). `Recording` uses these functions; they
work without a `Recording` or a map.
"""

import json
import typing
from warnings import warn

import numpy as np
import polars as pl
import pyproj

from .map import ProjectionOffset

# Columns that hold directions in the x/y plane; they are rotated together with the positions.
DIRECTIONAL_COLUMNS = ("yaw", "vel_x", "vel_y", "acc_x", "acc_y")
# Columns that keep the values from before a projection, mapped to their base column.
ORIGINAL_COLUMNS = {f"{base}_original": base for base in ("x", "y", "z", *DIRECTIONAL_COLUMNS)}
# Per-row frame offset, joined in and dropped again by `project_moving_objects`.
_OFFSET_COLUMNS = ("offset_x", "offset_y", "offset_z", "offset_yaw")


def offset_components(offset: ProjectionOffset | None) -> tuple[float, float, float, float]:
    "Components (x, y, z, yaw) of an offset; zeros without one."
    if offset is None:
        return 0.0, 0.0, 0.0, 0.0
    return offset.x, offset.y, offset.z, offset.yaw


def encode_projections(projections: dict[typing.Any, typing.Any]) -> bytes:
    "Encode projection metadata as JSON bytes; empty bytes without metadata."
    if not projections:
        return b""

    def _serialize_offset(offset: ProjectionOffset | None):
        if offset is None:
            return None
        return {"x": offset.x, "y": offset.y, "z": offset.z, "yaw": offset.yaw}

    payload = {
        "proj_string": projections.get("proj_string"),
        "offsets": [
            {"total_nanos": ts, "offset": _serialize_offset(offset)}
            for ts, offset in projections.items()
            if ts != "proj_string"
        ],
    }
    return json.dumps(payload).encode()


def decode_projections(raw: bytes | str | None) -> dict[typing.Any, typing.Any]:
    "Decode projection metadata from JSON bytes or a string; an empty dictionary without metadata."
    if raw in (None, b"", ""):
        return {}
    if isinstance(raw, bytes):
        raw = raw.decode()
    payload = json.loads(raw)
    result: dict[typing.Any, typing.Any] = {"proj_string": payload.get("proj_string")}
    for entry in payload.get("offsets", []):
        offset_data = entry.get("offset")
        offset = ProjectionOffset(**offset_data) if offset_data is not None else None
        ts = entry.get("total_nanos")
        key = None if ts is None else int(ts)
        result[key] = offset
    return result


def validate_projections(projections: dict[typing.Any, typing.Any] | None) -> dict[typing.Any, typing.Any]:
    "Check the types of projection metadata and return a copy; an empty dictionary for `None`."
    if projections is None:
        return {}
    if not isinstance(projections, dict):
        raise TypeError("`projections` must be a dictionary.")

    validated: dict[typing.Any, typing.Any] = {}
    if "proj_string" in projections:
        validated["proj_string"] = projections["proj_string"]

    for key, value in projections.items():
        if key == "proj_string":
            continue
        if key is not None and not isinstance(key, int):
            raise TypeError("Projection keys must be integers, `None`, or `proj_string`.")
        if value is not None and not isinstance(value, ProjectionOffset):
            raise TypeError("Projection values must be `ProjectionOffset` or `None`.")
        validated[key] = value

    return validated


def offset_for_timestamp(projections: dict[typing.Any, typing.Any], total_nanos: int) -> ProjectionOffset | None:
    "Offset of a frame: its own entry (also an explicit `None`), otherwise the default entry `None`, otherwise none."
    if total_nanos in projections:
        return projections[total_nanos]
    return projections.get(None)


def _offsets_table(projections: dict[typing.Any, typing.Any], total_nanos: pl.Series) -> pl.DataFrame:
    """
    One row per unique timestamp with its offset (`offset_x`, `offset_y`, `offset_z`, `offset_yaw`, zeros without
    one) and `has_offset`.
    """
    nanos = total_nanos.unique()
    offsets = [offset_for_timestamp(projections, ts) for ts in nanos.to_list()]
    components = np.array([offset_components(offset) for offset in offsets], dtype=np.float64).reshape(-1, 4)
    return pl.DataFrame(
        [
            nanos,
            *(pl.Series(name, components[:, i], dtype=pl.Float64) for i, name in enumerate(_OFFSET_COLUMNS)),
            pl.Series("has_offset", [offset is not None for offset in offsets], dtype=pl.Boolean),
        ]
    )


def wrap_angle(angle):
    "Wrap angles (radians) to [-pi, pi)."
    return (angle + np.pi) % (2 * np.pi) - np.pi


def _rotate(x, y, cos, sin):
    "Rotate the vectors (x, y) by the angle with the given cosine and sine."
    return x * cos - y * sin, x * sin + y * cos


def project_moving_objects(
    df: pl.DataFrame,
    projections: dict[typing.Any, typing.Any],
    source_crs: pyproj.CRS,
    target_crs: pyproj.CRS,
    map_offset: ProjectionOffset | None,
) -> pl.DataFrame:
    """
    Transform moving objects from their recording frame into the local frame of a map.

    Chain: recording frame -> source CRS (frame offset from `projections`) -> target CRS -> map frame (map offset).
    Writes `x`, `y`, `z`, `yaw`, `vel_x`/`vel_y` and `acc_x`/`acc_y` and keeps the values from before the first
    projection in the `*_original` columns; it always computes from these, so a repeated call does not project twice.
    Directions are rotated by the frame offset yaw, the map offset yaw and the grid convergence between both CRS;
    velocities and accelerations are rotated, not scaled. Nulls stay null; a vector with a missing component and the
    directions of a row without a position are null. Warns if some rows get a frame offset and others none.
    """
    df = df.with_columns(pl.col(base).alias(orig) for orig, base in ORIGINAL_COLUMNS.items() if orig not in df.columns)
    df = df.join(_offsets_table(projections, df["total_nanos"]), on="total_nanos", how="left")
    n_without = df["has_offset"].not_().sum()
    if 0 < n_without < df.height:
        # Rows without an offset are treated as coordinates in the source CRS, which is almost never intended in a
        # recording whose other rows carry one.
        warn(
            f"{n_without} of {df.height} rows have no projection offset while other rows have one; "
            "they are projected without offset."
        )

    transformer = pyproj.Transformer.from_crs(source_crs, target_crs)
    m_ox, m_oy, m_oz, m_oyaw = offset_components(map_offset)

    offset_x = df["offset_x"].to_numpy()
    offset_y = df["offset_y"].to_numpy()
    offset_yaw = df["offset_yaw"].to_numpy()

    def to_map_local(x, y):
        "Recording frame -> source CRS (frame offset) -> target CRS -> map local (map offset)."
        x_src, y_src = _rotate(x, y, np.cos(offset_yaw), np.sin(offset_yaw))
        x_tgt, y_tgt = transformer.transform(x_src + offset_x, y_src + offset_y)
        return _rotate(np.asarray(x_tgt) - m_ox, np.asarray(y_tgt) - m_oy, np.cos(m_oyaw), -np.sin(m_oyaw))

    # Nulls become NaN in numpy; `fill_nan(None)` below turns them back into nulls.
    x = df["x_original"].to_numpy()
    y = df["y_original"].to_numpy()
    yaw = df["yaw_original"].to_numpy()
    x_new, y_new = to_map_local(x, y)

    # Directions change with the frame offset yaw, the map offset yaw and the grid convergence between the source
    # and the target CRS (e.g. UTM vs. a local transverse Mercator). Push a point one step along the local x axis
    # through the same chain; the direction between both projected points is the rotation of the frame at this
    # position. It does not depend on yaw, so rows without a valid yaw still get their vel/acc rotated. Projections
    # used for maps are conformal, so one rotation holds for all directions.
    probe_m = 1.0
    x_ahead, y_ahead = to_map_local(x + probe_m, y)
    rotation = np.arctan2(y_ahead - y_new, x_ahead - x_new)
    cos_r, sin_r = np.cos(rotation), np.sin(rotation)

    new_values = {"x": x_new, "y": y_new, "yaw": wrap_angle(yaw + rotation)}
    for vector in ("vel", "acc"):
        vx, vy = df[f"{vector}_x_original"].to_numpy(), df[f"{vector}_y_original"].to_numpy()
        new_values[f"{vector}_x"], new_values[f"{vector}_y"] = _rotate(vx, vy, cos_r, sin_r)

    return df.with_columns(
        (pl.col("z_original") + pl.col("offset_z") - m_oz).alias("z"),
        *(pl.Series(name=c, values=v, dtype=pl.Float64).fill_nan(None) for c, v in new_values.items()),
    ).drop(*_OFFSET_COLUMNS, "has_offset")
