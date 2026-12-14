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

# Columns that hold directions in the x/y plane; they are transformed together with the positions.
DIRECTIONAL_COLUMNS = ("yaw", "vel_x", "vel_y", "acc_x", "acc_y")
# Columns that keep the values from before a projection, mapped to their base column.
ORIGINAL_COLUMNS = {f"{base}_original": base for base in ("x", "y", "z", *DIRECTIONAL_COLUMNS)}
# Step [m] of the probe points that give the local derivative (Jacobian) of a projection.
_PROBE_M = 1.0
# Largest angle by which a transformation may turn directions away from a pure rotation without a warning. Above it,
# the bounding boxes (rectangles along the yaw) no longer match the projected shape of the objects.
_ANGLE_DISTORTION_WARN = np.radians(1.0)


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


class RowOffsets(typing.NamedTuple):
    "Frame offset of each row (zeros for rows without one) and whether the row has one."

    x: np.ndarray
    y: np.ndarray
    z: np.ndarray
    yaw: np.ndarray
    present: np.ndarray


def row_offsets(projections: dict[typing.Any, typing.Any], total_nanos: pl.Series) -> RowOffsets:
    "Frame offset of each row of `total_nanos`, chosen by `offset_for_timestamp`."
    nanos = total_nanos.unique()
    offsets = [offset_for_timestamp(projections, ts) for ts in nanos.to_list()]
    components = np.array([offset_components(offset) for offset in offsets], dtype=np.float64).reshape(-1, 4)
    table = pl.DataFrame(
        [
            nanos,
            *(pl.Series(name, components[:, i], dtype=pl.Float64) for i, name in enumerate(("x", "y", "z", "yaw"))),
            pl.Series("present", [offset is not None for offset in offsets], dtype=pl.Boolean),
        ]
    )
    rows = total_nanos.to_frame().join(table, on=total_nanos.name, how="left", maintain_order="left")
    return RowOffsets(*(rows[name].to_numpy() for name in RowOffsets._fields))


def wrap_angle(angle):
    "Wrap angles (radians) to [-pi, pi)."
    return (angle + np.pi) % (2 * np.pi) - np.pi


def rotate(x, y, angle):
    "The vectors (x, y) rotated by `angle` (radians)."
    cos, sin = np.cos(angle), np.sin(angle)
    return x * cos - y * sin, x * sin + y * cos


def frame_to_source(x, y, offsets: RowOffsets):
    "Positions in the recording frame -> source CRS: rotated by the frame offset yaw, then shifted by the offset."
    x_src, y_src = rotate(x, y, offsets.yaw)
    return x_src + offsets.x, y_src + offsets.y


def ensure_originals(df: pl.DataFrame) -> pl.DataFrame:
    """
    `df` with all `*_original` columns: created from the current values if there are none, kept if all exist.
    Raises if only some exist: the values from before the projection would be incomplete.
    """
    missing = [c for c in ORIGINAL_COLUMNS if c not in df.columns]
    if len(missing) == len(ORIGINAL_COLUMNS):
        return df.with_columns(pl.col(base).alias(orig) for orig, base in ORIGINAL_COLUMNS.items())
    if missing:
        raise ValueError(f"Incomplete original columns, missing {missing}; all or none of them must exist.")
    return df


def restore_originals(df: pl.DataFrame) -> pl.DataFrame:
    "`df` with `x`, `y`, `z`, `yaw`, `vel_*`, `acc_*` set back to their `*_original` values; unchanged without them."
    if ORIGINAL_COLUMNS.keys().isdisjoint(df.columns):
        return df
    return df.with_columns(pl.col(orig).alias(base) for orig, base in ORIGINAL_COLUMNS.items())


def _check_derivative(a, b, c, d, source_crs: pyproj.CRS, target_crs: pyproj.CRS):
    """
    Check the local derivative `[[a, b], [c, d]]` at the rows with a position. Raise if it mirrors (usually a CRS with
    northing first on one side): the projected positions are wrong then, too. Warn if it turns directions by more than
    `_ANGLE_DISTORTION_WARN` away from a pure rotation, i.e. if the transformation does not preserve angles.
    """
    # Split the derivative into a scaled rotation (length s) and a scaled reflection (length q). Directions deviate from
    # the rotation by at most arcsin(q / s); q >= s means a negative or zero determinant.
    s = np.hypot(a + d, c - b) / 2
    q = np.hypot(a - d, b + c) / 2
    valid = np.isfinite(s) & np.isfinite(q)
    s, q = s[valid], q[valid]
    transformation = f"The transformation from {source_crs.to_string()!r} to {target_crs.to_string()!r}"
    if np.any(q >= s):
        raise ValueError(
            f"{transformation} mirrors or collapses the coordinates. Check the axis order of both CRS "
            "(e.g. EPSG codes with northing first)."
        )
    if s.size:
        distortion = np.arcsin(np.max(q / s))
        if distortion > _ANGLE_DISTORTION_WARN:
            warn(
                f"{transformation} does not preserve angles: it turns directions by up to "
                f"{np.degrees(distortion):.2g} deg against a pure rotation. yaw, velocities and accelerations follow "
                "the projected positions, but the bounding boxes stay rectangles and speeds are not scaled."
            )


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
    projection in the `*_original` columns (see `ensure_originals`); it always computes from these, so a repeated call
    does not project twice. Directions go through the local derivative (Jacobian) of the same chain, so they follow
    the projected positions: for a transformation that preserves angles (e.g. UTM to a local transverse Mercator) this
    is a rotation by the frame offset yaw, the map offset yaw and the grid convergence between both CRS. Velocities
    and accelerations keep their length (turned, not scaled). Warns if the transformation turns directions by more than
    1 deg away from a pure rotation (e.g. Mercator to an equirectangular projection), and raises a `ValueError` before
    anything is written if it mirrors the coordinates (axis order). Nulls stay null; a vector with a missing component
    and the directions of a row without a position are null. Warns if some rows get a frame offset and others none.
    """
    df = ensure_originals(df)
    offsets = row_offsets(projections, df["total_nanos"])
    n_without = int((~offsets.present).sum())
    if 0 < n_without < df.height:
        # Rows without an offset are treated as coordinates in the source CRS, which is almost never intended in a
        # recording whose other rows carry one.
        warn(
            f"{n_without} of {df.height} rows have no projection offset while other rows have one; "
            "they are projected without offset."
        )

    transformer = pyproj.Transformer.from_crs(source_crs, target_crs)
    m_ox, m_oy, m_oz, m_oyaw = offset_components(map_offset)

    def to_map_local(x, y):
        "Recording frame -> source CRS (frame offset) -> target CRS -> map local (map offset)."
        x_tgt, y_tgt = transformer.transform(*frame_to_source(x, y, offsets))
        return rotate(np.asarray(x_tgt) - m_ox, np.asarray(y_tgt) - m_oy, -m_oyaw)

    # Nulls become NaN in numpy; `fill_nan(None)` below turns them back into nulls.
    x = df["x_original"].to_numpy()
    y = df["y_original"].to_numpy()
    yaw = df["yaw_original"].to_numpy()
    x_new, y_new = to_map_local(x, y)

    # Directions change with the frame offset yaw, the map offset yaw and the grid convergence between the source
    # and the target CRS (e.g. UTM vs. a local transverse Mercator). Push points one step along the local x and y axes
    # through the same chain: their images (a, c) and (b, d) give the local derivative, which maps every direction
    # exactly like the positions around it, also where the transformation does not preserve angles. It does not
    # depend on yaw, so rows without a valid yaw still get their vel/acc transformed.
    x_east, y_east = to_map_local(x + _PROBE_M, y)
    x_north, y_north = to_map_local(x, y + _PROBE_M)
    a, c = x_east - x_new, y_east - y_new
    b, d = x_north - x_new, y_north - y_new
    _check_derivative(a, b, c, d, source_crs, target_crs)

    def map_direction(vx, vy):
        "Vectors through the local derivative, with their length kept. Zero vectors stay zero, NaN stays NaN."
        jx, jy = a * vx + b * vy, c * vx + d * vy
        length, mapped_length = np.hypot(vx, vy), np.hypot(jx, jy)
        scale = np.divide(length, mapped_length, out=np.zeros_like(length), where=mapped_length > 0)
        return jx * scale, jy * scale

    yaw_x, yaw_y = map_direction(np.cos(yaw), np.sin(yaw))
    new_values = {
        "x": x_new,
        "y": y_new,
        "z": df["z_original"].to_numpy() + offsets.z - m_oz,
        "yaw": wrap_angle(np.arctan2(yaw_y, yaw_x)),
    }
    for vector in ("vel", "acc"):
        vx, vy = df[f"{vector}_x_original"].to_numpy(), df[f"{vector}_y_original"].to_numpy()
        new_values[f"{vector}_x"], new_values[f"{vector}_y"] = map_direction(vx, vy)

    return df.with_columns(pl.Series(name=c, values=v, dtype=pl.Float64).fill_nan(None) for c, v in new_values.items())
