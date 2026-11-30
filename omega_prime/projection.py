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
# Relative change of lengths by a projection that is accepted without a warning. Dimensions and speeds are not scaled,
# so above it they no longer match the projected positions. UTM, Gauss-Krueger or LAEA stay below it within their area.
_LENGTH_DISTORTION_WARN = 0.01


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


def originals_to_source(df: pl.DataFrame, offsets: RowOffsets) -> pl.DataFrame:
    """
    `df` with its `*_original` columns (see `has_originals`) in the source CRS instead of the recording frame:
    positions by `frame_to_source`, z shifted, yaw and the motion vectors rotated by the frame offset yaw of each row.
    `source_to_originals` is the inverse.
    """
    x, y = frame_to_source(_original(df, "x"), _original(df, "y"), offsets)
    return _with_originals(
        df,
        x=x,
        y=y,
        z=_original(df, "z") + offsets.z,
        yaw=_original(df, "yaw") + offsets.yaw,
        **_rotated_motion(df, offsets.yaw),
    )


def source_to_originals(df: pl.DataFrame, offsets: RowOffsets) -> pl.DataFrame:
    "Inverse of `originals_to_source`: the `*_original` columns of `df` from the source CRS back in the recording frame."
    x, y = rotate(_original(df, "x") - offsets.x, _original(df, "y") - offsets.y, -offsets.yaw)
    return _with_originals(
        df,
        x=x,
        y=y,
        z=_original(df, "z") - offsets.z,
        yaw=wrap_angle(_original(df, "yaw") - offsets.yaw),
        **_rotated_motion(df, -offsets.yaw),
    )


def _original(df: pl.DataFrame, base: str) -> np.ndarray:
    return df[f"{base}_original"].to_numpy()


def _rotated_motion(df: pl.DataFrame, angle) -> dict[str, np.ndarray]:
    "The original velocity and acceleration vectors of `df`, rotated by `angle`."
    vel_x, vel_y = rotate(_original(df, "vel_x"), _original(df, "vel_y"), angle)
    acc_x, acc_y = rotate(_original(df, "acc_x"), _original(df, "acc_y"), angle)
    return {"vel_x": vel_x, "vel_y": vel_y, "acc_x": acc_x, "acc_y": acc_y}


def _with_originals(df: pl.DataFrame, **values: np.ndarray) -> pl.DataFrame:
    return df.with_columns(pl.Series(f"{base}_original", value) for base, value in values.items())


def has_originals(df: pl.DataFrame) -> bool:
    """
    Whether `df` has the `*_original` columns. Raises if only some exist: the values from before the projection would
    be incomplete.
    """
    missing = [c for c in ORIGINAL_COLUMNS if c not in df.columns]
    if 0 < len(missing) < len(ORIGINAL_COLUMNS):
        raise ValueError(f"Incomplete original columns, missing {missing}; all or none of them must exist.")
    return not missing


def ensure_originals(df: pl.DataFrame) -> pl.DataFrame:
    "`df` with all `*_original` columns: created from the current values if there are none (see `has_originals`)."
    if has_originals(df):
        return df
    return df.with_columns(pl.col(base).alias(orig) for orig, base in ORIGINAL_COLUMNS.items())


def restore_originals(df: pl.DataFrame) -> pl.DataFrame:
    "`df` with `x`, `y`, `z`, `yaw`, `vel_*`, `acc_*` set back to their `*_original` values; unchanged without them."
    if not has_originals(df):
        return df
    return df.with_columns(pl.col(orig).alias(base) for orig, base in ORIGINAL_COLUMNS.items())


def _degrees_per_metre(crs: pyproj.CRS, latitude: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    "Degrees of longitude and latitude that correspond to 1 m east and 1 m north on the ellipsoid of `crs`."
    geod, zero, one = crs.get_geod(), np.zeros_like(latitude), np.ones_like(latitude)
    east, _, _ = geod.fwd(zero, latitude, 90 * one, one)
    _, north, _ = geod.fwd(zero, latitude, zero, one)
    return east, north - latitude


def _require_metric_frames(source_crs: pyproj.CRS, target_crs: pyproj.CRS, offsets: RowOffsets):
    "Raise for coordinates in degrees where lengths and angles must be metric: in the map and for a rotated frame."
    if target_crs.is_geographic:
        raise ValueError(
            f"The map projection {target_crs.to_string()!r} is in degrees; the dimensions of the objects and all "
            "computations on the map are metric. Use a map with a projected CRS (e.g. UTM)."
        )
    if source_crs.is_geographic and np.any(offsets.yaw != 0):
        raise ValueError(
            f"A projection offset with a yaw cannot be applied to coordinates in degrees ({source_crs.to_string()!r})."
        )


def _check_derivative(a, b, c, d, source_crs: pyproj.CRS, target_crs: pyproj.CRS):
    """
    Check the local derivative `[[a, b], [c, d]]` at the rows with a position. Raise if it mirrors (usually a CRS with
    northing first on one side): the projected positions are wrong then, too. Warn if it changes lengths by more than
    `_LENGTH_DISTORTION_WARN` in any direction; this includes every transformation that visibly distorts angles.
    """
    # Split the derivative into a scaled rotation (length s) and a scaled reflection (length q). Lengths are scaled by
    # s - q to s + q, depending on the direction, and directions deviate from the rotation by at most arcsin(q / s);
    # q >= s means a negative or zero determinant.
    s = np.hypot(a + d, c - b) / 2
    q = np.hypot(a - d, b + c) / 2
    valid = np.isfinite(s) & np.isfinite(q)
    s, q = s[valid], q[valid]
    if not s.size:
        return
    transformation = f"The transformation from {source_crs.to_string()!r} to {target_crs.to_string()!r}"
    if np.any(q >= s):
        raise ValueError(
            f"{transformation} mirrors or collapses the coordinates. Check the axis order of both CRS: x must be the "
            "easting or longitude (e.g. not EPSG:4326, which has the latitude first, but OGC:CRS84)."
        )
    shortest, longest = np.min(s - q), np.max(s + q)
    if shortest < 1 - _LENGTH_DISTORTION_WARN or longest > 1 + _LENGTH_DISTORTION_WARN:
        warn(
            f"{transformation} scales lengths by {shortest:.3g} to {longest:.3g} and turns directions by up to "
            f"{np.degrees(np.arcsin(np.max(q / s))):.2g} deg against a pure rotation. Directions follow the projected "
            "positions, but dimensions, speeds and accelerations are not scaled and do not match them."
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
    does not project twice.

    Directions go through the local derivative (Jacobian) of the same chain, so they follow the projected positions: for
    a transformation that preserves angles (e.g. UTM to a local transverse Mercator) this is a rotation by the frame
    offset yaw, the map offset yaw and the grid convergence between both CRS. Velocities and accelerations are turned,
    not scaled.

    `x`, `y` and the frame offset are in units of the source CRS. For a geographic CRS (e.g. `+proj=longlat`) they are
    longitude and latitude in degrees, not metres around an offset in degrees; yaw, velocities, accelerations and
    dimensions are metric, with x pointing east and y north.

    Nulls stay null; a vector with a missing component and the directions of a row without a position are null.

    Raises a `ValueError` before anything is written if the transformation mirrors the coordinates (axis order). If the
    two CRS differ, it also raises for a geographic target CRS and for a frame offset with a yaw on a geographic source
    CRS. Warns if the transformation changes lengths by more than 1 % (e.g. to or from Web Mercator), or if some rows get
    a frame offset and others none.
    """
    df = ensure_originals(df)
    offsets = row_offsets(projections, df["total_nanos"])
    # With the same CRS on both sides only the offsets are applied, and the unit of the CRS does not matter.
    converts = source_crs != target_crs
    if converts:
        _require_metric_frames(source_crs, target_crs, offsets)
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
    # and the target CRS (e.g. UTM vs. a local transverse Mercator). Push points one metre along the local x and y axes
    # through the same chain: their images (a, c) and (b, d) give the local derivative, which maps every direction
    # exactly like the positions around it, also where the transformation does not preserve angles. It does not
    # depend on yaw, so rows without a valid yaw still get their vel/acc transformed.
    step_x, step_y = 1.0, 1.0
    if converts and source_crs.is_geographic:
        step_x, step_y = _degrees_per_metre(source_crs, y + offsets.y)
    x_east, y_east = to_map_local(x + step_x, y)
    x_north, y_north = to_map_local(x, y + step_y)
    a, c = x_east - x_new, y_east - y_new
    b, d = x_north - x_new, y_north - y_new
    _check_derivative(a, b, c, d, source_crs, target_crs)

    def map_angle(angle):
        "Directions (radians) through the local derivative."
        cos, sin = np.cos(angle), np.sin(angle)
        return np.arctan2(c * cos + d * sin, a * cos + b * sin)

    new_values = {
        "x": x_new,
        "y": y_new,
        "z": df["z_original"].to_numpy() + offsets.z - m_oz,
        "yaw": wrap_angle(map_angle(yaw)),
    }
    for vector in ("vel", "acc"):
        vx, vy = df[f"{vector}_x_original"].to_numpy(), df[f"{vector}_y_original"].to_numpy()
        length, angle = np.hypot(vx, vy), map_angle(np.arctan2(vy, vx))
        new_values[f"{vector}_x"], new_values[f"{vector}_y"] = length * np.cos(angle), length * np.sin(angle)

    return df.with_columns(pl.Series(name=c, values=v, dtype=pl.Float64).fill_nan(None) for c, v in new_values.items())
