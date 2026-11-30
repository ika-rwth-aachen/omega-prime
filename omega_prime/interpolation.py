"""Resampling of the moving objects of a recording and of its per-timestamp information.

`Recording.interpolate` uses these functions; they work on plain frames and dictionaries keyed by `total_nanos`.
"""

import copy
import typing

import numpy as np
import polars as pl

from .projection import ORIGINAL_COLUMNS, wrap_angle
from .schemas import polars_schema

T = typing.TypeVar("T")

# Columns interpolated linearly, as angles (unwrapped, interpolated, wrapped to [-pi, pi)) and taken from the nearest
# sample in time. The `*_original` columns of a projected recording are interpolated like their base columns.
LINEAR_COLUMNS = ("x", "y", "z", "vel_x", "vel_y", "vel_z", "acc_x", "acc_y", "acc_z", "length", "width", "height")
ANGLE_COLUMNS = ("roll", "pitch", "yaw")
NEAREST_COLUMNS = ("type", "subtype", "role")


def nearest(candidates: np.ndarray, targets: np.ndarray) -> np.ndarray:
    "For each target the index of the nearest of the sorted `candidates`, the earlier one on a tie."
    after = np.clip(np.searchsorted(candidates, targets), 0, len(candidates) - 1)
    before = np.maximum(after - 1, 0)
    return np.where(targets - candidates[before] <= candidates[after] - targets, before, after)


def default_nanos(df: pl.DataFrame, hz: float | None = None) -> np.ndarray:
    """
    New timestamps for the whole time span of `df`: `hz` per second from the first timestamp, otherwise as many evenly
    spaced timestamps as the frame numbers span (number of frames minus one).
    """
    nanos_min, nanos_max, frame_min, frame_max = df.select(
        nanos_min=pl.col("total_nanos").min(),
        nanos_max=pl.col("total_nanos").max(),
        frame_min=pl.col("frame").min(),
        frame_max=pl.col("frame").max(),
    ).row(0)
    if hz is None:
        return np.linspace(nanos_min, nanos_max, frame_max - frame_min, dtype=int)
    return np.arange(start=nanos_min, stop=nanos_max + 1, step=1e9 / hz, dtype=int)


def interpolate_tracks(df: pl.DataFrame, new_nanos: np.ndarray) -> pl.DataFrame:
    """
    The moving objects of `df` at `new_nanos`, each track only within its own time span. The `*_original` columns are
    interpolated as given, so they have to be in a frame that does not change between timestamps (`originals_to_source`).
    """
    columns = [*LINEAR_COLUMNS, *ANGLE_COLUMNS, *(c for c in ORIGINAL_COLUMNS if c in df.columns)]
    new_dfs = []
    for [idx], track_df in df.group_by("idx"):
        nanos = track_df["total_nanos"].to_numpy()
        track_new_nanos = new_nanos[(nanos.min() <= new_nanos) & (new_nanos <= nanos.max())]
        track_data = {}
        for c in columns:
            if c.removesuffix("_original") in ANGLE_COLUMNS:
                track_data[c] = wrap_angle(np.interp(track_new_nanos, nanos, np.unwrap(track_df[c])))
            else:
                track_data[c] = np.interp(track_new_nanos, nanos, track_df[c])
        nearest_idxs = nearest(nanos, track_new_nanos)
        for c in NEAREST_COLUMNS:
            track_data[c] = track_df[c].to_numpy()[nearest_idxs]
        track_data["idx"] = pl.Series(np.full_like(track_new_nanos, idx), dtype=polars_schema["idx"])
        track_data["total_nanos"] = pl.Series(track_new_nanos, dtype=polars_schema["total_nanos"])
        new_dfs.append(pl.DataFrame(track_data))
    return pl.concat(new_dfs, how="vertical")


def carry_over(
    old_nanos: np.ndarray, new_nanos: np.ndarray, crop: bool
) -> typing.Callable[[dict[int, T]], dict[int, T]]:
    """
    Function that moves per-timestamp information (a dictionary keyed by timestamps of the sorted `old_nanos`) to the
    sorted `new_nanos`.

    Each new timestamp takes the information of its nearest old timestamp. When downsampling, old timestamps between two
    new ones are not the nearest of any new timestamp; their information is kept on the nearest new timestamp, if this
    has none yet. This applies to the old timestamps within the range of `new_nanos` if `crop`, otherwise to all.
    Values that land on several new timestamps (upsampling) are copied, so that these do not share them.
    """
    if len(new_nanos) == 0:
        return lambda per_nanos: {}
    new2old = dict(zip(new_nanos.tolist(), old_nanos[nearest(old_nanos, new_nanos)].tolist()))
    used_nanos = set(new2old.values())
    keep_min, keep_max = (new_nanos[0], new_nanos[-1]) if crop else (old_nanos[0], old_nanos[-1])

    def move(per_nanos: dict[int, T]) -> dict[int, T]:
        pairs = [(new, old) for new, old in new2old.items() if old in per_nanos]
        skipped = np.array([k for k in per_nanos if k not in used_nanos and keep_min <= k <= keep_max], dtype=np.int64)
        if len(skipped) > 0:
            taken = {new for new, _ in pairs}
            new = new_nanos[nearest(new_nanos, skipped)]
            for i in np.argsort(np.abs(new - skipped), kind="stable"):
                if int(new[i]) not in taken:
                    taken.add(int(new[i]))
                    pairs.append((int(new[i]), int(skipped[i])))
        result, used = {}, set()
        for new, old in pairs:
            result[new] = copy.deepcopy(per_nanos[old]) if old in used else per_nanos[old]
            used.add(old)
        return result

    return move
