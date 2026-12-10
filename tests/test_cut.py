import betterosi
import numpy as np
import polars as pl

import omega_prime
from omega_prime.map import ProjectionOffset

from .recording_helpers import HEAVY, MODERATE, KwargsRecording, assert_same_pose_and_motion, load


def projected(rec: omega_prime.Recording) -> omega_prime.Recording:
    "`rec` with a frame offset per timestamp, projected; the projection of the example file alone is an identity."
    proj_string = rec.projections["proj_string"]
    nanos = sorted(rec.nanos2frame)
    rec.projections = {
        "proj_string": proj_string,
        None: ProjectionOffset(x=1.0, y=2.0, z=0.0, yaw=0.0),
        **{n: ProjectionOffset(x=100.0 + 5.0 * i, y=50.0, z=2.0, yaw=0.1 + 0.01 * i) for i, n in enumerate(nanos)},
    }
    return rec.apply_projections()


def middle(rec: omega_prime.Recording) -> tuple[int, int]:
    "Timestamps of the second and the third quarter of `rec`, as bounds of a cut."
    nanos = sorted(rec.nanos2frame)
    return nanos[len(nanos) // 4], nanos[3 * len(nanos) // 4]


def test_cut_keeps_the_projection(tmp_path):
    rec = projected(load(1, apply_proj=False))
    start, end = middle(rec)

    cut = rec.cut_to_timespan(start, end)

    kept = set(cut.nanos2frame)
    assert min(kept) == start and max(kept) == end
    assert cut.projections["proj_string"] == rec.projections["proj_string"]
    assert cut.projections[None] == rec.projections[None]
    assert {k for k in cut.projections if isinstance(k, int)} == kept
    expected = rec.df.filter(pl.col("total_nanos").is_between(start, end))
    for c in ["x", "x_original", "yaw_original", "vel_x_original", "acc_y_original"]:
        np.testing.assert_array_equal(cut.df.sort("total_nanos", "idx")[c], expected.sort("total_nanos", "idx")[c])

    # the export restores the originals with the frame offsets of the cut, a reload projects them again
    cut.to_mcap(tmp_path / "cut.mcap")
    reloaded = omega_prime.Recording.from_file(tmp_path / "cut.mcap", validate=False)
    assert_same_pose_and_motion(reloaded, cut)


def test_cut_keeps_the_information_per_timestamp():
    rec = load()
    nanos = sorted(rec.nanos2frame)
    rec.set_environmental_conditions(MODERATE)
    rec.set_environmental_conditions(HEAVY, nanos=nanos[len(nanos) // 2 :])
    red = [betterosi.TrafficLight(id=betterosi.Identifier(value=1))]
    rec.traffic_light_states = {n: red for n in nanos}
    start, end = middle(rec)

    cut = rec.cut_to_timespan(start, end)

    kept = set(cut.nanos2frame)
    assert set(cut.environmental_conditions) == kept
    assert set(cut.traffic_light_states) == kept
    assert cut.environmental_conditions[start] == MODERATE
    assert cut.environmental_conditions[end] == HEAVY


def test_cut_without_bounds_keeps_everything():
    rec = load()

    cut = rec.cut_to_timespan()

    assert cut.nanos2frame == rec.nanos2frame
    assert cut.df.height == rec.df.height


def test_cut_of_a_subclass_is_the_subclass():
    base = load()
    sub = KwargsRecording(base.df.drop("polygon"), map=base.map, host_vehicle_idx=base.host_vehicle_idx)

    cut = sub.cut_to_timespan(*middle(sub))

    assert type(cut) is KwargsRecording
    assert cut.map is sub.map
