"Recordings and environmental conditions shared by the tests of `Recording`."

import json
from pathlib import Path

import betterosi
import numpy as np

import omega_prime

p = Path(__file__).parent.parent / "example_files/"
with open(p / "mapping.json") as f:
    mapping = json.load(f)

EC = betterosi.EnvironmentalConditions
Precipitation = betterosi.EnvironmentalConditions.Precipitation
Fog = betterosi.EnvironmentalConditions.Fog

MODERATE = EC(precipitation=Precipitation.MODERATE, fog=Fog.GOOD_VISIBILITY, temperature=283.15)
HEAVY = EC(
    precipitation=Precipitation.HEAVY,
    fog=Fog.MIST,
    wind=betterosi.EnvironmentalConditions.Wind(origin_direction=1.5, speed=0.0),
)


def load(i: int = 3, **kwargs) -> omega_prime.Recording:
    return omega_prime.Recording.from_file(p / mapping[i][0], p / mapping[i][1], validate=False, **kwargs)


def set_time_varying(rec: omega_prime.Recording) -> list[int]:
    "Set MODERATE on the first half and HEAVY on the second half of the recording. Returns the sorted timestamps."
    nanos = sorted(rec.nanos2frame)
    rec.set_environmental_conditions(MODERATE)
    rec.set_environmental_conditions(HEAVY, nanos=nanos[len(nanos) // 2 :])
    return nanos


class KwargsRecording(omega_prime.Recording):
    "Subclass that passes the per-timestamp information on through `**kwargs`, like ase-engine's `RecordingOmega`."

    def __init__(self, df, map=None, projections=None, host_vehicle_idx=None, validate=False, **kwargs):
        super().__init__(
            df, map=map, projections=projections, host_vehicle_idx=host_vehicle_idx, validate=validate, **kwargs
        )


def assert_same_pose_and_motion(actual, expected, atol=1e-6):
    "Position, yaw (as angle), velocity and acceleration in the x/y plane of both recordings are equal."
    actual, expected = actual.df.sort(["total_nanos", "idx"]), expected.df.sort(["total_nanos", "idx"])
    assert actual.height == expected.height
    for c in ["x", "y", "z", "vel_x", "vel_y", "acc_x", "acc_y"]:
        np.testing.assert_allclose(actual[c].to_numpy(), expected[c].to_numpy(), atol=atol, err_msg=c)
    yaw_diff = (actual["yaw"].to_numpy() - expected["yaw"].to_numpy() + np.pi) % (2 * np.pi) - np.pi
    np.testing.assert_allclose(yaw_diff, 0, atol=atol, err_msg="yaw")
