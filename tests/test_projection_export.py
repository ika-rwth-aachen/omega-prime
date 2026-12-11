import math
import warnings

import betterosi
import polars as pl
import pyproj
import pytest
from typer.testing import CliRunner

from omega_prime import MapOdr, Recording
from omega_prime.cli import app
from omega_prime.map import ProjectionOffset
from omega_prime.projection import offset_for_timestamp, project_moving_objects, wrap_angle


SOURCE_PROJECTION = "+proj=utm +zone=32 +datum=WGS84 +units=m +no_defs"
TARGET_PROJECTION = "+proj=tmerc +lat_0=50 +lon_0=6 +k=1 +x_0=0 +y_0=0 +datum=WGS84 +units=m +no_defs"

OPEN_DRIVE = f"""<OpenDRIVE>
  <header>
    <geoReference><![CDATA[{TARGET_PROJECTION}]]></geoReference>
    <offset x="100" y="200" z="5" hdg="0.25"/>
  </header>
  <road id="1">
    <elevationProfile><elevation s="0" a="10" b="1" c="2" d="3"/></elevationProfile>
    <lateralProfile>
      <superelevation s="0" a="1" b="2" c="3" d="4"/>
      <crossfall s="0" side="both" a="1" b="2" c="3" d="4"/>
      <shape s="0" t="0" a="1" b="2" c="3" d="4"/>
    </lateralProfile>
  </road>
</OpenDRIVE>"""


def make_recording(apply: bool = True) -> Recording:
    "A recording in UTM 32N with a frame offset, projected onto the map of `OPEN_DRIVE` if `apply`."
    recording = Recording(
        [
            {
                "total_nanos": 1_000_000_000,
                "idx": 7,
                "x": 12.0,
                "y": 34.0,
                "z": 1.5,
                "vel_x": 0.0,
                "vel_y": 0.0,
                "vel_z": 0.0,
                "acc_x": 0.0,
                "acc_y": 0.0,
                "acc_z": 0.0,
                "length": 4.0,
                "width": 2.0,
                "height": 1.5,
                "roll": 0.0,
                "pitch": 0.0,
                "yaw": 0.5,
                "type": int(betterosi.MovingObject.Type.VEHICLE),
                "role": 0,
                "subtype": 0,
            }
        ],
        map=MapOdr.create(OPEN_DRIVE, name="test"),
        projections={
            "proj_string": SOURCE_PROJECTION,
            None: ProjectionOffset(x=1.0, y=2.0, z=3.0, yaw=0.0),
        },
    )
    return recording.apply_projections() if apply else recording


def test_materialized_osi_export_uses_current_coordinates_and_map_projection():
    recording = make_recording()
    projected = recording.df.row(0, named=True)

    normal_gt = next(recording.to_osi_gts())
    materialized_gt = next(recording.to_osi_gts(materialize_projection=True))

    assert normal_gt.moving_object[0].base.position.x == pytest.approx(12.0)
    assert normal_gt.moving_object[0].base.orientation.yaw == pytest.approx(0.5)
    assert normal_gt.proj_string == SOURCE_PROJECTION
    assert normal_gt.proj_frame_offset.position.x == 1.0

    assert materialized_gt.moving_object[0].base.position.x == pytest.approx(projected["x"])
    assert materialized_gt.moving_object[0].base.position.y == pytest.approx(projected["y"])
    assert materialized_gt.moving_object[0].base.orientation.yaw == pytest.approx(projected["yaw"])
    assert materialized_gt.proj_string == TARGET_PROJECTION
    assert materialized_gt.proj_frame_offset.position.x == 100.0
    assert materialized_gt.proj_frame_offset.position.y == 200.0
    assert materialized_gt.proj_frame_offset.yaw == 0.25


def test_materialized_parquet_is_idempotent_when_loaded(tmp_path):
    output = tmp_path / "projected.parquet"
    recording = make_recording()
    recording.to_parquet(output, materialize_projection=True)

    reloaded = Recording.from_file(output, validate=False)

    for coordinate in ("x", "y", "z", "yaw"):
        assert reloaded.df[coordinate].item() == pytest.approx(recording.df[coordinate].item())


@pytest.mark.parametrize("apply_proj", [True, False])
def test_parquet_with_embedded_map_respects_apply_proj(tmp_path, apply_proj):
    source = tmp_path / "input.parquet"
    make_recording().to_parquet(source)
    expected = Recording.from_parquet(source)
    if apply_proj:
        expected.apply_projections()

    reloaded = Recording.from_file(source, apply_proj=apply_proj)

    assert reloaded.df.select("x", "y", "z").equals(expected.df.select("x", "y", "z"))
    assert reloaded._is_projected == apply_proj


@pytest.mark.parametrize("suffix", [".parquet", ".mcap"])
def test_materialize_projection_cli_with_embedded_parquet_map(tmp_path, suffix):
    source = tmp_path / "input.parquet"
    output = tmp_path / f"output{suffix}"
    make_recording().to_parquet(source)
    expected = Recording.from_parquet(source).apply_projections()

    result = CliRunner().invoke(app, ["materialize-projection", str(source), str(output), "--flatten-map"])

    assert result.exit_code == 0, result.exception
    reloaded = Recording.from_file(output)
    for coordinate in ("x", "y", "z"):
        assert reloaded.df[coordinate].item() == pytest.approx(expected.df[coordinate].item())


def test_materialization_requires_an_applied_projection():
    recording = make_recording(apply=False)

    with pytest.raises(ValueError, match="No applied projection found"):
        next(recording.to_osi_gts(materialize_projection=True))


def test_apply_projections_without_proj_string_raises_value_error():
    recording = Recording(
        moving_rows(0.0, n=1),
        projections={None: ProjectionOffset(x=1.0, y=2.0, z=0.0, yaw=0.0)},
    )
    with pytest.raises(ValueError, match="No proj_string information available"):
        recording.apply_projections()


# --- directions under projection ----------------------------------------------------------------------------------
# Real-world setup: object data in a UTM-aligned local frame, map in a local transverse Mercator projection whose
# central meridian (6.05 deg) differs from the UTM zone meridian (9 deg) -> the grids are rotated by about 2.29 deg.
UTM_32N = "EPSG:32632"
LOCAL_TMERC = (
    "+proj=tmerc +lat_0=50.7795585854429 +lon_0=6.05069819822389 +k=1 +x_0=0 +y_0=0 +datum=WGS84 +units=m +no_defs"
)
# EPSG:3857 as a PROJ string: a geoReference takes no EPSG codes.
WEB_MERCATOR_PROJ = "+proj=merc +a=6378137 +b=6378137 +lat_ts=0 +lon_0=0 +k=1 +units=m +nadgrids=@null +no_defs"
UTM_ORIGIN = ProjectionOffset(x=292087.91958096693, y=5629458.721799827, z=255.0, yaw=0.0)


def open_drive(proj_string: str, offset: str = "") -> str:
    return f"""<OpenDRIVE>
  <header>
    <geoReference><![CDATA[{proj_string}]]></geoReference>
    {offset}
  </header>
</OpenDRIVE>"""


def moving_rows(yaw: float, speed: float = 10.0, accel: float = 1.0, n: int = 3) -> list[dict]:
    "An object driving along its heading, sampled at 10 Hz."
    rows = []
    for k in range(n):
        s = speed * 0.1 * k
        rows.append(
            {
                "total_nanos": 1_000_000_000 + k * 100_000_000,
                "idx": 3,
                "x": 20.0 + s * math.cos(yaw),
                "y": -15.0 + s * math.sin(yaw),
                "z": 0.5,
                "vel_x": speed * math.cos(yaw),
                "vel_y": speed * math.sin(yaw),
                "vel_z": 0.0,
                "acc_x": accel * math.cos(yaw),
                "acc_y": accel * math.sin(yaw),
                "acc_z": 0.0,
                "length": 18.0,
                "width": 2.5,
                "height": 3.2,
                "roll": 0.0,
                "pitch": 0.0,
                "yaw": yaw,
                "type": int(betterosi.MovingObject.Type.VEHICLE),
                "role": 0,
                "subtype": 0,
            }
        )
    return rows


def angle_diff(a, b):
    return wrap_angle(a - b)


def assert_directions_consistent(df: pl.DataFrame, tol: float = 1e-6):
    "yaw, velocity, acceleration, polygon axis and the motion between projected positions point the same way."
    df = df.sort("total_nanos")
    yaw = df["yaw"].to_numpy()
    motion = math.atan2(df["y"][1] - df["y"][0], df["x"][1] - df["x"][0])
    assert abs(angle_diff(yaw[0], motion)) < 1e-5
    for row in df.iter_rows(named=True):
        assert abs(angle_diff(math.atan2(row["vel_y"], row["vel_x"]), row["yaw"])) < tol
        assert abs(angle_diff(math.atan2(row["acc_y"], row["acc_x"]), row["yaw"])) < tol
        assert math.hypot(row["vel_x"], row["vel_y"]) == pytest.approx(10.0)
        corners = list(row["polygon"].exterior.coords)
        front_mid = ((corners[0][0] + corners[1][0]) / 2, (corners[0][1] + corners[1][1]) / 2)
        axis = math.atan2(front_mid[1] - row["y"], front_mid[0] - row["x"])
        assert abs(angle_diff(axis, row["yaw"])) < 1e-6


def test_apply_projections_rotates_directions_by_grid_convergence():
    yaw0 = 0.3
    recording = Recording(
        moving_rows(yaw0),
        map=MapOdr.create(open_drive(LOCAL_TMERC), name="tmerc"),
        projections={"proj_string": UTM_32N, None: UTM_ORIGIN},
    )

    recording.apply_projections()
    df = recording.df

    transformer = pyproj.Transformer.from_crs(UTM_32N, LOCAL_TMERC, always_xy=True)
    x0, y0 = transformer.transform(UTM_ORIGIN.x, UTM_ORIGIN.y)
    x1, y1 = transformer.transform(UTM_ORIGIN.x + 100.0, UTM_ORIGIN.y)
    convergence = math.atan2(y1 - y0, x1 - x0)
    # UTM grid east, seen in the map frame (the map's x axis is rotated by -2.2857 deg against UTM grid east)
    assert math.degrees(convergence) == pytest.approx(2.2857, abs=1e-3)

    for yaw in df["yaw"]:
        assert angle_diff(yaw, yaw0 + convergence) == pytest.approx(0.0, abs=1e-5)
    assert_directions_consistent(df)
    assert df["yaw_original"].to_list() == pytest.approx([yaw0] * 3)
    assert df["vel_x_original"].to_list() == pytest.approx([10.0 * math.cos(yaw0)] * 3)


def test_apply_projections_rotates_directions_by_offset_yaw():
    yaw0 = -1.0
    offset_yaw = math.radians(30.0)
    recording = Recording(
        moving_rows(yaw0),
        map=MapOdr.create(open_drive(LOCAL_TMERC), name="tmerc"),
        projections={"proj_string": LOCAL_TMERC, None: ProjectionOffset(x=5.0, y=-3.0, z=0.0, yaw=offset_yaw)},
    )

    recording.apply_projections()
    df = recording.df

    for yaw in df["yaw"]:
        assert angle_diff(yaw, yaw0 + offset_yaw) == pytest.approx(0.0, abs=1e-9)
    assert_directions_consistent(df, tol=1e-9)


def test_apply_projections_keeps_directions_consistent_with_map_offset_heading():
    recording = Recording(
        moving_rows(2.5),
        map=MapOdr.create(OPEN_DRIVE, name="test"),
        projections={"proj_string": SOURCE_PROJECTION, None: ProjectionOffset(x=1.0, y=2.0, z=3.0, yaw=0.1)},
    )

    recording.apply_projections()

    assert_directions_consistent(recording.df)


def test_apply_projections_maps_directions_through_transformation_that_does_not_preserve_angles():
    # Spherical Mercator -> equirectangular at 60 deg N: the x axis keeps its direction, but a 45 deg course ends up at
    # atan(cos(60 deg)) = 26.57 deg, so no single rotation fits all directions. The directions must follow the
    # projected positions anyway, and the changed lengths are worth a warning.
    # The equirectangular projection is on the sphere of EPSG:3857: with +datum=WGS84, newer PROJ (9.8 in pyproj 3.8,
    # not yet 9.5) uses the ellipsoidal formula, which turns the course by another 0.02 deg.
    mercator_60n = ProjectionOffset(x=0.0, y=6378137.0 * math.log(math.tan(math.pi / 4 + math.radians(30))))
    equirectangular = "+proj=eqc +lat_ts=0 +lon_0=0 +R=6378137 +units=m +no_defs"
    recording = Recording(
        moving_rows(math.radians(45)),
        map=MapOdr.create(open_drive(equirectangular), name="eqc"),
        projections={"proj_string": "EPSG:3857", None: mercator_60n},
    )

    with pytest.warns(UserWarning, match="scales lengths"):
        recording.apply_projections()
    df = recording.df

    for yaw in df["yaw"]:
        assert angle_diff(yaw, math.atan(0.5)) == pytest.approx(0.0, abs=1e-6)
    assert_directions_consistent(df)


def test_apply_projections_warns_if_lengths_change():
    # Web Mercator stretches lengths by 1 / cos(latitude), about 1.58 near Aachen, and preserves angles except for about
    # 0.08 deg. Directions must follow the projected positions, but dimensions and speeds do not fit them.
    aachen_web_mercator = ProjectionOffset(x=673_500.0, y=6_579_700.0)
    for source, offset, target, scale in (
        ("EPSG:3857", aachen_web_mercator, LOCAL_TMERC, 0.633),
        (UTM_32N, UTM_ORIGIN, WEB_MERCATOR_PROJ, 1.58),
    ):
        recording = Recording(
            moving_rows(0.7),
            map=MapOdr.create(open_drive(target), name="map"),
            projections={"proj_string": source, None: offset},
        )

        with pytest.warns(UserWarning, match="scales lengths"):
            recording.apply_projections()

        df = recording.df.sort("total_nanos")
        assert_directions_consistent(df)
        step = math.hypot(df["x"][1] - df["x"][0], df["y"][1] - df["y"][0])
        assert step == pytest.approx(scale, rel=5e-3)  # 1 m in the recording


@pytest.mark.parametrize("crs", ["+proj=longlat +datum=WGS84 +no_defs", "OGC:CRS84"])
@pytest.mark.parametrize("lon, lat", [(6.0507, 50.7795), (6.3, 50.9), (9.5, 52.0)])
@pytest.mark.parametrize("yaw", [0.3, -2.5])
def test_apply_projections_from_degrees(crs, lon, lat, yaw):
    # Positions in degrees, yaw and velocities metric against east and north. The reference is the geodesic along the
    # heading.
    geod = pyproj.Geod(ellps="WGS84")
    rows = moving_rows(yaw)
    for k, row in enumerate(rows):
        row["x"], row["y"], _ = geod.fwd(lon, lat, 90 - math.degrees(yaw), float(k))
    recording = Recording(
        rows, map=MapOdr.create(open_drive(LOCAL_TMERC), name="tmerc"), projections={"proj_string": crs}
    )

    with warnings.catch_warnings():
        warnings.simplefilter("error")
        recording.apply_projections()

    df = recording.df.sort("total_nanos")
    assert_directions_consistent(df)
    assert math.hypot(df["x"][1] - df["x"][0], df["y"][1] - df["y"][0]) == pytest.approx(1.0, rel=1e-3)


@pytest.mark.parametrize(
    "source, target, offset, message",
    [
        (UTM_32N, "+proj=longlat +datum=WGS84 +no_defs", UTM_ORIGIN, "is in degrees"),
        ("+proj=longlat +datum=WGS84 +no_defs", LOCAL_TMERC, ProjectionOffset(x=6.0, y=50.0, yaw=0.1), "with a yaw"),
        ("EPSG:4326", LOCAL_TMERC, ProjectionOffset(x=50.0, y=6.0), "OGC:CRS84"),  # latitude first
    ],
)
def test_apply_projections_rejects_degrees_that_cannot_be_metric(source, target, offset, message):
    rows = [row | {"x": 0.0, "y": 0.0} for row in moving_rows(0.3)]
    recording = Recording(
        rows,
        map=MapOdr.create(open_drive(target), name="map"),
        projections={"proj_string": source, None: offset},
    )

    with pytest.raises(ValueError, match=message):
        recording.apply_projections()
    assert not recording._is_projected


def test_apply_projections_rejects_mirroring_transformation():
    # The same projection with northing first: the transformation swaps the axes, so the positions would be mirrored.
    north_east = LOCAL_TMERC.replace("+no_defs", "+axis=neu +no_defs")
    recording = Recording(
        moving_rows(0.3),
        map=MapOdr.create(open_drive(LOCAL_TMERC), name="tmerc"),
        projections={"proj_string": north_east, None: ProjectionOffset(x=5.0, y=-3.0)},
    )

    with pytest.raises(ValueError, match="mirrors"):
        recording.apply_projections()
    assert not recording._is_projected


def test_apply_projections_ignores_the_unit_if_the_map_has_the_same_crs():
    # Maps with metric geometry often name +proj=longlat. Nothing is converted then, only the offsets are applied.
    rows = moving_rows(0.3)
    recording = Recording(
        rows,
        map=MapOdr.create(open_drive("+proj=longlat +datum=WGS84 +no_defs"), name="longlat"),
        projections={None: ProjectionOffset(x=100.0, y=200.0, yaw=0.5)},
    )

    with warnings.catch_warnings():
        warnings.simplefilter("error")
        recording.apply_projections()

    df = recording.df.sort("total_nanos")
    assert_directions_consistent(df)
    assert df["yaw"].to_list() == pytest.approx([0.8] * 3)


def test_from_file_raises_a_failed_projection_only_on_request(tmp_path):
    north_east = LOCAL_TMERC.replace("+no_defs", "+axis=neu +no_defs")  # mirrors the coordinates
    source = tmp_path / "northing_first.parquet"
    Recording(
        moving_rows(0.3),
        map=MapOdr.create(open_drive(LOCAL_TMERC), name="tmerc"),
        projections={"proj_string": north_east, None: ProjectionOffset(x=5.0, y=-3.0)},
    ).to_parquet(source)

    with pytest.warns(UserWarning, match="Failed to apply projections"):
        assert not Recording.from_file(source)._is_projected
    with pytest.raises(ValueError, match="mirrors"):
        Recording.from_file(source, raise_projection_errors=True)


def test_export_after_projection_restores_original_directions(tmp_path):
    rows = moving_rows(0.7)
    recording = Recording(
        rows,
        map=MapOdr.create(open_drive(LOCAL_TMERC), name="tmerc"),
        projections={"proj_string": UTM_32N, None: UTM_ORIGIN},
    )
    recording.apply_projections()

    gt = next(recording.to_osi_gts())
    base = gt.moving_object[0].base
    assert base.orientation.yaw == pytest.approx(rows[0]["yaw"])
    assert base.velocity.x == pytest.approx(rows[0]["vel_x"])
    assert base.velocity.y == pytest.approx(rows[0]["vel_y"])
    assert base.acceleration.x == pytest.approx(rows[0]["acc_x"])
    assert base.position.x == pytest.approx(rows[0]["x"])

    output = tmp_path / "roundtrip.parquet"
    recording.to_parquet(output)
    reloaded = Recording.from_parquet(output)
    for column in ("x", "y", "yaw", "vel_x", "vel_y", "acc_x", "acc_y"):
        assert reloaded.df.sort("total_nanos")[column].to_list() == pytest.approx([r[column] for r in rows])
    assert not any(c.endswith("_original") for c in reloaded.df.columns)


def test_materialized_export_keeps_projected_directions(tmp_path):
    recording = Recording(
        moving_rows(0.7),
        map=MapOdr.create(open_drive(LOCAL_TMERC), name="tmerc"),
        projections={"proj_string": UTM_32N, None: UTM_ORIGIN},
    )
    recording.apply_projections()
    projected = recording.df.sort("total_nanos")
    output = tmp_path / "materialized.parquet"
    recording.to_parquet(output, materialize_projection=True)

    reloaded = Recording.from_file(output, validate=False).df.sort("total_nanos")

    for column in ("x", "y", "yaw", "vel_x", "vel_y"):
        assert reloaded[column].to_list() == pytest.approx(projected[column].to_list(), abs=1e-6)
    assert_directions_consistent(reloaded)


def test_apply_projections_warns_about_frames_without_offset():
    rows = moving_rows(0.0)
    recording = Recording(
        rows,
        map=MapOdr.create(open_drive(LOCAL_TMERC), name="tmerc"),
        projections={"proj_string": UTM_32N, rows[0]["total_nanos"]: UTM_ORIGIN, rows[1]["total_nanos"]: None},
    )

    with pytest.warns(UserWarning, match="2 of 3 rows have no projection offset"):
        recording.apply_projections()


def test_apply_projections_uses_zero_offset_for_explicit_none_frame():
    rows = moving_rows(0.0)
    recording = Recording(
        rows,
        map=MapOdr.create(open_drive(LOCAL_TMERC), name="tmerc"),
        projections={
            "proj_string": LOCAL_TMERC,
            None: ProjectionOffset(x=100.0, y=50.0, z=0.0, yaw=0.0),
            rows[1]["total_nanos"]: None,
        },
    )

    # The explicit None overrides the default offset, so the recording mixes shifted and unshifted rows.
    with pytest.warns(UserWarning, match="1 of 3 rows have no projection offset"):
        recording.apply_projections()
    df = recording.df.sort("total_nanos")

    # The frame with an explicit None is not shifted, matching the export, which writes no offset for it.
    assert df["x"][1] == pytest.approx(rows[1]["x"], abs=1e-6)
    assert df["x"][0] == pytest.approx(rows[0]["x"] + 100.0, abs=1e-6)
    assert offset_for_timestamp(recording.projections, rows[1]["total_nanos"]) is None


def test_apply_projections_rotates_motion_independent_of_yaw():
    # The heading differs from the direction of motion (e.g. a reversing or drifting vehicle).
    rows = moving_rows(0.3)
    yaw0 = 0.3 + 2.0
    for row in rows:
        row["yaw"] = yaw0
    recording = Recording(
        rows,
        map=MapOdr.create(open_drive(LOCAL_TMERC), name="tmerc"),
        projections={"proj_string": UTM_32N, None: UTM_ORIGIN},
    )

    recording.apply_projections()
    df = recording.df.sort("total_nanos")

    motion = math.atan2(df["y"][1] - df["y"][0], df["x"][1] - df["x"][0])
    for row in df.iter_rows(named=True):
        assert angle_diff(row["yaw"], motion + 2.0) == pytest.approx(0.0, abs=1e-5)
        assert angle_diff(math.atan2(row["vel_y"], row["vel_x"]), motion) == pytest.approx(0.0, abs=1e-5)
        assert angle_diff(math.atan2(row["acc_y"], row["acc_x"]), motion) == pytest.approx(0.0, abs=1e-5)


@pytest.mark.parametrize(
    "projections",
    [
        # every frame has its own offset, no default
        lambda rows: {"proj_string": UTM_32N, **{r["total_nanos"]: UTM_ORIGIN for r in rows}},
        # default offset, every frame overrides it with its own
        lambda rows: {"proj_string": UTM_32N, None: UTM_ORIGIN, **{r["total_nanos"]: UTM_ORIGIN for r in rows}},
        # no frame has an offset
        lambda rows: {"proj_string": LOCAL_TMERC, **{r["total_nanos"]: None for r in rows}},
    ],
)
def test_apply_projections_does_not_warn_for_uniform_offsets(projections):
    rows = moving_rows(0.0)
    recording = Recording(
        rows,
        map=MapOdr.create(open_drive(LOCAL_TMERC), name="tmerc"),
        projections=projections(rows),
    )

    with warnings.catch_warnings():
        warnings.simplefilter("error")
        recording.apply_projections()


def test_apply_projections_keeps_nulls():
    rows = moving_rows(0.3)
    rows[0]["yaw"] = None
    rows[1]["vel_x"] = None
    rows[2]["acc_y"] = None
    recording = Recording(
        rows,
        map=MapOdr.create(open_drive(LOCAL_TMERC), name="tmerc"),
        projections={"proj_string": UTM_32N, None: UTM_ORIGIN},
    )

    recording.apply_projections()
    df = recording.df.sort("total_nanos")

    assert df["yaw"][0] is None and df["yaw"][1] is not None
    # A vector with a missing component cannot be rotated: both components are null.
    assert df["vel_x"][1] is None and df["vel_y"][1] is None
    assert df["acc_x"][2] is None and df["acc_y"][2] is None
    for column in ("yaw", "vel_x", "vel_y", "acc_x", "acc_y"):
        assert not df[column].is_nan().any()
    assert df["vel_x"][0] is not None and df["acc_x"][0] is not None


def test_apply_projections_gives_null_directions_without_position():
    # Without a position the rotation at that row is unknown: its directions must not stay in the source frame.
    rows = moving_rows(0.3)
    rows[1]["x"] = None
    recording = Recording(
        rows,
        map=MapOdr.create(open_drive(LOCAL_TMERC), name="tmerc"),
        projections={"proj_string": UTM_32N, None: UTM_ORIGIN},
    )

    recording.apply_projections()
    df = recording.df.sort("total_nanos")

    for column in ("x", "y", "yaw", "vel_x", "vel_y", "acc_x", "acc_y"):
        assert df[column][1] is None
        assert df[column][0] is not None and df[column][2] is not None


def test_apply_projections_twice_does_not_project_twice():
    recording = Recording(
        moving_rows(0.3),
        map=MapOdr.create(open_drive(LOCAL_TMERC), name="tmerc"),
        projections={"proj_string": UTM_32N, None: UTM_ORIGIN},
    )
    columns = ["x", "y", "z", "yaw", "vel_x", "vel_y", "acc_x", "acc_y"]

    recording.apply_projections()
    first = recording.df.sort("total_nanos").select(columns)
    recording.apply_projections()
    second = recording.df.sort("total_nanos").select(columns)

    for column in columns:
        assert second[column].to_list() == pytest.approx(first[column].to_list(), abs=1e-9)


def test_frame_numbers_follow_time():
    rows = list(reversed(moving_rows(0.0, n=5)))
    recording = Recording(rows)

    frames = recording.df.sort("total_nanos")["frame"].to_list()

    assert frames == [0, 1, 2, 3, 4]


def test_from_file_warns_if_projection_fails(tmp_path):
    # The map has no projection: loading succeeds, but the unprojected values must not pass silently. Every file gets
    # its own warning, also with the default filter, which shows a repeated text only once.
    rows = moving_rows(0.0)
    recording = Recording(
        rows,
        map=MapOdr.create("<OpenDRIVE><header/></OpenDRIVE>", name="no_projection"),
        projections={"proj_string": UTM_32N, None: UTM_ORIGIN},
    )
    sources = [tmp_path / "a.parquet", tmp_path / "b.parquet"]
    for source in sources:
        recording.to_parquet(source)

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("default")
        reloaded = [Recording.from_file(source, apply_proj=True) for source in sources]

    messages = [str(w.message) for w in caught if "Failed to apply projections" in str(w.message)]
    assert len(messages) == 2
    assert all(str(source) in message for source, message in zip(sources, messages))
    for r in reloaded:
        assert not r._is_projected
        assert r.df.sort("total_nanos")["x"].to_list() == pytest.approx([row["x"] for row in rows])


def test_from_file_skips_projection_without_proj_string(tmp_path):
    source = tmp_path / "no_proj.parquet"
    recording = Recording(
        moving_rows(0.0, n=1),
    )
    recording.to_parquet(source)
    reloaded = Recording.from_file(source, apply_proj=True)
    assert reloaded.df["x"].item() == pytest.approx(recording.df["x"].item())
    assert not reloaded._is_projected


def test_export_takes_proj_string_from_unparsed_map():
    # Without an own proj_string the coordinates are in the map's CRS, whether or not the map was parsed before.
    recording = Recording(
        moving_rows(0.0),
        map=MapOdr.create(open_drive(LOCAL_TMERC), name="tmerc"),
        projections={None: ProjectionOffset(x=1.0, y=2.0)},
    )

    gt = next(recording.to_osi_gts())

    assert gt.proj_string == LOCAL_TMERC


def test_source_crs_from_first_map_survives_a_map_change(tmp_path):
    # Without an own proj_string the coordinates are in the CRS of the first map. Projecting onto a second map must
    # still start from that CRS, and the export must name it.
    offset = ProjectionOffset(x=5.0, y=-3.0)
    recording = Recording(
        moving_rows(0.3),
        map=MapOdr.create(open_drive(LOCAL_TMERC), name="tmerc"),
        projections={None: offset},
    )
    recording.apply_projections()
    recording.map = MapOdr.create(OPEN_DRIVE, name="test")
    recording.apply_projections()

    expected = Recording(
        moving_rows(0.3),
        map=MapOdr.create(OPEN_DRIVE, name="test"),
        projections={"proj_string": LOCAL_TMERC, None: offset},
    ).apply_projections()
    for column in ("x", "y", "yaw", "vel_x", "vel_y"):
        assert recording.df[column].to_list() == pytest.approx(expected.df[column].to_list(), abs=1e-6)
    assert recording.projections["proj_string"] == LOCAL_TMERC
    assert next(recording.to_osi_gts()).proj_string == LOCAL_TMERC
    output = tmp_path / "after_map_change.parquet"
    recording.to_parquet(output)
    assert Recording.from_parquet(output).projections["proj_string"] == LOCAL_TMERC


def test_project_moving_objects_without_recording():
    # Same CRS on both sides: only the frame offset (yaw 0.5, shift) and the map offset (shift) act.
    crs = pyproj.CRS.from_string(LOCAL_TMERC)
    df = pl.DataFrame(
        {
            "total_nanos": [0, 1],
            "x": [1.0, None],
            "y": [0.0, 0.0],
            "z": [2.0, 2.0],
            "yaw": [0.1, 0.1],
            "vel_x": [3.0, 3.0],
            "vel_y": [0.0, 0.0],
            "acc_x": [0.0, 0.0],
            "acc_y": [1.0, 1.0],
        }
    )
    projections = {None: ProjectionOffset(x=10.0, y=20.0, z=1.0, yaw=0.5)}

    out = project_moving_objects(df, projections, crs, crs, ProjectionOffset(x=4.0, y=5.0, z=0.5))

    assert set(out.columns) == set(df.columns) | {f"{c}_original" for c in df.columns if c != "total_nanos"}
    assert out.select("x_original", "yaw_original").equals(df.select(x_original="x", yaw_original="yaw"))
    row = out.row(0, named=True)
    assert row["x"] == pytest.approx(10.0 + math.cos(0.5) - 4.0, abs=1e-6)
    assert row["y"] == pytest.approx(20.0 + math.sin(0.5) - 5.0, abs=1e-6)
    assert row["z"] == pytest.approx(2.5)
    assert row["yaw"] == pytest.approx(0.6, abs=1e-6)
    assert (row["vel_x"], row["vel_y"]) == pytest.approx((3 * math.cos(0.5), 3 * math.sin(0.5)), abs=1e-6)
    assert (row["acc_x"], row["acc_y"]) == pytest.approx((-math.sin(0.5), math.cos(0.5)), abs=1e-6)
    assert all(out.row(1, named=True)[c] is None for c in ("x", "y", "yaw", "vel_x", "acc_y"))


def test_project_moving_objects_rejects_incomplete_originals():
    crs = pyproj.CRS.from_string(LOCAL_TMERC)
    columns = ("x", "y", "z", "yaw", "vel_x", "vel_y", "acc_x", "acc_y")
    df = pl.DataFrame({"total_nanos": [0], **{c: [0.0] for c in columns}}).with_columns(
        pl.col(c).alias(f"{c}_original") for c in ("x", "y", "z")
    )

    with pytest.raises(ValueError, match="Incomplete original columns"):
        project_moving_objects(df, {}, crs, crs, None)


def test_can_apply_projections():
    assert make_recording(apply=False)._can_apply_projections
    # no projection metadata
    assert not Recording(moving_rows(0.0, n=1))._can_apply_projections
    # offsets, but no source CRS on the recording or a map (like an ego-local recording without georeference)
    assert not Recording(
        moving_rows(0.0, n=1), projections={None: ProjectionOffset(1.0, 2.0, 0.0, 0.0)}
    )._can_apply_projections
