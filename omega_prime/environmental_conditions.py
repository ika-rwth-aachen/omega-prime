"OSI `EnvironmentalConditions` of a recording: storage in the Parquet metadata and tabular view."

import copy
import json
import typing

import betterosi
import numpy as np
import polars as pl

from .schemas import polars_schema

# `type` of the `betterosi.ExternalReference` in `EnvironmentalConditions.source_reference` that carries a measured
# precipitation value. The value is stored as a string in the first `identifier`.
PRECIPITATION_INTENSITY_REFERENCE_TYPE = "omega_prime.precipitation_intensity_mm_per_h"
PRECIPITATION_AMOUNT_REFERENCE_TYPE = "omega_prime.precipitation_amount_mm"

SCHEMA = {
    "total_nanos": polars_schema["total_nanos"],
    "frame": pl.UInt32,
    "precipitation": pl.Int64,
    "precipitation_intensity": pl.Float64,
    "precipitation_amount": pl.Float64,
    "fog": pl.Int64,
    "ambient_illumination": pl.Int64,
    "temperature": pl.Float64,
    "atmospheric_pressure": pl.Float64,
    "relative_humidity": pl.Float64,
    "unix_timestamp": pl.Int64,
    "seconds_since_midnight": pl.Int64,
    "fractional_cloud_cover": pl.Int64,
    "wind_origin_direction": pl.Float64,
    "wind_speed": pl.Float64,
    "sun_azimuth": pl.Float64,
    "sun_elevation": pl.Float64,
    "sun_intensity": pl.Float64,
}


# Column of `to_df` -> (sub-message of `EnvironmentalConditions` or None, field). Enumerations are the Int64 columns.
_FIELDS = {
    "precipitation": (None, "precipitation"),
    "fog": (None, "fog"),
    "ambient_illumination": (None, "ambient_illumination"),
    "temperature": (None, "temperature"),
    "atmospheric_pressure": (None, "atmospheric_pressure"),
    "relative_humidity": (None, "relative_humidity"),
    "unix_timestamp": (None, "unix_timestamp"),
    "seconds_since_midnight": ("time_of_day", "seconds_since_midnight"),
    "fractional_cloud_cover": ("clouds", "fractional_cloud_cover"),
    "wind_origin_direction": ("wind", "origin_direction"),
    "wind_speed": ("wind", "speed"),
    "sun_azimuth": ("sun", "azimuth"),
    "sun_elevation": ("sun", "elevation"),
    "sun_intensity": ("sun", "intensity"),
}
_SUB_MESSAGES = {
    "time_of_day": betterosi.EnvironmentalConditions.TimeOfDay,
    "clouds": betterosi.EnvironmentalConditions.CloudLayer,
    "wind": betterosi.EnvironmentalConditions.Wind,
    "sun": betterosi.EnvironmentalConditions.Sun,
}


class Run(typing.NamedTuple):
    "Consecutive timestamps `start` to `end` (both included) with equal conditions."

    start: int
    end: int
    conditions: betterosi.EnvironmentalConditions


def runs(
    environmental_conditions: dict[int, betterosi.EnvironmentalConditions], total_nanos: typing.Iterable[int]
) -> list[Run]:
    "Consecutive timestamps of `total_nanos` with equal conditions as one run; timestamps without conditions end a run."
    result: list[Run] = []
    extends = False
    for ts in sorted(int(n) for n in total_nanos):
        conditions = environmental_conditions.get(ts)
        if conditions is None:
            extends = False
            continue
        if extends and result[-1].conditions == conditions:
            result[-1] = result[-1]._replace(end=ts)
        else:
            result.append(Run(ts, ts, conditions))
        extends = True
    return result


def encode(
    environmental_conditions: dict[int, betterosi.EnvironmentalConditions],
    total_nanos: typing.Iterable[int],
) -> bytes:
    """
    Encode environmental conditions into a JSON string and then to bytes, as `runs` over `total_nanos`.
    `version` is the version of this encoding.
    """
    encoded = [
        {"start": run.start, "end": run.end, "conditions": json.loads(run.conditions.to_json())}
        for run in runs(environmental_conditions, total_nanos)
    ]
    if not encoded:
        return b""
    return json.dumps({"version": 1, "runs": encoded}).encode()


def decode(
    raw: bytes | str | None,
    total_nanos: typing.Iterable[int],
) -> dict[int, betterosi.EnvironmentalConditions]:
    """
    Decode environmental conditions from bytes or string to a dictionary keyed by the given `total_nanos`.
    Each timestamp gets its own `betterosi.EnvironmentalConditions`.
    """
    if raw in (None, b"", ""):
        return {}
    if isinstance(raw, bytes):
        raw = raw.decode()
    payload = json.loads(raw)
    if payload.get("version") != 1:
        raise ValueError(f"Unsupported version {payload.get('version')!r} of the environmental conditions.")
    timestamps = np.array(sorted(int(n) for n in total_nanos), dtype=np.int64)
    result: dict[int, betterosi.EnvironmentalConditions] = {}
    for run in payload.get("runs", []):
        conditions = betterosi.EnvironmentalConditions.from_json(json.dumps(run["conditions"]))
        lo = np.searchsorted(timestamps, int(run["start"]), side="left")
        hi = np.searchsorted(timestamps, int(run["end"]), side="right")
        for ts in timestamps[lo:hi]:
            result[int(ts)] = copy.deepcopy(conditions)
    return result


def source_reference_value(conditions: betterosi.EnvironmentalConditions, reference_type: str) -> float | None:
    "Value of the first `source_reference` of the given type, None if there is none or it is not a number."
    for reference in conditions.source_reference:
        if reference.type == reference_type and reference.identifier:
            try:
                return float(reference.identifier[0])
            except ValueError:
                return None
    return None


def precipitation_references(
    intensity: float | None = None, amount: float | None = None, reference: str = ""
) -> list[betterosi.ExternalReference]:
    "`source_reference` entries for a measured precipitation `intensity` (mm/h) and `amount` (mm); None is left out."
    return [
        betterosi.ExternalReference(reference=reference, type=reference_type, identifier=[str(value)])
        for reference_type, value in [
            (PRECIPITATION_INTENSITY_REFERENCE_TYPE, intensity),
            (PRECIPITATION_AMOUNT_REFERENCE_TYPE, amount),
        ]
        if value is not None
    ]


def _field_value(conditions: betterosi.EnvironmentalConditions, column: str):
    "Value of the field of `column`, None if it (or its sub-message) is not set."
    message_name, field = _FIELDS[column]
    message = conditions if message_name is None else getattr(conditions, message_name)
    if message is None or not message.has_field(field):
        return None
    value = getattr(message, field)
    return int(value) if SCHEMA[column] == pl.Int64 else value


def to_row(conditions: betterosi.EnvironmentalConditions) -> dict[str, typing.Any]:
    "The columns of `to_df` without `total_nanos` and `frame`; a field that is not set is None."
    return {
        "precipitation_intensity": source_reference_value(conditions, PRECIPITATION_INTENSITY_REFERENCE_TYPE),
        "precipitation_amount": source_reference_value(conditions, PRECIPITATION_AMOUNT_REFERENCE_TYPE),
    } | {column: _field_value(conditions, column) for column in _FIELDS}


def from_row(row: dict[str, typing.Any]) -> betterosi.EnvironmentalConditions:
    """
    Inverse of `to_row`: the columns that are None (or missing) stay unset. The source references of the original
    conditions are restored only for the measured precipitation.
    """
    fields: dict[str, typing.Any] = {}
    sub_messages: dict[str, dict[str, typing.Any]] = {}
    for column, (message_name, field) in _FIELDS.items():
        if row.get(column) is None:
            continue
        if message_name is None:
            fields[field] = row[column]
        else:
            sub_messages.setdefault(message_name, {})[field] = row[column]
    fields |= {name: _SUB_MESSAGES[name](**values) for name, values in sub_messages.items()}
    references = precipitation_references(row.get("precipitation_intensity"), row.get("precipitation_amount"))
    if references:
        fields["source_reference"] = references
    return betterosi.EnvironmentalConditions(**fields)


def to_df(
    environmental_conditions: dict[int, betterosi.EnvironmentalConditions], nanos2frame: dict[int, int]
) -> pl.DataFrame:
    "One row per timestamp of `environmental_conditions`, see `Recording.environmental_conditions_df`."
    rows = [
        {"total_nanos": nanos, "frame": nanos2frame.get(nanos)} | to_row(conditions)
        for nanos, conditions in sorted(environmental_conditions.items())
    ]
    return pl.DataFrame(rows, schema=SCHEMA)
