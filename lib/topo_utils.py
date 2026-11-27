from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone
from functools import lru_cache
from pathlib import Path
from typing import Any, Optional, Sequence, Tuple

import math
import json
import warnings
import numpy as np
import torch
import torch.nn.functional as F


@dataclass(frozen=True)
class HillshadeConfig:
    enabled: bool = False
    dem_dir: Optional[str] = None
    dem_filename_pattern: Optional[str] = None  # e.g. "dem_{id_patch}.npy"
    append_to_cond: bool = True

    # If true, recompute hillshade for each S2 frame using the patch location and timestamp.
    dynamic: bool = False
    # How raw timestamps should be interpreted when they do not carry timezone information.
    # "local_solar" matches Sentinel-2's near-constant local solar overpass time best.
    time_reference: str = "local_solar"  # local_solar|utc
    # Used when metadata timestamps only provide a date and no time-of-day.
    default_time: str = "10:30:00"
    # Optional metadata property names when latitude/longitude are stored explicitly.
    latitude_field: Optional[str] = None
    longitude_field: Optional[str] = None

    # Static sun geometry fallback.
    azimuth_deg: float = 315.0
    altitude_deg: float = 45.0
    # Optional per-frame calibration offsets applied after dynamic solar-angle estimation.
    azimuth_offset_deg: float = 0.0
    altitude_offset_deg: float = 0.0
    min_altitude_deg: float = 0.0

    # corrected_v2: north-up grid, compass aspect/azimuth, physical spacing.
    # legacy_v1 is only for reproducing checkpoints trained before this fix.
    algorithm_version: str = "corrected_v2"
    # Horizontal spacing in elevation units; pair means (east-west, north-south).
    cellsize: float | Tuple[float, float] = 10.0
    z_factor: float = 1.0
    dem_nodata: Optional[float] = None
    # Optional per-patch physical grid metadata, produced by prepare_aligned_dem_patches.py.
    dem_grid_manifest: Optional[str] = None

    # If DEM is missing for a patch: "zeros" (safe fallback) or "error"
    on_missing: str = "zeros"

    # Output scaling for the extra channel: "minus1_1" (recommended) or "0_1"
    output_range: str = "minus1_1"


def parse_hillshade_config(config: Any) -> HillshadeConfig:
    """Parse flat/nested settings without silently changing historical priors.

    Unversioned enabled configurations retain the original algorithm and 1-unit
    default. New training configurations must explicitly select corrected_v2.
    """
    if config is None:
        return HillshadeConfig(enabled=False)
    if isinstance(config, bool):
        config = {"enabled": config}
    flat = dict(config)
    for key in ("sun", "geometry", "location"):
        nested = flat.pop(key, None)
        if nested is not None:
            flat.update(dict(nested))
    if "algorithm_version" not in flat and flat.get("enabled", False):
        flat["algorithm_version"] = "legacy_v1"
        flat.setdefault("cellsize", 1.0)
        warnings.warn(
            "Unversioned hillshade config: preserving legacy_v1 for historical "
            "checkpoints. New experiments must select geometry.algorithm_version="
            "corrected_v2 and physical cellsize explicitly.",
            UserWarning, stacklevel=2,
        )
    version = flat.get("algorithm_version", "corrected_v2")
    if version not in {"legacy_v1", "corrected_v2"}:
        raise ValueError(f"Unsupported hillshade algorithm_version: {version!r}")
    allowed = set(HillshadeConfig.__dataclass_fields__)
    result = HillshadeConfig(**{k: v for k, v in flat.items() if k in allowed})
    _cell_sizes(result.cellsize)
    return result


def _cell_sizes(cellsize: float | Sequence[float]) -> Tuple[float, float]:
    if isinstance(cellsize, (int, float)):
        dx = dy = float(cellsize)
    else:
        if len(cellsize) != 2:
            raise ValueError("cellsize must be positive spacing or (dx, dy)")
        dx, dy = map(float, cellsize)
    if not all(math.isfinite(v) and v > 0 for v in (dx, dy)):
        raise ValueError(f"cellsize must be finite and positive, got {cellsize!r}")
    return dx, dy


def hillshade_geometry_signature(config: HillshadeConfig) -> str:
    """Identify conditioning semantics independently of location and sun date."""
    dx, dy = _cell_sizes(config.cellsize)
    return (f"{config.algorithm_version}|{dx:g},{dy:g}|z={config.z_factor:g}"
            f"|nodata={config.dem_nodata}|grid={config.dem_grid_manifest}")


@lru_cache(maxsize=16)
def _read_dem_grid_manifest(path: str) -> dict:
    manifest = json.loads(Path(path).read_text(encoding="utf-8"))
    if manifest.get("format_version") != "aligned_grid_v1":
        raise ValueError(f"Unsupported DEM grid manifest: {path}")
    return manifest


def dem_grid_north_azimuth(config: HillshadeConfig, id_patch: int, target_hw: Tuple[int, int]) -> float:
    """Validate the declared pixel spacing/shape and return grid north's true bearing.

    With no manifest, a north-up grid in true-north coordinates is assumed.
    Legacy inputs are never interpreted using the new grid metadata.
    """
    if config.algorithm_version == "legacy_v1" or config.dem_grid_manifest is None:
        return 0.0
    path = Path(config.dem_dir) / config.dem_grid_manifest
    grid = _read_dem_grid_manifest(str(path.resolve()))["patches"][str(int(id_patch))]
    if (int(grid["height"]), int(grid["width"])) != tuple(target_hw):
        raise ValueError(f"DEM grid shape differs from optical patch {id_patch}: {target_hw}")
    spacing = _cell_sizes(config.cellsize)
    if not all(math.isclose(a, b, abs_tol=1e-6, rel_tol=0.) for a, b in zip(spacing, grid["cellsize"])):
        raise ValueError(f"Configured cellsize {spacing} differs from DEM grid {grid['cellsize']}")
    bearing = float(grid["grid_north_azimuth_deg"])
    if not math.isfinite(bearing):
        raise ValueError(f"Invalid grid north bearing for patch {id_patch}")
    return bearing


def dem_grid_location(config: HillshadeConfig, id_patch: int) -> Optional[Tuple[float, float]]:
    """Use the actual optical grid location when its file ID differs from metadata."""
    if config.algorithm_version == "legacy_v1" or config.dem_grid_manifest is None:
        return None
    path = Path(config.dem_dir) / config.dem_grid_manifest
    grid = _read_dem_grid_manifest(str(path.resolve()))["patches"][str(int(id_patch))]
    if "latitude_deg" not in grid or "longitude_deg" not in grid:
        return None
    lat, lon = float(grid["latitude_deg"]), float(grid["longitude_deg"])
    if not (math.isfinite(lat) and math.isfinite(lon) and -90 <= lat <= 90 and -180 <= lon <= 180):
        raise ValueError(f"Invalid location for DEM grid {id_patch}")
    return lat, lon


def assert_hillshade_compatible(expected: str, actual: Any) -> None:
    values = [actual] if isinstance(actual, str) else list(actual)
    if any(value != expected for value in values):
        raise ValueError(
            f"Hillshade geometry mismatch: checkpoint expects {expected}, "
            f"dataset supplies {values}. Do not evaluate old weights with corrected "
            "conditioning. Use legacy settings for historical reproduction, or "
            "retrain with corrected_v2."
        )


def assert_checkpoint_hillshade_geometry(expected: Optional[str], checkpoint: dict) -> None:
    """Old weight files are unversioned and must not masquerade as v2 models."""
    recorded = checkpoint.get("hillshade_geometry")
    if expected is None:
        return
    if recorded is None and expected.startswith("corrected_v2|"):
        raise ValueError(
            "Unversioned checkpoint cannot be used as a corrected_v2 model. "
            "Use its original run config (legacy_v1) for reproduction; corrected "
            "hillshade experiments require newly trained, versioned checkpoints."
        )
    if recorded is not None:
        assert_hillshade_compatible(expected, recorded)


def _deg2rad(x: float) -> float:
    return float(x) * np.pi / 180.0


def _wrap_360(x: float) -> float:
    return float(x) % 360.0


def _clock_time_to_hours(time_like: str) -> float:
    text = str(time_like).strip()
    if not text:
        raise ValueError("default_time must be a non-empty string like '10:30:00'.")

    parts = text.split(":")
    if len(parts) not in {2, 3}:
        raise ValueError(f"Unsupported time format for default_time: {time_like!r}")

    hour = int(parts[0])
    minute = int(parts[1])
    second = float(parts[2]) if len(parts) == 3 else 0.0

    if not (0 <= hour <= 23 and 0 <= minute <= 59 and 0.0 <= second < 60.0):
        raise ValueError(f"Invalid clock time: {time_like!r}")
    return hour + minute / 60.0 + second / 3600.0


def _datetime_to_hours(dt: datetime) -> float:
    return (
        dt.hour
        + dt.minute / 60.0
        + dt.second / 3600.0
        + dt.microsecond / 3_600_000_000.0
    )


def parse_observation_datetime(value: Any, default_time: str = "10:30:00") -> Tuple[datetime, bool]:
    """
    Parses a raw metadata timestamp into a datetime.

    Supported formats include:
      - YYYYMMDD
      - YYYYMMDDHH
      - YYYYMMDDHHMM
      - YYYYMMDDHHMMSS
      - ISO-8601 strings such as 2024-06-01 or 2024-06-01T10:30:00Z

    Returns:
        (datetime, has_explicit_time)
    """
    default_hours = _clock_time_to_hours(default_time)
    default_h = int(default_hours)
    default_m = int((default_hours - default_h) * 60.0)
    default_s = int(round((default_hours - default_h - default_m / 60.0) * 3600.0))

    if isinstance(value, datetime):
        has_explicit_time = any([value.hour, value.minute, value.second, value.microsecond])
        if not has_explicit_time:
            value = value.replace(hour=default_h, minute=default_m, second=default_s, microsecond=0)
        return value, has_explicit_time

    if value is None:
        raise ValueError("Timestamp value is None.")

    text = str(value).strip()
    if not text:
        raise ValueError("Timestamp value is empty.")

    iso_text = text[:-1] + "+00:00" if text.endswith("Z") else text
    try:
        dt = datetime.fromisoformat(iso_text)
        has_explicit_time = ("T" in text) or (len(text) > 10 and ":" in text)
        if not has_explicit_time and all([dt.hour == 0, dt.minute == 0, dt.second == 0, dt.microsecond == 0]):
            dt = dt.replace(hour=default_h, minute=default_m, second=default_s, microsecond=0)
        return dt, has_explicit_time
    except ValueError:
        pass

    digits = "".join(ch for ch in text if ch.isdigit())
    if len(digits) < 8:
        raise ValueError(f"Unsupported timestamp format: {value!r}")

    year = int(digits[0:4])
    month = int(digits[4:6])
    day = int(digits[6:8])
    if len(digits) >= 14:
        hour = int(digits[8:10])
        minute = int(digits[10:12])
        second = int(digits[12:14])
        has_explicit_time = True
    elif len(digits) >= 12:
        hour = int(digits[8:10])
        minute = int(digits[10:12])
        second = 0
        has_explicit_time = True
    elif len(digits) >= 10:
        hour = int(digits[8:10])
        minute = 0
        second = 0
        has_explicit_time = True
    else:
        hour = default_h
        minute = default_m
        second = default_s
        has_explicit_time = False

    return datetime(year, month, day, hour, minute, second), has_explicit_time


def _solar_declination_and_equation_of_time(dt: datetime) -> Tuple[float, float]:
    """
    Returns solar declination (radians) and equation of time (minutes).

    Formula follows the standard NOAA approximation and is sufficiently accurate
    for per-frame hillshade estimation.
    """
    hour = _datetime_to_hours(dt)
    gamma = 2.0 * math.pi / 365.0 * (dt.timetuple().tm_yday - 1 + (hour - 12.0) / 24.0)
    decl = (
        0.006918
        - 0.399912 * math.cos(gamma)
        + 0.070257 * math.sin(gamma)
        - 0.006758 * math.cos(2.0 * gamma)
        + 0.000907 * math.sin(2.0 * gamma)
        - 0.002697 * math.cos(3.0 * gamma)
        + 0.00148 * math.sin(3.0 * gamma)
    )
    eqtime = 229.18 * (
        0.000075
        + 0.001868 * math.cos(gamma)
        - 0.032077 * math.sin(gamma)
        - 0.014615 * math.cos(2.0 * gamma)
        - 0.040849 * math.sin(2.0 * gamma)
    )
    return decl, eqtime


def _solar_altitude_azimuth_from_declination(
    latitude_deg: float,
    declination_rad: float,
    hour_angle_deg: float,
) -> Tuple[float, float]:
    lat_rad = math.radians(float(latitude_deg))
    ha_rad = math.radians(float(hour_angle_deg))

    sin_alt = (
        math.sin(lat_rad) * math.sin(declination_rad)
        + math.cos(lat_rad) * math.cos(declination_rad) * math.cos(ha_rad)
    )
    sin_alt = max(-1.0, min(1.0, sin_alt))
    alt_rad = math.asin(sin_alt)

    cos_alt = max(math.cos(alt_rad), 1e-8)
    cos_lat = math.cos(lat_rad)
    if abs(cos_lat) < 1e-8:
        cos_lat = 1e-8 if cos_lat >= 0 else -1e-8

    sin_az = -math.sin(ha_rad) * math.cos(declination_rad) / cos_alt
    cos_az = (
        math.sin(declination_rad) - math.sin(alt_rad) * math.sin(lat_rad)
    ) / (cos_alt * cos_lat)
    sin_az = max(-1.0, min(1.0, sin_az))
    cos_az = max(-1.0, min(1.0, cos_az))
    az_deg = _wrap_360(math.degrees(math.atan2(sin_az, cos_az)))
    alt_deg = math.degrees(alt_rad)
    return az_deg, alt_deg


def solar_angles_from_local_solar_time(latitude_deg: float, observation_dt: datetime) -> Tuple[float, float]:
    """
    Computes solar azimuth/altitude for a datetime interpreted as local solar time.
    """
    declination_rad, _ = _solar_declination_and_equation_of_time(observation_dt)
    hour_angle_deg = 15.0 * (_datetime_to_hours(observation_dt) - 12.0)
    return _solar_altitude_azimuth_from_declination(latitude_deg, declination_rad, hour_angle_deg)


def solar_angles_from_utc(
    latitude_deg: float,
    longitude_deg: float,
    observation_dt: datetime,
) -> Tuple[float, float]:
    """
    Computes solar azimuth/altitude for a UTC timestamp using the NOAA-style
    true-solar-time approximation.
    """
    if observation_dt.tzinfo is not None:
        observation_dt = observation_dt.astimezone(timezone.utc).replace(tzinfo=None)

    declination_rad, eqtime_min = _solar_declination_and_equation_of_time(observation_dt)
    minutes_utc = _datetime_to_hours(observation_dt) * 60.0
    true_solar_minutes = (minutes_utc + eqtime_min + 4.0 * float(longitude_deg)) % 1440.0
    hour_angle_deg = true_solar_minutes / 4.0 - 180.0
    if hour_angle_deg < -180.0:
        hour_angle_deg += 360.0
    return _solar_altitude_azimuth_from_declination(latitude_deg, declination_rad, hour_angle_deg)


def resolve_solar_angles(
    timestamps: Sequence[Any],
    latitude_deg: float,
    longitude_deg: float,
    hillshade_cfg: HillshadeConfig,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    Resolves per-frame solar azimuth/altitude for a timestamp sequence.
    """
    if len(timestamps) == 0:
        raise ValueError("timestamps must contain at least one observation.")

    time_reference = str(hillshade_cfg.time_reference).strip().lower()
    if time_reference not in {"local_solar", "utc"}:
        raise ValueError(
            f"Unsupported hillshade.time_reference={hillshade_cfg.time_reference!r}. "
            "Expected 'local_solar' or 'utc'."
        )

    azimuths = []
    altitudes = []
    for ts in timestamps:
        dt, _has_explicit_time = parse_observation_datetime(ts, default_time=hillshade_cfg.default_time)
        if time_reference == "utc" or dt.tzinfo is not None:
            az_deg, alt_deg = solar_angles_from_utc(latitude_deg, longitude_deg, dt)
        else:
            az_deg, alt_deg = solar_angles_from_local_solar_time(latitude_deg, dt)

        az_deg = _wrap_360(az_deg + float(hillshade_cfg.azimuth_offset_deg))
        alt_deg = max(float(hillshade_cfg.min_altitude_deg), alt_deg + float(hillshade_cfg.altitude_offset_deg))
        azimuths.append(az_deg)
        altitudes.append(alt_deg)

    return (
        torch.tensor(azimuths, dtype=torch.float32),
        torch.tensor(altitudes, dtype=torch.float32),
    )


def resolve_dem_path(dem_dir: str | Path | None, id_patch: int, filename_pattern: str | None) -> Optional[Path]:
    if dem_dir is None:
        return None

    dem_root = Path(dem_dir)
    if not dem_root.exists():
        return None

    candidates: list[Path] = []
    if filename_pattern:
        try:
            candidates.append(dem_root / filename_pattern.format(id_patch=id_patch))
        except Exception:
            # If format fails, treat as a literal filename.
            candidates.append(dem_root / filename_pattern)
    else:
        candidates.extend(
            [
                dem_root / f"dem_{id_patch}.npy",
                dem_root / f"DEM_{id_patch}.npy",
                dem_root / f"{id_patch}.npy",
            ]
        )

    for p in candidates:
        if p.is_file():
            return p
    return None


def load_dem_patch(
    dem_dir: str | Path | None, id_patch: int, filename_pattern: str | None = None,
    *, preserve_nodata: bool = False, nodata_value: Optional[float] = None,
) -> Optional[torch.Tensor]:
    """
    Loads a DEM patch as a float32 torch.Tensor (H, W) if available; returns None otherwise.
    Expected file format: .npy containing (H, W) or (1, H, W).
    """
    dem_path = resolve_dem_path(dem_dir, id_patch, filename_pattern)
    if dem_path is None:
        return None

    arr = np.load(str(dem_path))
    if arr.ndim == 3 and arr.shape[0] == 1:
        arr = arr[0]
    if arr.ndim != 2:
        raise ValueError(f"DEM must have shape (H,W) or (1,H,W), got {arr.shape} at {dem_path}")

    dem = torch.from_numpy(arr.astype(np.float32, copy=False))
    if preserve_nodata:
        if nodata_value is not None:
            dem = dem.masked_fill(dem == float(nodata_value), float("nan"))
        dem = torch.where(torch.isfinite(dem), dem, torch.full_like(dem, float("nan")))
    else:
        dem = torch.nan_to_num(dem, nan=0.0, posinf=0.0, neginf=0.0)
    return dem


def _compute_hillshade_legacy(
    dem_hw: torch.Tensor,
    azimuth_deg: float = 315.0,
    altitude_deg: float = 45.0,
    cellsize: float = 1.0,
    z_factor: float = 1.0,
) -> torch.Tensor:
    """
    Computes a classic hillshade image in [0, 1] from a DEM patch.

    Args:
        dem_hw:        torch.Tensor, (H, W) or (..., H, W)
        azimuth_deg:   Sun azimuth, degrees clockwise from north.
        altitude_deg:  Sun altitude above horizon, degrees.
        cellsize:      Pixel size (horizontal units), used for gradients.
        z_factor:      Vertical exaggeration.
    """
    if dem_hw.ndim < 2:
        raise ValueError(f"dem_hw must be at least 2D, got shape {tuple(dem_hw.shape)}")

    # Work in 4D for conv: (B, 1, H, W)
    dem = dem_hw.float() * float(z_factor)
    dem = torch.nan_to_num(dem, nan=0.0, posinf=0.0, neginf=0.0)
    leading_shape = dem.shape[:-2]
    H, W = dem.shape[-2], dem.shape[-1]
    dem4 = dem.reshape(-1, 1, H, W)

    # Sobel gradients (dz/dx, dz/dy)
    kx = torch.tensor([[-1.0, 0.0, 1.0], [-2.0, 0.0, 2.0], [-1.0, 0.0, 1.0]], device=dem4.device, dtype=dem4.dtype)
    ky = torch.tensor([[1.0, 2.0, 1.0], [0.0, 0.0, 0.0], [-1.0, -2.0, -1.0]], device=dem4.device, dtype=dem4.dtype)
    kx = (kx / (8.0 * float(cellsize))).view(1, 1, 3, 3)
    ky = (ky / (8.0 * float(cellsize))).view(1, 1, 3, 3)

    dzdx = F.conv2d(dem4, kx, padding=1)
    dzdy = F.conv2d(dem4, ky, padding=1)

    slope = torch.atan(torch.sqrt(dzdx * dzdx + dzdy * dzdy))
    aspect = torch.atan2(dzdy, -dzdx)
    aspect = torch.where(aspect < 0, aspect + 2.0 * np.pi, aspect)

    az = _deg2rad(float(azimuth_deg))
    alt = _deg2rad(float(altitude_deg))
    zen = np.pi / 2.0 - alt

    hs = (
        torch.cos(torch.tensor(zen, device=dem4.device, dtype=dem4.dtype)) * torch.cos(slope)
        + torch.sin(torch.tensor(zen, device=dem4.device, dtype=dem4.dtype))
        * torch.sin(slope)
        * torch.cos(torch.tensor(az, device=dem4.device, dtype=dem4.dtype) - aspect)
    )

    hs = hs.clamp(min=0.0, max=1.0)
    hs = hs.reshape(*leading_shape, H, W)
    return hs


def terrain_gradients(
    dem_hw: torch.Tensor,
    cellsize: float | Sequence[float] = 10.0,
    z_factor: float = 1.0,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Horn gradients dz/dEast, dz/dNorth on a north-up raster.

    Replicate padding avoids the fictitious cliff made by zero padding at a
    nonzero-elevation tile boundary. Nonfinite samples and their 3x3 neighbours
    remain unknown (NaN), rather than being interpreted as sea-level terrain.
    Edge slopes use replicated neighbours and are approximate.
    """
    if dem_hw.ndim < 2 or min(dem_hw.shape[-2:]) < 2:
        raise ValueError("DEM must have at least two rows and two columns")
    dx, dy = _cell_sizes(cellsize)
    if not math.isfinite(float(z_factor)) or float(z_factor) <= 0:
        raise ValueError("z_factor must be finite and positive")
    shape = dem_hw.shape
    # Use double precision for metre-scale differences between kilometre-scale
    # elevations, as in standard GIS implementations; return float32 features.
    dem = dem_hw.double().reshape(-1, 1, *shape[-2:]) * float(z_factor)
    valid = torch.isfinite(dem)
    # Differentiation is invariant to a vertical offset. Remove the tile mean
    # before convolution to reduce float32 cancellation at high elevations.
    origin = torch.where(valid, dem, torch.zeros_like(dem)).sum((-2, -1), keepdim=True)
    origin = origin / valid.sum((-2, -1), keepdim=True).clamp_min(1)
    filled = torch.where(valid, dem - origin, torch.zeros_like(dem))
    padded = F.pad(filled, (1, 1, 1, 1), mode="replicate")
    kx = dem.new_tensor([[-1., 0., 1.], [-2., 0., 2.], [-1., 0., 1.]]) / (8.0 * dx)
    ky = dem.new_tensor([[1., 2., 1.], [0., 0., 0.], [-1., -2., -1.]]) / (8.0 * dy)
    east = F.conv2d(padded, kx.view(1, 1, 3, 3))
    north = F.conv2d(padded, ky.view(1, 1, 3, 3))
    support = F.conv2d(
        F.pad(valid.to(dem.dtype), (1, 1, 1, 1), mode="replicate"),
        dem.new_ones(1, 1, 3, 3),
    ) == 9
    return (
        east.masked_fill(~support, float("nan")).reshape(shape).float(),
        north.masked_fill(~support, float("nan")).reshape(shape).float(),
    )


def compute_slope_aspect(
    dem_hw: torch.Tensor,
    cellsize: float | Sequence[float] = 10.0,
    z_factor: float = 1.0,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Slope and downslope compass aspect in radians (north=0, east=pi/2).

    Aspect on an exactly horizontal surface is assigned 0; it has no effect on
    illumination because sin(slope)=0. Unknown neighbourhoods remain NaN.
    """
    east, north = terrain_gradients(dem_hw, cellsize, z_factor)
    slope = torch.atan(torch.hypot(east, north))
    aspect = torch.remainder(torch.atan2(-east, -north), 2.0 * math.pi)
    aspect = torch.where((east == 0) & (north == 0), torch.zeros_like(aspect), aspect)
    return slope, aspect


def compute_hillshade(
    dem_hw: torch.Tensor,
    azimuth_deg: float = 315.0,
    altitude_deg: float = 45.0,
    cellsize: float | Sequence[float] = 10.0,
    z_factor: float = 1.0,
    algorithm_version: str = "corrected_v2",
    grid_north_azimuth_deg: float = 0.0,
) -> torch.Tensor:
    """Local direct illumination, not a cast-shadow/radiative-transfer model.

    Both aspect and solar azimuth use clockwise-from-north compass directions.
    cellsize is horizontal spacing in the DEM's elevation units, not source DEM
    resolution: a 30 m DEM resampled to 10 m requires 10 m here. The grid must be
    north-up. grid_north_azimuth_deg is the true bearing of projected grid north;
    solar azimuth is converted to that grid before illumination is computed.
    Nonfinite DEM support returns NaN. The dataset maps unknown priors to neutral
    conditioning values. legacy_v1 preserves the historical formula and padding.
    """
    if algorithm_version == "legacy_v1":
        if not isinstance(cellsize, (int, float)):
            raise ValueError("legacy_v1 requires scalar cellsize")
        return _compute_hillshade_legacy(dem_hw, azimuth_deg, altitude_deg, float(cellsize), z_factor)
    if algorithm_version != "corrected_v2":
        raise ValueError(f"Unsupported hillshade algorithm_version: {algorithm_version!r}")
    if not all(math.isfinite(float(a)) for a in (azimuth_deg, altitude_deg, grid_north_azimuth_deg)):
        raise ValueError("Solar azimuth/altitude must be finite")
    if not -90.0 <= float(altitude_deg) <= 90.0:
        raise ValueError("Solar altitude must be in [-90, 90] degrees")
    slope, aspect = compute_slope_aspect(dem_hw, cellsize, z_factor)
    az = math.radians((float(azimuth_deg) - float(grid_north_azimuth_deg)) % 360.0)
    alt = math.radians(float(altitude_deg))
    hs = (
        math.sin(alt) * torch.cos(slope)
        + math.cos(alt) * torch.sin(slope) * torch.cos(az - aspect)
    )
    if altitude_deg < 0:
        hs = torch.where(torch.isfinite(hs), torch.zeros_like(hs), hs)
    return hs.clamp(0.0, 1.0)


def compute_dynamic_hillshade_sequence(
    dem_hw: torch.Tensor,
    timestamps: Sequence[Any],
    latitude_deg: float,
    longitude_deg: float,
    hillshade_cfg: HillshadeConfig,
    grid_north_azimuth_deg: float = 0.0,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    Computes a per-frame hillshade tensor aligned with an S2 sequence.

    Returns:
        hillshade_seq: (T, H, W)
        azimuths_deg:  (T,)
        altitudes_deg: (T,)
    """
    azimuths_deg, altitudes_deg = resolve_solar_angles(
        timestamps=timestamps,
        latitude_deg=latitude_deg,
        longitude_deg=longitude_deg,
        hillshade_cfg=hillshade_cfg,
    )

    frames = []
    for az_deg, alt_deg in zip(azimuths_deg.tolist(), altitudes_deg.tolist()):
        frames.append(
            compute_hillshade(
                dem_hw,
                azimuth_deg=az_deg,
                altitude_deg=alt_deg,
                cellsize=hillshade_cfg.cellsize,
                z_factor=float(hillshade_cfg.z_factor),
                algorithm_version=hillshade_cfg.algorithm_version,
                grid_north_azimuth_deg=grid_north_azimuth_deg,
            )
        )

    hillshade_seq = torch.stack(frames, dim=0)
    return hillshade_seq, azimuths_deg, altitudes_deg


def ensure_size_hw(x_hw: torch.Tensor, target_hw: Tuple[int, int]) -> torch.Tensor:
    """Resizes a (H,W) tensor to target size using bilinear interpolation."""
    Ht, Wt = int(target_hw[0]), int(target_hw[1])
    if x_hw.shape[-2:] == (Ht, Wt):
        return x_hw

    x4 = x_hw.float().reshape(1, 1, x_hw.shape[-2], x_hw.shape[-1])
    x4 = F.interpolate(x4, size=(Ht, Wt), mode="bilinear", align_corners=False)
    return x4[0, 0]
