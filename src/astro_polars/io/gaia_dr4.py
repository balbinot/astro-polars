"""Read Gaia DR4 Parquet tables, pruned by sky region or source_id.

Gaia DR4 splits every ``source_id``-based table into the same 1,788
HEALPix "regions" (nested tiles of order 2 to 6, chosen so that none holds
more than about 3.5 million sources), then into size-based sectors and files:

    <table>/data/
      region=302231/
        sector_001/
          EpochPhotometry_302231_001_000.parquet
          EpochPhotometry_302231_001_001.parquet
        sector_002/...
      region=0213/...

A region name is a nested HEALPix pixel written as one hexadecimal digit for
the base tile (``0``-``9``, ``A``, ``B``) followed by one base-4 digit per
order. ``"302231"`` is order 5, pixel ``3*4**5 + 0*4**4 + 2*4**3 + 2*4**2
+ 3*4 + 1 = 3245``. So the regions present on disk give their sky footprint
directly, with no lookup table. Each region covers a contiguous range of
order-8 pixels, and ``source_id >> 43`` is the source's nested order-8 pixel,
so a region is also a contiguous ``source_id`` range.

``scan_gaia_dr4`` prunes in three steps, all before any data are read:

1. **Regions.** Only region directories that may overlap the selection
   (a cone, a polygon or a box, optionally in a rotated frame such as a
   stream's) or that hold the requested ``source_id`` values are scanned.
2. **Row groups.** The selection is converted to ``source_id`` ranges of
   order-8 pixels (about 0.05 deg² each) and passed as a predicate, so
   Polars skips the files and row groups whose ``source_id`` statistics
   fall outside it. Sectors and files inside a region are not spatial, so
   this is what avoids reading whole regions.
3. **Rows.** With ``exact=True`` (default) the exact cut on ``ra``/``dec``
   is applied as a lazy filter.

The result is a ``LazyFrame``: add column selections and filters, then
``collect(engine="streaming")`` or ``sink_parquet`` to keep memory bounded.
"""

from __future__ import annotations

import math
import os
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Sequence

import numpy as np
import polars as pl
from numba import njit

from ..coords import frame_from_pole, rotate
from ..polygon import close_polygon, in_polygon, inpoly
from ..sphere import angular_separation, in_cone

__all__ = [
    "GAIA_DR4_SOURCE_ID_SHIFT",
    "GAIA_DR4_REGION_ORDER",
    "Region",
    "decode_region",
    "encode_region",
    "region_source_id_range",
    "find_regions",
    "regions_for_source_ids",
    "select_regions",
    "selection_pixels",
    "scan_gaia_dr4",
]

#: ``source_id >> 43`` is the nested HEALPix pixel at order 8 (nside 256).
GAIA_DR4_SOURCE_ID_SHIFT = 43
#: Order of the common pixel grid the regions are aligned to.
GAIA_DR4_REGION_ORDER = 8

_REGION_DIR_RE = re.compile(r"^region=([0-9A-Ba-b][0-3]*)$")
_BASE = "0123456789AB"


# ----------------------------------------------------------------- regions --


def decode_region(name: str) -> tuple[int, int]:
    """``(order, nested_pixel)`` of a Gaia DR4 region name.

    >>> decode_region("02130")
    (4, 156)
    >>> decode_region("302231")
    (5, 3245)
    """
    name = str(name).strip()
    if not name or name[0].upper() not in _BASE or any(c not in "0123" for c in name[1:]):
        raise ValueError(f"not a Gaia DR4 region name: {name!r}")
    pix = _BASE.index(name[0].upper())
    for c in name[1:]:
        pix = 4 * pix + int(c)
    return len(name) - 1, pix


def encode_region(order: int, pixel: int) -> str:
    """Region name of nested ``pixel`` at ``order`` (inverse of ``decode_region``)."""
    order, pixel = int(order), int(pixel)
    if order < 0 or not 0 <= pixel < 12 * 4**order:
        raise ValueError(f"pixel {pixel} out of range for order {order}")
    digits = []
    for _ in range(order):
        pixel, d = divmod(pixel, 4)
        digits.append(str(d))
    return _BASE[pixel] + "".join(reversed(digits))


def region_source_id_range(name: str) -> tuple[int, int]:
    """Smallest and largest ``source_id`` a region can hold (inclusive)."""
    lo8, hi8 = _level8_range(*decode_region(name))
    return lo8 << GAIA_DR4_SOURCE_ID_SHIFT, ((hi8 + 1) << GAIA_DR4_SOURCE_ID_SHIFT) - 1


def _level8_range(order: int, pixel: int) -> tuple[int, int]:
    dk = GAIA_DR4_REGION_ORDER - order
    if dk < 0:
        raise ValueError(f"regions deeper than order {GAIA_DR4_REGION_ORDER} are not supported")
    return pixel * 4**dk, (pixel + 1) * 4**dk - 1


@dataclass(frozen=True)
class Region:
    """One region directory of a Gaia DR4 table."""

    name: str
    order: int
    pixel: int
    path: Path

    @property
    def level8_range(self) -> tuple[int, int]:
        """First and last nested order-8 pixel covered (inclusive), as in Gaia's CSV."""
        return _level8_range(self.order, self.pixel)

    @property
    def source_id_range(self) -> tuple[int, int]:
        """Smallest and largest ``source_id`` this region can hold (inclusive)."""
        return region_source_id_range(self.name)

    def files(self) -> list[Path]:
        """Parquet files of all sectors, sorted."""
        return sorted(self.path.rglob("*.parquet"))


def find_regions(root: str | os.PathLike) -> list[Region]:
    """Regions present under a table directory (the one holding ``region=*``).

    Sorted by order-8 pixel range, which is also ``source_id`` order.
    """
    root = Path(root)
    if not root.is_dir():
        raise FileNotFoundError(f"{root} is not a directory")
    out = []
    for d in root.iterdir():
        m = _REGION_DIR_RE.match(d.name)
        if m and d.is_dir():
            order, pix = decode_region(m.group(1))
            out.append(Region(m.group(1), order, pix, d))
    out.sort(key=lambda r: r.level8_range)
    return out


def regions_for_source_ids(regions: Sequence[Region], source_ids) -> list[Region]:
    """The regions that hold any of ``source_ids`` (Gaia's ``source_id >> 43`` lookup)."""
    regions = sorted(regions, key=lambda r: r.level8_range)
    if not regions:
        return []
    ids = np.asarray(source_ids, dtype=np.int64).ravel()
    l8 = np.unique(ids >> GAIA_DR4_SOURCE_ID_SHIFT)
    starts = np.array([r.level8_range[0] for r in regions], dtype=np.int64)
    stops = np.array([r.level8_range[1] for r in regions], dtype=np.int64)
    i = np.searchsorted(starts, l8, side="right") - 1
    ok = (i >= 0) & (l8 <= stops[np.clip(i, 0, None)])
    return [regions[k] for k in np.unique(i[ok])]


# --------------------------------------------------------------- selection --


@dataclass(frozen=True)
class _Cone:
    lon: float
    lat: float
    radius: float


@dataclass(frozen=True)
class _Poly:
    vertices: np.ndarray  # closed, (N, 2), lon/lat in the frame
    matrix: np.ndarray | None  # ICRS -> frame, or None for ICRS
    wrap180: bool


def _as_frame(frame) -> np.ndarray | None:
    if frame is None:
        return None
    m = np.asarray(frame, dtype=np.float64)
    if m.shape == (3, 3):
        return m
    if m.shape == (4,):
        return frame_from_pole(*m)
    raise ValueError(
        "frame must be a 3x3 rotation matrix (ICRS -> frame) or "
        "(lon_pole, lat_pole, lon_origin, lat_origin) in degrees"
    )


def _make_selection(cone, polygon, box, frame):
    given = sum(x is not None for x in (cone, polygon, box))
    if given > 1:
        raise ValueError("give only one of cone, polygon or box")
    if frame is not None and polygon is None and box is None:
        raise ValueError("frame applies to polygon or box")
    if cone is not None:
        lon, lat, radius = (float(v) for v in cone)
        if not radius > 0:
            raise ValueError("cone radius must be positive")
        return _Cone(lon, lat, radius)
    if box is not None:
        lon_min, lon_max, lat_min, lat_max = (float(v) for v in box)
        if not (lon_min < lon_max and -90 <= lat_min < lat_max <= 90):
            raise ValueError("box must be (lon_min, lon_max, lat_min, lat_max) with min < max")
        polygon = [
            (lon_min, lat_min),
            (lon_max, lat_min),
            (lon_max, lat_max),
            (lon_min, lat_max),
        ]
    if polygon is not None:
        poly = close_polygon(polygon)
        return _Poly(poly, _as_frame(frame), bool((poly[:, 0] < 0).any()))
    return None


def _to_frame(lon, lat, matrix, wrap180):
    lon, lat = np.asarray(lon, dtype=np.float64), np.asarray(lat, dtype=np.float64)
    if matrix is not None:
        lo, la = np.radians(lon), np.radians(lat)
        v = np.stack([np.cos(la) * np.cos(lo), np.cos(la) * np.sin(lo), np.sin(la)])
        x, y, z = matrix @ v
        lon = np.degrees(np.arctan2(y, x))
        lat = np.degrees(np.arctan2(z, np.hypot(x, y)))
    lon = np.where(lon > 180, lon - 360, lon) if wrap180 else np.mod(lon, 360.0)
    return lon, lat


@njit(cache=True)
def _poly_near(poly, lon, lat, r, lat_lo, lat_hi):
    """May a disc of radius ``r`` (deg) around each (lon, lat) touch the planar lon/lat polygon?

    Conservative: the disc is enclosed in a lon/lat rectangle, and the test
    asks whether that rectangle can meet the polygon (inside it, or within
    the rectangle's half-diagonal of an edge in rectangle-scaled units).
    """
    n = len(lon)
    out = np.zeros(n, dtype=np.bool_)
    nv = len(poly) - 1
    for i in range(n):
        la = lat[i]
        top = abs(la) + r
        if top >= 90.0:
            # touches a pole: any longitude
            out[i] = (la - r <= lat_hi) and (la + r >= lat_lo)
            continue
        s = math.sin(math.radians(r) / 2) / math.cos(math.radians(top))
        if s >= 1.0:
            out[i] = (la - r <= lat_hi) and (la + r >= lat_lo)
            continue
        rl = math.degrees(2 * math.asin(s))
        hit = False
        for shift in (-360.0, 0.0, 360.0):
            x = lon[i] + shift
            if inpoly(poly, x, la) > 0:
                hit = True
                break
            for k in range(nv):
                ax, ay = (poly[k, 0] - x) / rl, (poly[k, 1] - la) / r
                bx, by = (poly[k + 1, 0] - x) / rl, (poly[k + 1, 1] - la) / r
                dx, dy = bx - ax, by - ay
                dd = dx * dx + dy * dy
                t = 0.0 if dd == 0 else min(1.0, max(0.0, -(ax * dx + ay * dy) / dd))
                px, py = ax + t * dx, ay + t * dy
                if px * px + py * py <= 2.0:
                    hit = True
                    break
            if hit:
                break
        out[i] = hit
    return out


def _pixels_may_overlap(sel, order: int, pixels: np.ndarray) -> np.ndarray:
    """Boolean mask: which nested ``pixels`` at ``order`` may overlap ``sel``."""
    import hpgeom

    if len(pixels) == 0:
        return np.zeros(0, dtype=bool)
    nside = 1 << order
    lon, lat = hpgeom.pixel_to_angle(nside, pixels, nest=True, lonlat=True, degrees=True)
    # max centre-to-corner distance, with a margin for the curved pixel edges
    r = 1.05 * float(hpgeom.max_pixel_radius(nside, degrees=True))
    if isinstance(sel, _Cone):
        return angular_separation(lon, lat, sel.lon, sel.lat) <= sel.radius + r
    flon, flat = _to_frame(lon, lat, sel.matrix, sel.wrap180)
    v = sel.vertices
    return _poly_near(v, flon, flat, r, float(v[:, 1].min()), float(v[:, 1].max()))


def select_regions(
    regions: Sequence[Region],
    *,
    cone: tuple[float, float, float] | None = None,
    polygon=None,
    box: tuple[float, float, float, float] | None = None,
    frame=None,
) -> list[Region]:
    """Regions that may overlap a sky selection (see ``scan_gaia_dr4``). Conservative."""
    sel = _make_selection(cone, polygon, box, frame)
    if sel is None:
        return list(regions)
    keep = []
    for order in sorted({r.order for r in regions}):
        rs = [r for r in regions if r.order == order]
        mask = _pixels_may_overlap(sel, order, np.array([r.pixel for r in rs], dtype=np.int64))
        keep.extend(r for r, m in zip(rs, mask) if m)
    return sorted(keep, key=lambda r: r.level8_range)


def selection_pixels(
    regions: Sequence[Region],
    order: int = GAIA_DR4_REGION_ORDER,
    *,
    cone: tuple[float, float, float] | None = None,
    polygon=None,
    box: tuple[float, float, float, float] | None = None,
    frame=None,
) -> np.ndarray:
    """Sorted nested pixels at ``order`` (<= 8) inside ``regions`` that may overlap the selection.

    Refines each region to ``order`` and keeps the children that may overlap.
    """
    sel = _make_selection(cone, polygon, box, frame)
    if sel is None:
        raise ValueError("give cone, polygon or box")
    if not 0 <= order <= GAIA_DR4_REGION_ORDER:
        raise ValueError(f"order must be between 0 and {GAIA_DR4_REGION_ORDER}")
    out = []
    for r in regions:
        if r.order > order:
            parent = r.pixel >> (2 * (r.order - order))
            out.append(np.array([parent], dtype=np.int64))
            continue
        dk = order - r.order
        kids = np.arange(r.pixel * 4**dk, (r.pixel + 1) * 4**dk, dtype=np.int64)
        out.append(kids[_pixels_may_overlap(sel, order, kids)])
    return np.unique(np.concatenate(out)) if out else np.zeros(0, dtype=np.int64)


def _runs(pixels: np.ndarray) -> list[tuple[int, int]]:
    """Contiguous runs ``(first, last)`` of sorted unique integers."""
    if len(pixels) == 0:
        return []
    breaks = np.flatnonzero(np.diff(pixels) != 1)
    starts = np.r_[pixels[0], pixels[breaks + 1]]
    stops = np.r_[pixels[breaks], pixels[-1]]
    return list(zip(starts.tolist(), stops.tolist()))


def _source_id_ranges(pixels8: np.ndarray, max_ranges: int) -> list[tuple[int, int]]:
    """``source_id`` ranges of order-8 pixels, merging the smallest gaps beyond ``max_ranges``."""
    runs = _runs(pixels8)
    if len(runs) > max_ranges:
        gaps = np.array([runs[i + 1][0] - runs[i][1] for i in range(len(runs) - 1)])
        # close the smallest gaps first (conservative: ranges only grow)
        close = set(np.argsort(gaps, kind="stable")[: len(runs) - max_ranges].tolist())
        merged = [list(runs[0])]
        for i in range(1, len(runs)):
            if (i - 1) in close:
                merged[-1][1] = runs[i][1]
            else:
                merged.append(list(runs[i]))
        runs = [tuple(m) for m in merged]
    s = GAIA_DR4_SOURCE_ID_SHIFT
    return [(a << s, ((b + 1) << s) - 1) for a, b in runs]


def _ranges_expr(col: str, ranges: list[tuple[int, int]]) -> pl.Expr:
    e = None
    for lo, hi in ranges:
        term = pl.col(col).is_between(lo, hi)
        e = term if e is None else e | term
    return e


# -------------------------------------------------------------------- scan --


def scan_gaia_dr4(
    root: str | os.PathLike,
    *,
    cone: tuple[float, float, float] | None = None,
    polygon=None,
    box: tuple[float, float, float, float] | None = None,
    frame=None,
    source_ids: Iterable[int] | None = None,
    regions: Iterable[str] | None = None,
    exact: bool = True,
    ra: str = "ra",
    dec: str = "dec",
    source_id: str = "source_id",
    prune_source_id: bool = True,
    max_ranges: int = 256,
    **scan_kwargs,
) -> pl.LazyFrame:
    """Lazily read a Gaia DR4 table, reading only what a selection needs.

    Parameters
    ----------
    root
        Table directory holding the ``region=<name>`` folders, e.g.
        ``.../Photometry/EpochPhotometry/data``.
    cone
        ``(ra, dec, radius)`` in degrees.
    polygon
        ``(N, 2)`` vertices ``(lon, lat)`` in degrees, in ICRS or in ``frame``.
        Edges are straight lines in the lon/lat plane (the same test as
        ``in_polygon``). Longitudes are taken in [0, 360) unless a vertex is
        negative, then in (-180, 180].
    box
        ``(lon_min, lon_max, lat_min, lat_max)`` in degrees, in ICRS or in
        ``frame``. A shortcut for a four-vertex ``polygon``, typical for a
        stream in its ``(phi1, phi2)`` frame.
    frame
        Rotated frame of ``polygon``/``box``: a 3x3 matrix taking ICRS unit
        vectors to the frame (``coords.ICRS_TO_GALACTIC``,
        ``coords.GD1_KOPOSOV10``...) or ``(lon_pole, lat_pole, lon_origin,
        lat_origin)`` in degrees, passed to ``coords.frame_from_pole``.
    source_ids
        Read only these sources (regions found from ``source_id >> 43``).
        Combines with a sky selection (both must hold).
    regions
        Read only these region names.
    exact
        Apply the exact sky cut to the rows (needs ``ra``/``dec``). With
        ``False`` the rows are only pruned to the overlapping order-8
        pixels: a superset, without needing the coordinate columns.
    ra, dec, source_id
        Column names.
    prune_source_id
        Add the ``source_id`` range predicate that lets Polars skip files and
        row groups (step 2 in the module notes).
    max_ranges
        Most ``source_id`` ranges in that predicate; beyond it the closest
        ranges are merged (still a superset).
    **scan_kwargs
        Passed to ``pl.scan_parquet``.

    Returns
    -------
    polars.LazyFrame
        With a ``region`` String column (from the directory name).

    Examples
    --------
        from astro_polars.coords import GD1_KOPOSOV10
        lf = scan_gaia_dr4(root, box=(-60, 10, -3, 3), frame=GD1_KOPOSOV10)
        df = lf.select("source_id", "ra", "dec", "pmra", "pmdec").collect(engine="streaming")
    """
    all_regions = find_regions(root)
    if not all_regions:
        raise FileNotFoundError(f"no region=<name> folders under {root}")
    sel = _make_selection(cone, polygon, box, frame)

    chosen = all_regions
    if regions is not None:
        names = {decode_region(n) for n in regions}
        chosen = [r for r in chosen if (r.order, r.pixel) in names]
    ids = None
    if source_ids is not None:
        ids = np.unique(np.asarray(list(source_ids), dtype=np.int64))
        chosen = regions_for_source_ids(chosen, ids)
    if sel is not None:
        chosen = select_regions(chosen, cone=cone, polygon=polygon, box=box, frame=frame)

    files = [str(f) for r in chosen for f in r.files()]
    kw = {"hive_partitioning": True, "hive_schema": {"region": pl.String}}
    kw.update(scan_kwargs)
    if not files:
        # keep the schema, select no rows
        first = next((f for r in all_regions for f in r.files()), None)
        if first is None:
            raise FileNotFoundError(f"no Parquet files under {root}")
        return pl.scan_parquet(str(first), **kw).head(0)

    lf = pl.scan_parquet(files, **kw)

    filters = []
    if ids is not None:
        filters.append(pl.col(source_id).is_in(ids.tolist()))
    if sel is not None:
        pix8 = selection_pixels(
            chosen, GAIA_DR4_REGION_ORDER, cone=cone, polygon=polygon, box=box, frame=frame
        )
        if prune_source_id:
            ranges = _source_id_ranges(pix8, max_ranges)
            filters.append(_ranges_expr(source_id, ranges) if ranges else pl.lit(False))
        if exact:
            filters.append(_exact_expr(sel, ra, dec))
        else:
            shift = 1 << GAIA_DR4_SOURCE_ID_SHIFT
            filters.append((pl.col(source_id) // shift).is_in(pix8.tolist()))
    for f in filters:
        lf = lf.filter(f)
    return lf


def _exact_expr(sel, ra: str, dec: str) -> pl.Expr:
    if isinstance(sel, _Cone):
        return in_cone(ra, dec, sel.lon, sel.lat, sel.radius)
    if sel.matrix is None:
        lon = pl.col(ra)
        if sel.wrap180:
            lon = pl.when(lon > 180).then(lon - 360).otherwise(lon)
        return in_polygon(sel.vertices, lon, pl.col(dec))
    rot = rotate(ra, dec, sel.matrix, wrap180=sel.wrap180)
    return in_polygon(sel.vertices, rot.struct.field("lon"), rot.struct.field("lat"))
