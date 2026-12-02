"""A synthetic Gaia DR4 table laid out like the real release.

No real DR4 data are used. Sources are random, denser towards a band around
the Galactic plane; regions are made by splitting nested HEALPix tiles from
order 2 down to order 6 while they hold more than ``max_per_region`` sources,
as Gaia did with its 3.5 million source limit. Each region is written as
``region=<name>/sector_<NNN>/<table>_<name>_<NNN>_<FFF>.parquet``, sorted by
``source_id`` with small row groups, files and sectors split by size.
"""

from __future__ import annotations

import os

import numpy as np
import polars as pl

from astro_polars.coords import GALACTIC_TO_ICRS
from astro_polars.io.gaia_dr4 import encode_region


def fake_sources(n: int, rng: np.random.Generator) -> pl.DataFrame:
    import hpgeom

    # half uniform on the sky, half in a |b| < 15 deg band
    n_u = n // 2
    ra_u = rng.uniform(0, 360, n_u)
    dec_u = np.degrees(np.arcsin(rng.uniform(-1, 1, n_u)))
    l_ = rng.uniform(0, 360, n - n_u)
    b_ = rng.normal(0, 6, n - n_u).clip(-89, 89)
    lo, la = np.radians(l_), np.radians(b_)
    v = GALACTIC_TO_ICRS @ np.stack([np.cos(la) * np.cos(lo), np.cos(la) * np.sin(lo), np.sin(la)])
    ra_b = np.mod(np.degrees(np.arctan2(v[1], v[0])), 360)
    dec_b = np.degrees(np.arcsin(np.clip(v[2], -1, 1)))
    ra = np.r_[ra_u, ra_b]
    dec = np.r_[dec_u, dec_b]
    hpx12 = hpgeom.angle_to_pixel(4096, ra, dec, nest=True).astype(np.int64)
    # source_id = order-12 pixel << 35 + a running number (unique)
    source_id = (hpx12 << 35) + np.arange(n, dtype=np.int64)
    return pl.DataFrame(
        {
            "source_id": source_id,
            "ra": ra,
            "dec": dec,
            "phot_g_mean_mag": rng.uniform(10, 21, n),
        }
    ).sort("source_id")


def make_regions(pix8: np.ndarray, max_per_region: int) -> list[tuple[int, int]]:
    """(order, pixel) regions from order 2 to 6 holding at most ``max_per_region`` each."""
    out = []
    stack = [(2, p) for p in range(12 * 4**2)]
    while stack:
        order, p = stack.pop()
        dk = 8 - order
        n = np.count_nonzero((pix8 >> (2 * dk)) == p)
        if n > max_per_region and order < 6:
            stack.extend((order + 1, 4 * p + k) for k in range(4))
        else:
            out.append((order, p))
    return out


def write_fake_dr4(
    root: str | os.PathLike,
    df: pl.DataFrame,
    table: str = "GaiaSource",
    max_per_region: int = 400,
    rows_per_file: int = 150,
    files_per_sector: int = 2,
    row_group_size: int = 25,
) -> list[str]:
    """Write ``df`` (with ``source_id``) in the DR4 layout. Returns the region names."""
    pix8 = (df["source_id"].to_numpy() >> 43).astype(np.int64)
    names = []
    for order, p in make_regions(pix8, max_per_region):
        name = encode_region(order, p)
        names.append(name)
        dk = 8 - order
        part = df.filter(pl.col("source_id") // (1 << 43) // 4**dk == p)
        if part.height == 0:
            continue
        for k, start in enumerate(range(0, part.height, rows_per_file)):
            sector = k // files_per_sector + 1
            fnum = k % files_per_sector
            d = os.path.join(root, f"region={name}", f"sector_{sector:03d}")
            os.makedirs(d, exist_ok=True)
            part[start : start + rows_per_file].write_parquet(
                os.path.join(d, f"{table}_{name}_{sector:03d}_{fnum:03d}.parquet"),
                row_group_size=row_group_size,
                statistics=True,
            )
    return names
