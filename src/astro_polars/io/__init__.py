"""Reading and writing catalogues.

- ``astro_polars.io.hive``: HEALPix hive-partitioned Parquet datasets.
- ``astro_polars.io.gaia_dr4``: Gaia DR4 tables in their HEALPix region
  layout, pruned by cone, polygon, rotated-frame box or ``source_id``.
- ``astro_polars.io.fits``: FITS binary tables to Polars (``fits`` extra).
"""

from . import gaia_dr4
from .gaia_dr4 import scan_gaia_dr4
from .hive import Manifest, remove_partitions, scan_hive, write_partitions

__all__ = [
    "Manifest",
    "gaia_dr4",
    "remove_partitions",
    "scan_gaia_dr4",
    "scan_hive",
    "write_partitions",
]
