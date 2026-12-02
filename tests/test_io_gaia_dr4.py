"""Gaia DR4 region reader, tested on a synthetic tree in the DR4 layout (no real DR4 data)."""

import re

import numpy as np
import polars as pl
import pytest
from gaia_dr4_fake import fake_sources, write_fake_dr4

import astro_polars as ap
from astro_polars.coords import GD1_KOPOSOV10, ICRS_TO_GALACTIC, frame_from_pole
from astro_polars.io import gaia_dr4 as g4
from astro_polars.io import scan_gaia_dr4


@pytest.fixture(scope="module")
def dr4(tmp_path_factory):
    rng = np.random.default_rng(7)
    df = fake_sources(60_000, rng)
    root = tmp_path_factory.mktemp("dr4") / "GaiaSource" / "data"
    names = write_fake_dr4(root, df, max_per_region=120, rows_per_file=60, row_group_size=10)
    return root, df, names


def _n_files(lf):
    """Number of files in the plan's scan ("<path>, ... N other sources")."""
    plan = lf.explain()
    m = re.search(r"\.\.\. (\d+) other sources", plan)
    return 1 + int(m.group(1)) if m else plan.count(".parquet")


# ------------------------------------------------------------------ naming --


def test_region_names_from_gaia_docs():
    assert g4.decode_region("0") == (0, 0)
    assert g4.decode_region("02") == (1, 2)
    assert g4.decode_region("021") == (2, 9)
    assert g4.decode_region("0213") == (3, 39)
    assert g4.decode_region("02130") == (4, 156)
    assert g4.decode_region("B") == (0, 11)
    assert g4.decode_region("a3") == (1, 43)
    # the worked example: source 1827130455533314176 is in region 302231,
    # level-8 range 207680-207743
    sid = 1827130455533314176
    assert sid >> 43 == 207720
    lo, hi = g4.region_source_id_range("302231")
    assert (lo >> 43, hi >> 43) == (207680, 207743)
    assert lo <= sid <= hi
    assert (hi + 1) >> 43 == 207744


@pytest.mark.parametrize("bad", ["", "C", "04", "0a", "X1", "1 2"])
def test_bad_region_names(bad):
    with pytest.raises(ValueError):
        g4.decode_region(bad)


def test_encode_decode_roundtrip(rng):
    for order in range(0, 9):
        for p in rng.integers(0, 12 * 4**order, 50):
            name = g4.encode_region(order, int(p))
            assert len(name) == order + 1
            assert g4.decode_region(name) == (order, int(p))
    with pytest.raises(ValueError):
        g4.encode_region(1, 48)


def test_region_source_id_matches_healpix_helper():
    # source_id >> 43 is the order-8 pixel; the package helper agrees
    sid = pl.Series([1827130455533314176])
    out = pl.select(ap.gaia_source_id_to_healpix(pl.lit(sid), nside=256)).item()
    assert out == 207720


# ------------------------------------------------------------------- tree --


def test_find_regions_tiles_the_sky(dr4):
    root, df, names = dr4
    regions = g4.find_regions(root)
    assert {r.order for r in regions} >= {2, 3, 4}
    assert all(2 <= r.order <= 6 for r in regions)
    # disjoint, sorted, and (all regions written) covering every order-8 pixel
    ranges = [r.level8_range for r in regions]
    assert all(a[1] < b[0] for a, b in zip(ranges, ranges[1:]))
    if len(regions) == len(names):
        assert sum(b - a + 1 for a, b in ranges) == 12 * 4**8
    assert sum(len(r.files()) for r in regions) > len(regions)


def test_region_column_keeps_leading_zeros(dr4):
    root, df, _ = dr4
    out = scan_gaia_dr4(root).select("source_id", "region").collect()
    assert out.schema["region"] == pl.String
    assert out.height == df.height
    assert out["region"].str.starts_with("0").any()
    # every source sits in its region's source_id range
    for name, grp in out.group_by("region"):
        lo, hi = g4.region_source_id_range(name[0])
        assert grp["source_id"].min() >= lo and grp["source_id"].max() <= hi


def test_source_ids(dr4, rng):
    root, df, _ = dr4
    ids = df["source_id"].sample(25, seed=1).to_list()
    lf = scan_gaia_dr4(root, source_ids=ids + [12345])  # one id that does not exist
    out = lf.collect()
    assert sorted(out["source_id"].to_list()) == sorted(ids)
    assert _n_files(lf) < sum(len(r.files()) for r in g4.find_regions(root))
    regions = g4.regions_for_source_ids(g4.find_regions(root), ids)
    assert set(out["region"]) <= {r.name for r in regions}


# -------------------------------------------------------------- selections --


def _brute(df, mask):
    return sorted(df.filter(mask)["source_id"].to_list())


@pytest.mark.parametrize(
    "cone",
    [(266.4, -28.9, 5.0), (10.0, 41.0, 12.0), (0.5, 0.0, 3.0), (100.0, 89.0, 4.0), (45, -60, 0.5)],
)
def test_cone(dr4, cone):
    root, df, _ = dr4
    lf = scan_gaia_dr4(root, cone=cone)
    got = sorted(lf.collect()["source_id"].to_list())
    assert got == _brute(df, ap.in_cone("ra", "dec", *cone))
    assert _n_files(lf) < sum(len(r.files()) for r in g4.find_regions(root))


def test_polygon_icrs_and_wrap(dr4):
    root, df, _ = dr4
    poly = [(30, -10), (80, -15), (70, 25), (40, 20)]
    got = sorted(scan_gaia_dr4(root, polygon=poly).collect()["source_id"].to_list())
    assert got == _brute(df, ap.in_polygon(poly, "ra", "dec"))

    # across ra = 0: negative longitudes switch to (-180, 180]
    poly = [(-20, -20), (15, -20), (15, 10), (-20, 10)]
    got = sorted(scan_gaia_dr4(root, polygon=poly).collect()["source_id"].to_list())
    ra180 = pl.when(pl.col("ra") > 180).then(pl.col("ra") - 360).otherwise(pl.col("ra"))
    expected = _brute(df, ap.in_polygon(poly, ra180, "dec"))
    assert got == expected and len(got) > 0


def _in_frame_box(matrix, box, wrap180=True):
    rot = ap.rotate("ra", "dec", matrix, wrap180=wrap180)
    lon, lat = rot.struct.field("lon"), rot.struct.field("lat")
    return lon.is_between(box[0], box[1]) & lat.is_between(box[2], box[3])


@pytest.mark.parametrize(
    "frame, box",
    [
        (GD1_KOPOSOV10, (-60.0, 10.0, -4.0, 3.0)),
        (ICRS_TO_GALACTIC, (-30.0, 30.0, -5.0, 5.0)),  # across l = 0, in the dense band
        (ICRS_TO_GALACTIC, (0.0, 360.0, 80.0, 90.0)),  # polar cap, all longitudes
        ((30.0, 50.0, 120.0, 10.0), (-90.0, 90.0, -2.0, 2.0)),  # frame from a pole
    ],
)
def test_box_in_rotated_frame(dr4, frame, box):
    root, df, _ = dr4
    lf = scan_gaia_dr4(root, box=box, frame=frame)
    got = sorted(lf.collect()["source_id"].to_list())
    m = frame if np.shape(frame) == (3, 3) else frame_from_pole(*frame)
    expected = _brute(df, _in_frame_box(m, box, wrap180=box[0] < 0))
    assert got == expected and len(got) > 0


def test_polygon_in_frame_equals_rotated_in_polygon(dr4):
    root, df, _ = dr4
    poly = [(-40, -3), (0, -6), (20, 2), (-10, 5)]
    got = sorted(
        scan_gaia_dr4(root, polygon=poly, frame=GD1_KOPOSOV10).collect()["source_id"].to_list()
    )
    rot = ap.rotate("ra", "dec", GD1_KOPOSOV10, wrap180=True)
    expected = _brute(df, ap.in_polygon(poly, rot.struct.field("lon"), rot.struct.field("lat")))
    assert got == expected and len(got) > 0


def test_inexact_is_pixel_superset(dr4):
    root, df, _ = dr4
    cone = (120.0, 10.0, 6.0)
    exact = set(scan_gaia_dr4(root, cone=cone).collect()["source_id"].to_list())
    loose = scan_gaia_dr4(root, cone=cone, exact=False).select("source_id").collect()
    assert exact < set(loose["source_id"].to_list())
    # only sources in order-8 pixels that may touch the cone
    pix = g4.selection_pixels(g4.find_regions(root), cone=cone)
    assert set((loose["source_id"] // 2**43).to_list()) <= set(pix.tolist())


def test_range_merging_is_superset(dr4):
    root, df, _ = dr4
    box = (-60.0, 10.0, -4.0, 3.0)
    a = scan_gaia_dr4(root, box=box, frame=GD1_KOPOSOV10, max_ranges=1).collect()
    b = scan_gaia_dr4(root, box=box, frame=GD1_KOPOSOV10, prune_source_id=False).collect()
    assert a.sort("source_id").equals(b.sort("source_id"))
    pix = np.array([1, 2, 3, 7, 8, 20, 21, 50])
    r = g4._source_id_ranges(pix, 2)
    assert len(r) == 2
    assert r[0][0] == 1 << 43 and r[-1][1] == (51 << 43) - 1


def test_selection_and_source_ids_combine(dr4):
    root, df, _ = dr4
    cone = (266.4, -28.9, 8.0)
    inside = scan_gaia_dr4(root, cone=cone).collect()["source_id"].to_list()
    outside = df.filter(~ap.in_cone("ra", "dec", *cone))["source_id"].head(5).to_list()
    out = scan_gaia_dr4(root, cone=cone, source_ids=inside[:5] + outside).collect()
    assert sorted(out["source_id"].to_list()) == sorted(inside[:5])


def test_empty_selection_keeps_schema(dr4):
    root, df, _ = dr4
    out = scan_gaia_dr4(root, regions=["0"], cone=(180, 60, 1)).collect()
    assert out.height == 0
    assert out.columns == scan_gaia_dr4(root).collect_schema().names()


def test_region_pruning_is_conservative(dr4):
    # every region holding a selected source is kept
    root, df, _ = dr4
    regions = g4.find_regions(root)
    for cone in [(30, 30, 20), (300, -70, 15), (180, 0, 40)]:
        kept = {r.name for r in g4.select_regions(regions, cone=cone)}
        need = scan_gaia_dr4(root, cone=cone, prune_source_id=False).collect()["region"]
        assert set(need.to_list()) <= kept
        assert len(kept) < len(regions)


def test_argument_checks(dr4):
    root, _, _ = dr4
    with pytest.raises(ValueError):
        scan_gaia_dr4(root, cone=(0, 0, 1), box=(0, 1, 0, 1))
    with pytest.raises(ValueError):
        scan_gaia_dr4(root, cone=(0, 0, 1), frame=GD1_KOPOSOV10)
    with pytest.raises(ValueError):
        scan_gaia_dr4(root, box=(0, 1, 0, 1), frame=np.eye(2))
    with pytest.raises(ValueError):
        scan_gaia_dr4(root, box=(1, 0, 0, 1))
    with pytest.raises(FileNotFoundError):
        scan_gaia_dr4(root.parent)
