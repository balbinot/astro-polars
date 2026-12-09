# Changelog

## Unreleased

- `io.gaia_dr4`: read Gaia DR4 tables in their HEALPix region layout (`region=<name>/sector_NNN/*.parquet`). `scan_gaia_dr4` prunes regions from their names (no lookup CSV needed), then files and row groups through `source_id` ranges of order-8 pixels, then applies the exact cut, for a cone, an ICRS polygon, or a polygon or box in a rotated frame (matrix or pole and origin), and for lists of `source_id`. Helpers: `decode_region`, `encode_region`, `region_source_id_range`, `find_regions`, `regions_for_source_ids`, `select_regions`, `selection_pixels`. Tested on a synthetic tree in the DR4 layout only.
- `in_polygon` accepts expressions as well as column names for `x` and `y`.

Audit of energies and angular momenta (`df.galactic.calc`) against astropy, AGAMA and potentials written out in numpy. The formulas, units, signs and column order are right; the problems were in what gets reused:

- `calc(..., overwrite=True)` only recomputed the requested names, on top of stored intermediate columns: after `calc("E", potential=A)`, `calc("E", potential=B, overwrite=True)` kept the `Epot` of A and returned the old energy. `overwrite=True` now also recomputes the stored columns the targets are built on that depend on the potential, or on anything else the call recomputes. Its result no longer depends on the order of the names (`["Lz", "X"]` used the old `X` for `Lz`). Stored `X` ... `vZ` are still only rebuilt when requested (the distance and radial velocity columns they were made from are not known), and `calc` warns about existing columns built on recomputed ones that were not requested.
- Without `overwrite`, `solar=` and `potential=` are silently ignored for columns that already exist (e.g. after `surveys.gaia.process`). `calc` on a DataFrame now warns when an existing column is not what the call would compute: `X` ... `vZ` made with another Sun (compared with the observables; velocities across the line of sight only, so a corrected radial velocity is fine), energies and actions from another potential, positions and velocities from two different Suns, or a column of the user's that shares a name (`R`, `Lz`, `E`, ...) but not the definition.
- Helper columns kept with `keep_intermediate=True` are no longer reused by later calls (a kept `_gcpos` carried the old Sun; a kept `_aa` without angles made `calc("thetaR")` fail).
- `SolarParameters.astropy()` (the default frame of astropy and of AGAMA), `SolarParameters.from_astropy(frame)` and `SolarParameters.from_sun(R0, v_sun, z0)`. The package default Sun is another frame; using it on mocks made with those defaults makes `E` wander by up to ~1000 (km/s)^2 and `Lz` by tens of kpc km/s along an orbit.
- Quantities from the potential (`Epot`, `E`, actions, `peri`, ...) are null where an input is null; they were NaN, unlike `Lz` and the other expression quantities.
- Tests: energies in a triaxial potential (catches any X/Y/Z mix-up), and, with AGAMA, `E`, `Lz` and actions against direct AGAMA calls and astropy's `Galactocentric`, and conservation along an `agama.orbit` taken through the sky with astropy and with AGAMA's own coordinate functions.

Fixes from an audit against astropy, healpy, matplotlib and the papers:

- `surveys.gaia.estimate_grvs` added the polynomial to G instead of G_RP (Gaia Collaboration 2018, Eqs. 2 and 3 give `G_RVS - G_RP`), so estimates were too faint by `G - G_RP` (0.1 to 1.7 mag).
- `crossmatch`, `find_duplicates` and `remove_duplicates` no longer fail on null, NaN or infinite coordinates; those rows never match and stay in groups of one.
- `healpix_index` returns null for NaN or infinite coordinates instead of an arbitrary pixel.
- `io.hive.write_partitions` raises when rows have no partition pixel, instead of writing an `hpx32=None` directory that `scan_hive` never reads. `remove_partitions` only removes files of exactly the given tag.
- `remove_duplicates(agg=...)` that aggregates only one of `x`, `y` no longer drops the other; it gets the centroid value.
- `dynamics`: distances from parallax (`calc("distance")`, `from_observed(parallax=...)`) are null for non-positive parallaxes, as in `surveys.gaia.distance_from_parallax`.
- `viz.plot_heatmap(log=True)` accepts `vmin`/`vmax`; `viz.skymap(log=True)` no longer fails when `norm` is also passed.

Second audit pass (edge cases, docs examples, oldest supported dependencies):

- `surveys.gaia.correct_radial_velocity_error` treated a missing `grvs_mag` as 8 mag; the result is now null there.
- `df.galactic.calc(columns=...)` also maps Galactocentric columns (`{"X": "x_gc"}`); before, only the observables were honoured and mapping `X` ... `vZ` failed.
- `crossmatch` failed when `df1` already had a `separation` or `multiplicity` column; that column is now returned as `separation_1` / `multiplicity_1`.
- Longitudes in [0, 360) could come out as exactly 360.0 (group centroids, `rotate`, `from_galactocentric`) for values a rounding error below 0.
- `io.fits.read_fits_table`: integer columns with a `TNULL` marker get nulls instead of the marker value.
- Clearer errors: unknown flux unit in `ab_zeropoint`, `tag` with a path separator in `write_partitions`, `skymap(log=True)` with no positive pixel.
- `surveys.euclid.convert_tiles` warns when a tile directory holds more than one catalogue file (their outputs share a tag and replace each other).

- `remove_duplicates` now groups close sources friends-of-friends. The previous nearest-neighbour version could keep close pairs inside triples and quadruples (A=0", C=0.45", B=0.9" kept A and B at 1"). New `priority`/`descending` pick the surviving row, `agg` returns group statistics (`"mean"`, `"median"`, ..., a `{column: statistic}` dict or Polars expressions) with the spherical centroid as position, and `size` adds the group size. New `find_duplicates` labels the groups. Both are on `df.sky`.
- `galactic`: `SolarParameters` (R0, z0, U, V, W, vcirc; settable default), `galactocentric` and `from_galactocentric` (astropy-compatible frame, including the z0 tilt), `heliocentric_cartesian`, `reflex_correct` (proper motions in the Galactic standard of rest, ICRS or Galactic input), `vgsr`.
- `dynamics`: `df.galactic` namespace with `from_observed`, `to_observed`, `reflex_correct`, `vgsr` and `calc`, which resolves dependencies between ~60 quantities (cylindrical and spherical kinematics, angular momenta, energies, actions, angles, frequencies, pericentre, apocentre, eccentricity, circular-orbit radius, period and angular momentum, circularity, action-diamond coordinates) starting from observables or Galactocentric phase space. Potential-based quantities use AGAMA (`dynamics` extra) through `GalaxyModel`, with cached action finders; `available()` lists every quantity, and the names of polars_astro are accepted as aliases.
- `surveys.gaia`: `correct_radial_velocity` (Katz+23, Blomme+23), `correct_radial_velocity_error` (Babusiaux+23), `estimate_grvs`, `extinction` and `deredden` (Gaia Collaboration 2018 coefficients), `dodd23_quality`, `lindegren21_zero_point` (`gaia` extra), `distance_from_parallax` and the `process` pipeline.
- `df.sky.galactic_pm_errors`: Galactic proper-motion errors and correlation from Gaia's covariance.

## 0.2.0 (unreleased)

- `photometry`: `ab_zeropoint` and `AB_ZEROPOINTS` (Jy, mJy, uJy, nJy, nanomaggy), `flux_to_mag` / `mag_to_flux` with numeric, unit-name or per-row zero points, `fluxerr_to_magerr` / `magerr_to_fluxerr`, `flux_color`, `aperture_correction`, `deredden`; `df.phot` namespace (`add_mags`, `add_magerrs`, `add_colors`, `deredden`) that skips entries whose columns are missing.
- `io.hive`: HEALPix hive-partitioned Parquet. `write_partitions` (atomic writes, one file per input and partition), `remove_partitions`, `scan_hive` with cone or pixel pruning, `Manifest` for restartable conversions.
- `io.fits`: `read_fits_table`, FITS binary tables straight to Polars in native byte order (`fits` extra).
- `surveys.euclid`: Euclid MER final-catalogue pipeline as composable steps (`add_mags`, `add_aper_mags`, `add_magerrs`, `add_visto_colors`, `clean`, `horn_cut`, `magnitude_cut`, `transform`), `add_healpix`, and `convert_tiles` from downloaded tiles to a hive dataset.
- Command line: `astro-polars euclid-hive --indir ... --outdir ... [--nside 32] [--force]`.
- `crossmatch` uses a SciPy KD-tree by default (`method="balltree"` keeps the scikit-learn haversine BallTree); scipy is now a declared dependency.
- The `fits` extra installs `numpy<2` on Python 3.9.

## 0.1.0 (not released separately)

First version.

- `sphere`: `angular_separation` (Vincenty, numba), `angsep` and `in_cone` expressions.
- `polygon`: parallel point-in-polygon (`in_polygon`, `pinside`); edges count as inside; open polygons are closed automatically.
- `crossmatch`: sky cross-match with `how="left"|"inner"` and threaded queries; `remove_duplicates` returns the cleaned catalogue.
- `healpix`: `healpix_index` (hpgeom), `degrade`, `gaia_source_id_to_healpix`, `cone_pixels`.
- `coords`: rotations with proper motions and exact error propagation; ICRS/Galactic matrices, `frame_from_pole`, GD-1 frame.
- `robust`: `.robust.nmad()`, `.robust.zscore()`.
- `viz`: streaming `heatmap` on a grid or HEALPix, `healpix_map`, `skymap` (skyproj), `plot_heatmap`, `use_style`, `df.viz` namespace.
- `df.sky` namespace.
