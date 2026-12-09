# Galactic dynamics

`astro_polars.galactic` turns observables into Galactocentric positions and
velocities; `astro_polars.dynamics` adds the `df.galactic` namespace, whose
`calc` method derives kinematic and dynamical quantities (angular momenta,
energies, actions, orbit extent) with their dependencies resolved
automatically. Energies and actions use [AGAMA](https://github.com/GalacticDynamics-Oxford/Agama).

```python
import polars as pl
import astro_polars  # registers df.sky, df.galactic, ...
from astro_polars.surveys import gaia

lf = pl.scan_parquet("gaia_dr3_rvs/*.parquet")
lf = gaia.process(lf, correct_rv=True, zero_point="L21")   # l, b, pml, pmb, X..vZ, R, vphi, ...
lf = lf.filter(gaia.dodd23_quality())
lf = lf.galactic.calc(["E", "Lz", "Lp", "JR", "Jz", "Jphi", "circ", "ecc"])
df = lf.collect()
```

`calc` starts from whatever is already there: Galactocentric `X, Y, Z, vX,
vY, vZ`, or the observables `ra, dec, pmra, pmdec, radial_velocity` with
`distance` (kpc) or `parallax` (mas, inverted). Map other column names with
`columns={"radial_velocity": "rv_corrected"}`. Columns that already exist are
reused, internal helper columns (names starting with `_`) are dropped, and
the potential is loaded only if a requested quantity needs it.

Reused columns keep the solar parameters and potential they were made with:
`solar=` and `potential=` only act on what the call computes. On a DataFrame,
`calc` warns when an existing column is not what the call itself would compute
from the other columns (`X` ... `vZ` made with another Sun, an `E` from another
potential, a column of yours that happens to be called `R` or `Lz`). The check
uses the first rows; LazyFrames are not checked.

`overwrite=True` recomputes the requested quantities and, with them, the
stored columns they are built on that depend on the potential (`Epot`, `E`,
...) or on anything else the call recomputes, so one call never mixes old and
new values:

```python
out = out.galactic.calc(["E", "ecc"], potential=other, overwrite=True)  # new Epot, E, peri, apo
```

Stored `X` ... `vZ` are only rebuilt when they are requested themselves,
because `calc` cannot know which distance or (corrected) radial velocity
column they were made from. To change the Sun, list them together with what
you need from them, or start again from the observables:

```python
names = ["X", "Y", "Z", "vX", "vY", "vZ", "Lz", "E"]
out = out.galactic.calc(names, solar=sun, potential=pot, overwrite=True)
```

`calc` warns about existing columns that are built on recomputed ones and were
not listed (they would no longer match).

Reuse goes by name, so a column of yours called like a quantity is taken for
it: a photometric `r` or `Y` band next to the astrometry would be used as the
Galactocentric radius or `Y`. Rename such columns before calling `calc` (on a
DataFrame the warning above reports them).

## Simulations and mocks: use their frame and potential

Energies, angular momenta and actions are only conserved along an orbit in the
frame the orbit lives in and the potential it was integrated in. Sky
coordinates made with astropy's default `Galactocentric` frame or with AGAMA's
`getGalacticFromGalactocentric` need

```python
from astro_polars.galactic import SolarParameters

sun = SolarParameters.astropy()  # R0 = 8.122, z0 = 0.0208, v_sun = (12.9, 245.6, 7.78)
out = df.galactic.calc(["E", "Lz", "JR"], solar=sun, potential=sim_potential)
```

`SolarParameters.from_astropy(frame)` reads any astropy `Galactocentric`
frame and `SolarParameters.from_sun(R0, (vX, vY, vZ), z0)` takes the Sun's
total velocity. Reading such data with the package default Sun instead makes
`E` wander by up to ~1000 (km/s)^2 and `Lz` by tens of kpc km/s along a halo
orbit that conserves both. An `agama.Potential` given to `calc` must work in
kpc and km/s (`agama.setUnits(length=1, velocity=1, mass=1)`). AGAMA's sky
functions give proper motions as velocity over distance (km/s/kpc): divide
them by 4.74047 to get mas/yr.

## Frame and sign conventions

- Galactocentric frame as astropy's `Galactocentric`: right-handed, Sun at
  `X ~ -R0` (and `Z = z0`), `Y` towards `l = 90 deg`, `Z` to the North
  Galactic Pole.
- Default solar parameters (`galactic.SolarParameters`): `R0 = 8.2 kpc`,
  `z0 = 0`, `vcirc = 232.8 km/s` (McMillan 2017), `(U, V, W) = (11.1,
  12.24, 7.25) km/s` (Schoenrich et al. 2010). Pass `solar=` to any function
  or change the default with `galactic.set_default_solar(R0=8.122)`.
- `vphi` (alias `vT`) is positive along Galactic rotation; `L = -(r x v)`,
  so `Lz = R vphi > 0` for disc orbits.
- `Jphi`, `thetaphi` and `Omegaphi` use the same orientation, so `Jphi = Lz`
  in axisymmetric potentials (AGAMA's raw `Jphi` has the opposite sign in this
  frame).
- `phi = atan2(Y, X)` in degrees; the Sun is at 180.
- Units: kpc, km/s, mas/yr; energies in (km/s)^2, actions in kpc km/s,
  frequencies in km/s/kpc.

## Quantities

`astro_polars.dynamics.available()` returns the full table. Main entries:

| Group | Names |
|---|---|
| Observed | `distance`, `l`, `b`, `pml`, `pmb`, `v_l`, `v_b`, `vtan`, `distance_modulus` |
| Phase space | `X`, `Y`, `Z`, `vX`, `vY`, `vZ` |
| Cylindrical, spherical | `R`, `phi`, `vR`, `vphi`, `r`, `vr`, `vtheta`, `vt`, `v_toomre` |
| Angular momentum | `Lx`, `Ly`, `Lz`, `L`, `Lp` |
| Energy (potential) | `Ekin`, `Epot`, `E`, `EJ` (Jacobi energy) |
| Orbit extent (potential) | `peri`, `apo`, `ecc`, `RcircE`, `RcircL`, `Tcirc`, `Lcirc`, `circ` |
| Actions (potential) | `JR`, `Jz`, `Jphi`, `Jtot`, `Jdiamond`, `Jphi_Jtot`, `sqrt_JR`, `sqrt_Jz`, `sqrt_Jphi`, `sqrt_Lz` |
| Angles, frequencies (potential) | `thetaR`, `thetaz`, `thetaphi`, `OmegaR`, `Omegaz`, `Omegaphi` |

Names from polars_astro are accepted and added under that name too:
`U` (= `Epot`), `ke` (`Ekin`), `En` (`E`), `vT` (`vphi`), `Lcirc_E`
(`Lcirc`), `AR, Az, Aphi` (angles), `FreqR, Freqz, Freqphi` (frequencies),
`distance_mod_mag` (`distance_modulus`).

`peri` and `apo` come from AGAMA's `Rperiapo(E, L)`: exact in spherical
potentials and an approximation for orbits far from the plane in flattened
ones. When angles or frequencies are requested, actions, angles and
frequencies come from a single call to the action finder.

## Potentials

```python
from astro_polars import dynamics

lf.galactic.calc("E", potential="McMillan17")       # a potential shipped with AGAMA
lf.galactic.calc("E", potential="my_model.ini")     # any AGAMA .ini file
dynamics.set_default_potential("MWPotential2014")   # default for later calls
model = dynamics.GalaxyModel("Cautun20", interp=True)  # interpolated (faster) actions
lf.galactic.calc(["JR", "Jz"], potential=model)
```

The default is `Cautun20` (Cautun et al. 2020). Names are looked up in
`$AGAMA_DATA`, `~/.config/agama` and AGAMA's `data` folder. Loading a
potential from a file sets AGAMA's units to kpc, km/s and solar masses.
Models are cached, so the action finder is built once per potential.

AGAMA runs in parallel (OpenMP) inside each Polars batch; quantities that
need it work on lazy frames and on the streaming engine.

## Jacobi energy in barred potentials

`EJ` is the Jacobi energy `E - Omega_p * Lz`, the quantity conserved along
orbits in a potential whose figure (a bar) rotates at a constant pattern
speed `Omega_p`. Without a bar it equals `E`.

```python
import agama

agama.setUnits(length=1, velocity=1, mass=1)
bar = agama.Potential(type="Ferrers", mass=1e10, scaleRadius=4, axisRatioY=0.4,
                      axisRatioZ=0.3, rotation=[[0, 0.4], [1, 0.4 - 39]])
pot = agama.Potential(dynamics.load_potential("McMillan17"), bar)

dynamics.pattern_speed(pot)                     # 39.0 km/s/kpc
snap.galactic.calc(["E", "EJ"], potential=pot, time=t_snapshot)
```

- The pattern speed is read from AGAMA's `rotation` modifier: each component
  of the potential that rotates is found and its rotation rate measured at
  `time` (from the azimuthal phase of the potential, so a bar that also grows
  with AGAMA's `scale` modifier is fine). Components rotating at different
  speeds, or rotating about a tilted or shifted axis, raise an error.
- `time` (AGAMA time units, kpc/(km/s) = 0.978 Gyr) is the time of the
  snapshot. `Epot`, `E` and `EJ` evaluate the potential at that time, which
  matters because the bar has moved. Give each snapshot its own `time`.
- The sign follows `Lz`: positive for a bar rotating with the Galaxy. In this
  frame the Galaxy rotates clockwise seen from the North Galactic Pole, so a
  Milky Way bar has a negative rate in AGAMA's own (anticlockwise) convention,
  as in `rotation=[[0, psi0], [1, psi0 - 39]]` above.
- For a static bar with orbits integrated in a rotating frame
  (`agama.orbit(..., Omega=W)`), pass the speed yourself:
  `calc("EJ", potential=static_bar, pattern_speed=-W)`. An explicit
  `pattern_speed` always overrides the one read from the potential.

## Reflex motion and GSR velocities

```python
lf.galactic.reflex_correct()                # pmra_gsr, pmdec_gsr
lf.galactic.reflex_correct(distance=10.0)   # one distance for every star, e.g. a stream
lf.galactic.vgsr()                          # line-of-sight velocity in the GSR
lf.galactic.to_observed()                   # Galactocentric -> ra, dec, distance, PMs, RV
```
