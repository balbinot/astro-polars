"""Galactic dynamics on Polars frames: kinematics, energies, actions, orbits' extent.

The entry point is the ``df.galactic`` / ``lf.galactic`` namespace:

    import astro_polars  # registers the namespaces

    lf = pl.scan_parquet("gaia_rvs.parquet")
    lf = lf.with_columns(distance=1 / pl.col("parallax"))
    out = lf.galactic.calc(["R", "vphi", "Lz", "E", "JR", "Jz", "Jphi", "ecc"]).collect()

`calc` works out which intermediate columns it needs (Galactocentric
positions and velocities from ``ra, dec, distance, pmra, pmdec,
radial_velocity``, then energies, actions, ...), adds them in dependency order
and drops the internal helper columns. ``astro_polars.dynamics.available()``
lists every quantity.

Purely kinematic quantities are plain Polars expressions. Quantities that
need a gravitational potential (energies, actions, angles, frequencies,
pericentre and apocentre, circular orbits) use
[AGAMA](https://github.com/GalacticDynamics-Oxford/Agama), an optional
dependency (``pip install agama``). AGAMA runs in units of kpc, km/s and
solar masses, so energies are in (km/s)^2 and actions in kpc km/s.

Sign conventions are those of `astro_polars.galactic`: ``vphi`` and ``Lz``
are positive for prograde (disc-like) orbits. The azimuthal action, angle and
frequency (``Jphi``, ``thetaphi``, ``Omegaphi``) use the same orientation, so
``Jphi = Lz`` in an axisymmetric potential. AGAMA's own ``Jphi`` has the
opposite sign in this frame.

In a potential with a rotating bar, ``EJ`` is the Jacobi energy
``E - Omega_p Lz``, conserved along orbits in a uniformly rotating potential.
The pattern speed ``Omega_p`` is read from AGAMA potentials built with the
``rotation`` modifier (see `pattern_speed`), or given to `calc`; it follows
the ``Lz`` convention (positive when the bar rotates with the Galaxy). Without
a bar ``EJ`` equals ``E``.
"""

from __future__ import annotations

import os
import warnings
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Iterable, Sequence

import numpy as np
import polars as pl

from . import coords, galactic
from ._utils import require
from .galactic import SolarParameters

__all__ = [
    "DEFAULT_POTENTIAL",
    "GalaxyModel",
    "load_potential",
    "get_model",
    "set_default_potential",
    "pattern_speed",
    "available",
    "calc_exprs",
    "Galactic",
    "ALIASES",
]

#: AGAMA potential used when none is given (Cautun et al. 2020, MNRAS 494, 4291).
DEFAULT_POTENTIAL = "Cautun20"
_default_potential = [DEFAULT_POTENTIAL]

#: Column names of the Galactocentric phase space used by all dynamics quantities.
PHASE_SPACE = ("X", "Y", "Z", "vX", "vY", "vZ")


# =============================================================================
# AGAMA backend
# =============================================================================
def _agama():
    # keep AGAMA quiet unless the user asked for its log
    os.environ.setdefault("LOGLEVEL", "0")
    agama = require("agama")
    return agama


def _potential_search_path() -> list[Path]:
    paths = []
    if os.environ.get("AGAMA_DATA"):
        paths.append(Path(os.environ["AGAMA_DATA"]))
    paths.append(Path.home() / ".config" / "agama")
    try:
        import agama  # noqa: F401

        root = Path(agama.__file__).resolve().parent
        paths += [root / "data", root.parent / "data", root.parent / "agama" / "data"]
    except ImportError:
        pass
    return paths


def load_potential(potential=None):
    """Return an ``agama.Potential``.

    ``potential`` can be an ``agama.Potential`` (returned as is), a path to an
    ``.ini`` file, or the name of a potential shipped with AGAMA (e.g.
    ``"Cautun20"``, ``"McMillan17"``, ``"MWPotential2014"``). Names are
    looked up in ``$AGAMA_DATA``, ``~/.config/agama`` and AGAMA's ``data``
    folder. ``None`` means the current default (`set_default_potential`).

    Before creating a potential from a file, AGAMA's units are set to kpc,
    km/s and solar masses (``agama.setUnits(length=1, velocity=1, mass=1)``),
    the units of the shipped ``.ini`` files.
    """
    if potential is None:
        potential = _default_potential[0]
    if not isinstance(potential, (str, Path)):
        return potential
    agama = _agama()
    name = str(potential)
    candidates = [Path(name)]
    fname = name if name.endswith(".ini") else name + ".ini"
    candidates += [p / fname for p in _potential_search_path()]
    for path in candidates:
        if path.is_file():
            agama.setUnits(length=1, velocity=1, mass=1)
            return agama.Potential(str(path))
    raise FileNotFoundError(
        f"no AGAMA potential {name!r}; looked in: " + ", ".join(str(c) for c in candidates)
    )


@dataclass
class GalaxyModel:
    """A potential plus the cached helpers built from it (action finder, circular orbits).

    Parameters
    ----------
    potential
        Anything `load_potential` accepts, or any object with AGAMA's
        ``Potential`` methods (``potential``, ``force``, ``Rcirc``,
        ``Tcirc``, ``Rperiapo``).
    interp : bool
        Use AGAMA's interpolated action finder (faster, slightly less accurate).
    action_finder
        Optional ready-made action finder (callable like ``agama.ActionFinder``).
    """

    potential: object = None
    interp: bool = False
    action_finder: object = None
    _circular: tuple | None = field(default=None, init=False, repr=False)

    def __post_init__(self):
        self.potential = load_potential(self.potential)

    # -- helpers --------------------------------------------------------------
    def finder(self):
        if self.action_finder is None:
            self.action_finder = _agama().ActionFinder(self.potential, interp=self.interp)
        return self.action_finder

    def circular_table(self, rmin: float = 1e-3, rmax: float = 1e3, n: int = 2000):
        """Energy and angular momentum of circular orbits in the plane, on a log grid in R."""
        if self._circular is None:
            R = np.geomspace(rmin, rmax, n)
            xyz = np.column_stack([R, np.zeros_like(R), np.zeros_like(R)])
            vc = np.sqrt(-R * np.asarray(self.potential.force(xyz))[:, 0])
            E = np.asarray(self.potential.potential(xyz)) + 0.5 * vc**2
            self._circular = (E, R * vc)
        return self._circular

    def pattern_speed(self, time: float = 0.0) -> float:
        """Pattern speed of the rotating part of the potential at ``time``; see `pattern_speed`."""
        return pattern_speed(self, time)

    # -- numpy kernels (N, k) -> arrays ------------------------------------------
    def epot(self, xyz: np.ndarray, time: float = 0.0) -> np.ndarray:
        if time:
            return np.asarray(self.potential.potential(xyz, t=time), dtype=np.float64)
        return np.asarray(self.potential.potential(xyz), dtype=np.float64)

    def actions(self, xv: np.ndarray, angles: bool = False) -> dict[str, np.ndarray]:
        """Actions (and angles, frequencies) in the sign convention of this module."""
        out = {}
        if angles:
            J, theta, omega = self.finder()(xv, actions=True, angles=True, frequencies=True)
        else:
            J = self.finder()(xv)
        J = np.asarray(J, dtype=np.float64).reshape(-1, 3)
        out.update(JR=J[:, 0], Jz=J[:, 1], Jphi=-J[:, 2])
        if angles:
            theta = np.asarray(theta, dtype=np.float64).reshape(-1, 3)
            omega = np.asarray(omega, dtype=np.float64).reshape(-1, 3)
            out.update(
                thetaR=theta[:, 0],
                thetaz=theta[:, 1],
                thetaphi=np.mod(-theta[:, 2], 2 * np.pi),
                OmegaR=omega[:, 0],
                Omegaz=omega[:, 1],
                Omegaphi=-omega[:, 2],
            )
        return out

    def peri_apo(self, EL: np.ndarray) -> dict[str, np.ndarray]:
        pa = np.asarray(self.potential.Rperiapo(EL), dtype=np.float64).reshape(-1, 2)
        return {"peri": pa[:, 0], "apo": pa[:, 1]}

    def rcirc_E(self, E: np.ndarray) -> np.ndarray:
        return np.asarray(self.potential.Rcirc(E=E), dtype=np.float64)

    def rcirc_L(self, L: np.ndarray) -> np.ndarray:
        return np.asarray(self.potential.Rcirc(L=L), dtype=np.float64)

    def tcirc(self, E: np.ndarray) -> np.ndarray:
        return np.asarray(self.potential.Tcirc(E), dtype=np.float64)

    def lcirc(self, E: np.ndarray) -> np.ndarray:
        Ec, Lc = self.circular_table()
        out = np.interp(E, Ec, Lc, left=np.nan, right=np.nan)
        return np.where(np.isfinite(E), out, np.nan)


_models: dict[tuple, GalaxyModel] = {}


def get_model(potential=None, interp: bool = False) -> GalaxyModel:
    """A cached `GalaxyModel` for ``potential`` (a name, path, model or potential object)."""
    if isinstance(potential, GalaxyModel):
        return potential
    key_pot = _default_potential[0] if potential is None else potential
    key = (str(key_pot) if isinstance(key_pot, (str, Path)) else id(key_pot), interp)
    if key not in _models:
        _models[key] = GalaxyModel(key_pot, interp=interp)
    return _models[key]


def set_default_potential(potential) -> None:
    """Set the potential used when ``potential=None`` (a name, path or object)."""
    _default_potential[0] = potential


# -- pattern speed of rotating (barred) potentials -------------------------------------
def _components(pot) -> list:
    """Components of a composite AGAMA potential; modifiers stay with their component."""
    try:
        composite = repr(pot).startswith("CompositePotential")
    except Exception:  # pragma: no cover - exotic objects
        composite = False
    if not composite:
        return [pot]
    out = []
    for i in range(len(pot)):
        out += _components(pot[i])
    return out


def _azimuthal_modes(pot, time: float, mmax: int = 8, nphi: int = 64) -> np.ndarray:
    """Fourier coefficients ``c_m`` (m = 0..mmax) of the potential in azimuth, on rings in z = 0.

    Shape ``(n_radii, mmax + 1)``.
    """
    R = np.geomspace(0.5, 20.0, 8)
    phi = np.arange(nphi) * (2 * np.pi / nphi)
    RR, PP = np.meshgrid(R, phi, indexing="ij")
    xyz = np.column_stack([(RR * np.cos(PP)).ravel(), (RR * np.sin(PP)).ravel(), np.zeros(RR.size)])
    val = np.asarray(pot.potential(xyz, t=time), dtype=np.float64).reshape(RR.shape)
    return np.fft.rfft(val, axis=1)[:, : mmax + 1]


def _rotation_rate(pot, time: float, dt: float = 1e-4) -> float | None:
    """d(psi)/dt of AGAMA's ``rotation`` angle (anticlockwise about +z), or None if axisymmetric.

    Measured from the change of the azimuthal phase of the potential between
    ``time - dt`` and ``time + dt``, so a bar whose amplitude or size changes
    with time (AGAMA's ``scale`` modifier) is measured correctly.
    """
    a = _azimuthal_modes(pot, time - dt)
    b = _azimuthal_modes(pot, time + dt)
    power = (np.abs(a[:, 1:]) * np.abs(b[:, 1:])).sum(axis=0)
    scale = np.abs(a[:, 0]).sum() * np.abs(b[:, 0]).sum()
    if not np.isfinite(power).all() or power.max() <= 1e-20 * max(scale, 1e-300):
        return None
    m = int(np.argmax(power)) + 1
    # Phi(phi, t) = Phi0(phi - psi(t)): c_m picks up exp(-i m psi)
    dphase = np.angle(np.sum(a[:, m] * np.conj(b[:, m])))
    return dphase / m / (2 * dt)


def pattern_speed(potential=None, time: float = 0.0, *, rtol: float = 1e-4) -> float:
    """Pattern speed (km/s/kpc) of the rotating components of an AGAMA potential at ``time``.

    Components built with AGAMA's ``rotation`` modifier (a constant angle,
    ``[[t0, psi0], [t1, psi1], ...]`` or a file) are found in the potential
    (or each component of a composite one) and their rotation rate is
    measured from the potential itself, at ``time`` (AGAMA time units,
    kpc / (km/s) ~ 0.978 Gyr). Returns 0 when nothing rotates.

    The sign follows ``Lz`` in this package: positive for a bar rotating with
    the Galaxy. In the Galactocentric frame used here (the Sun at X < 0 moving
    towards +Y) the Galaxy rotates clockwise seen from the North Galactic
    Pole, so a Milky Way bar has a *negative* rotation rate in AGAMA's own
    convention: ``rotation=[[0, psi0], [1, psi0 - 39]]`` is a pattern speed
    of +39 km/s/kpc here. The same holds for the ``Omega`` argument of
    ``agama.orbit``: the pattern speed here is ``-Omega``.

    Raises ``ValueError`` when components rotate at different speeds (the
    Jacobi energy is then undefined) or when a rotating component is also
    tilted or shifted (rotation about an axis other than Galactic z).
    """
    pot = potential.potential if isinstance(potential, GalaxyModel) else load_potential(potential)
    speeds = []
    for comp in _components(pot):
        name = repr(comp)
        if "Rotating" not in name:
            continue
        outer = name.split("Rotating")[0]
        if "Tilted" in outer or "Shifted" in outer:
            raise ValueError(
                f"rotating component {name!r} is also tilted or shifted; only rotation "
                "about the Galactic z axis is supported: pass pattern_speed= explicitly"
            )
        rate = _rotation_rate(comp, time)
        if rate is not None:
            speeds.append(-rate)
    if not speeds:
        return 0.0
    speeds = np.asarray(speeds)
    if np.ptp(speeds) > rtol * np.abs(speeds).max():
        raise ValueError(
            f"potential components rotate at different pattern speeds {speeds.tolist()}; "
            "the Jacobi energy needs a single one: pass pattern_speed= explicitly"
        )
    return float(speeds.mean())


# =============================================================================
# Quantity registry
# =============================================================================
@dataclass(frozen=True)
class _Quantity:
    name: str
    requires: tuple[str, ...]
    build: Callable[[_Context], pl.Expr]
    doc: str
    potential: bool = False


_REGISTRY: dict[str, _Quantity] = {}

#: Alternative names accepted by `calc` (names used in the original polars_astro).
ALIASES = {
    "U": "Epot",
    "ke": "Ekin",
    "En": "E",
    "vT": "vphi",
    "Lcirc_E": "Lcirc",
    "AR": "thetaR",
    "Az": "thetaz",
    "Aphi": "thetaphi",
    "FreqR": "OmegaR",
    "Freqz": "Omegaz",
    "Freqphi": "Omegaphi",
    "distance_mod_mag": "distance_modulus",
}


class _Context:
    def __init__(
        self, solar, potential, interp, columns, full_angles, time=0.0, pattern_speed=None
    ):
        self.solar = galactic._solar(solar)
        self._potential = potential
        self._interp = interp
        self._columns = columns
        self.full_angles = full_angles
        self.time = float(time)
        self._pattern_speed = pattern_speed

    @property
    def pattern_speed(self) -> float:
        if self._pattern_speed is None:
            self._pattern_speed = self.model.pattern_speed(self.time)
        return float(self._pattern_speed)

    def col(self, name: str) -> pl.Expr:
        return pl.col(self._columns.get(name, name))

    @property
    def model(self) -> GalaxyModel:
        return get_model(self._potential, self._interp)


def _quantity(name: str, requires: Sequence[str], potential: bool = False):
    def deco(fn):
        _REGISTRY[name] = _Quantity(
            name, tuple(requires), fn, (fn.__doc__ or "").strip(), potential
        )
        return fn

    return deco


def _numpy_map(
    ctx: _Context, cols: Sequence[str], fn: Callable[[np.ndarray], object], dtype
) -> pl.Expr:
    """Apply ``fn`` to an ``(N, len(cols))`` float array built from columns ``cols``.

    ``fn`` returns a 1-D array, or a dict of 1-D arrays for a struct ``dtype``.
    """

    def run(s: pl.Series) -> pl.Series:
        fields = [s.struct.field(c).cast(pl.Float64) for c in s.struct.fields]
        arr = np.ascontiguousarray(
            np.column_stack([f.to_numpy() for f in fields]), dtype=np.float64
        )
        if len(arr) == 0:
            return pl.Series(s.name, [], dtype=dtype)
        res = fn(arr)
        if isinstance(res, dict):
            out = pl.DataFrame(res).to_struct(s.name)
        else:
            out = pl.Series(s.name, np.asarray(res, dtype=np.float64))
        # a null input gives a null result (not NaN), like the pure-expression quantities
        valid = pl.Series(np.ones(len(arr), dtype=bool))
        for f in fields:
            valid = valid & f.is_not_null()
        if not valid.all():
            out = pl.select(pl.when(valid).then(out).alias(s.name)).to_series()
        return out

    inputs = [ctx.col(c).alias(f"c{i}") for i, c in enumerate(cols)]
    return pl.struct(inputs).map_batches(run, return_dtype=dtype, is_elementwise=True)


def _f(name: str) -> pl.Expr:
    return pl.col(name)


# -- observables -> Galactocentric ----------------------------------------------
@_quantity("distance", ["parallax"])
def _distance(ctx):
    """Heliocentric distance (kpc) as 1/parallax (parallax in mas); null if parallax <= 0."""
    p = ctx.col("parallax")
    return pl.when(p > 0).then(1.0 / p)


@_quantity("_lb", ["ra", "dec", "pmra", "pmdec"])
def _lb(ctx):
    """Galactic l, b, pml, pmb (struct)."""
    return coords.rotate_pm(
        ctx.col("ra"), ctx.col("dec"), ctx.col("pmra"), ctx.col("pmdec"), coords.ICRS_TO_GALACTIC
    )


@_quantity("l", ["_lb"])
def _l(ctx):
    """Galactic longitude (deg)."""
    return _f("_lb").struct.field("lon")


@_quantity("b", ["_lb"])
def _b(ctx):
    """Galactic latitude (deg)."""
    return _f("_lb").struct.field("lat")


@_quantity("pml", ["_lb"])
def _pml(ctx):
    """Proper motion in Galactic longitude, including cos(b) (mas/yr)."""
    return _f("_lb").struct.field("pmlon")


@_quantity("pmb", ["_lb"])
def _pmb(ctx):
    """Proper motion in Galactic latitude (mas/yr)."""
    return _f("_lb").struct.field("pmlat")


@_quantity("_gcpos", ["ra", "dec", "distance"])
def _gcpos(ctx):
    """Galactocentric X, Y, Z (struct)."""
    return galactic.galactocentric(
        ctx.col("ra"), ctx.col("dec"), ctx.col("distance"), None, None, None, ctx.solar
    )


@_quantity("_gcvel", ["ra", "dec", "distance", "pmra", "pmdec", "radial_velocity"])
def _gcvel(ctx):
    """Galactocentric X, Y, Z, vX, vY, vZ (struct)."""
    return galactic.galactocentric(
        ctx.col("ra"),
        ctx.col("dec"),
        ctx.col("distance"),
        ctx.col("pmra"),
        ctx.col("pmdec"),
        ctx.col("radial_velocity"),
        ctx.solar,
    )


def _field_of(struct_name: str, field_name: str) -> Callable[[_Context], pl.Expr]:
    return lambda ctx: _f(struct_name).struct.field(field_name)


for _c in ("X", "Y", "Z"):
    _REGISTRY[_c] = _Quantity(
        _c, ("_gcpos",), _field_of("_gcpos", _c), f"Galactocentric {_c} (kpc)."
    )
for _c in ("vX", "vY", "vZ"):
    _REGISTRY[_c] = _Quantity(
        _c, ("_gcvel",), _field_of("_gcvel", _c), f"Galactocentric {_c} (km/s)."
    )


# -- spherical and cylindrical -------------------------------------------------------
@_quantity("r", ["X", "Y", "Z"])
def _r(ctx):
    """Galactocentric spherical radius (kpc)."""
    return (ctx.col("X") ** 2 + ctx.col("Y") ** 2 + ctx.col("Z") ** 2).sqrt()


@_quantity("R", ["X", "Y"])
def _R(ctx):
    """Galactocentric cylindrical radius (kpc)."""
    return (ctx.col("X") ** 2 + ctx.col("Y") ** 2).sqrt()


@_quantity("phi", ["X", "Y"])
def _phi(ctx):
    """Galactocentric azimuth atan2(Y, X) in degrees (the Sun is at 180)."""
    return pl.arctan2(ctx.col("Y"), ctx.col("X")).degrees()


@_quantity("vr", ["X", "Y", "Z", "vX", "vY", "vZ", "r"])
def _vr(ctx):
    """Galactocentric spherical radial velocity (km/s)."""
    return (
        ctx.col("X") * ctx.col("vX") + ctx.col("Y") * ctx.col("vY") + ctx.col("Z") * ctx.col("vZ")
    ) / ctx.col("r")


@_quantity("vR", ["X", "Y", "vX", "vY", "R"])
def _vR(ctx):
    """Galactocentric cylindrical radial velocity (km/s)."""
    return (ctx.col("X") * ctx.col("vX") + ctx.col("Y") * ctx.col("vY")) / ctx.col("R")


@_quantity("vphi", ["X", "Y", "vX", "vY", "R"])
def _vphi(ctx):
    """Azimuthal velocity, positive in the direction of Galactic rotation (km/s)."""
    return (ctx.col("Y") * ctx.col("vX") - ctx.col("X") * ctx.col("vY")) / ctx.col("R")


@_quantity("vtheta", ["Z", "vX", "vY", "vZ", "X", "Y", "r", "R"])
def _vtheta(ctx):
    """Polar velocity, positive towards the South Galactic Pole (km/s)."""
    return (
        ctx.col("Z") * (ctx.col("X") * ctx.col("vX") + ctx.col("Y") * ctx.col("vY")) / ctx.col("R")
        - ctx.col("R") * ctx.col("vZ")
    ) / ctx.col("r")


@_quantity("vt", ["vtheta", "vphi"])
def _vt(ctx):
    """Galactocentric tangential speed sqrt(vtheta^2 + vphi^2) (km/s)."""
    return (ctx.col("vtheta") ** 2 + ctx.col("vphi") ** 2).sqrt()


@_quantity("v_toomre", ["vphi", "vR", "vZ"])
def _v_toomre(ctx):
    """Speed relative to the local standard of rest, sqrt((vphi - vcirc)^2 + vR^2 + vZ^2) (km/s)."""
    return (
        (ctx.col("vphi") - ctx.solar.vcirc) ** 2 + ctx.col("vR") ** 2 + ctx.col("vZ") ** 2
    ).sqrt()


# -- on the sky ----------------------------------------------------------------------
@_quantity("v_l", ["distance", "pml"])
def _v_l(ctx):
    """Heliocentric tangential velocity along l (km/s)."""
    return galactic.K_PM * ctx.col("distance") * ctx.col("pml")


@_quantity("v_b", ["distance", "pmb"])
def _v_b(ctx):
    """Heliocentric tangential velocity along b (km/s)."""
    return galactic.K_PM * ctx.col("distance") * ctx.col("pmb")


@_quantity("vtan", ["v_l", "v_b"])
def _vtan(ctx):
    """Heliocentric tangential speed (km/s)."""
    return (ctx.col("v_l") ** 2 + ctx.col("v_b") ** 2).sqrt()


@_quantity("distance_modulus", ["distance"])
def _dm(ctx):
    """Distance modulus 5 log10(d / 10 pc) (mag)."""
    return 5.0 * ctx.col("distance").log10() + 10.0


# -- angular momentum and energy -------------------------------------------------------
@_quantity("Lx", ["Y", "Z", "vY", "vZ"])
def _Lx(ctx):
    """Angular momentum x component, L = -(r x v) (kpc km/s)."""
    return ctx.col("Z") * ctx.col("vY") - ctx.col("Y") * ctx.col("vZ")


@_quantity("Ly", ["X", "Z", "vX", "vZ"])
def _Ly(ctx):
    """Angular momentum y component (kpc km/s)."""
    return ctx.col("X") * ctx.col("vZ") - ctx.col("Z") * ctx.col("vX")


@_quantity("Lz", ["X", "Y", "vX", "vY"])
def _Lz(ctx):
    """Angular momentum z component, R * vphi, positive for prograde orbits (kpc km/s)."""
    return ctx.col("Y") * ctx.col("vX") - ctx.col("X") * ctx.col("vY")


@_quantity("L", ["Lx", "Ly", "Lz"])
def _L(ctx):
    """Total angular momentum (kpc km/s)."""
    return (ctx.col("Lx") ** 2 + ctx.col("Ly") ** 2 + ctx.col("Lz") ** 2).sqrt()


@_quantity("Lp", ["Lx", "Ly"])
def _Lp(ctx):
    """Angular momentum perpendicular to Z, sqrt(Lx^2 + Ly^2) (kpc km/s)."""
    return (ctx.col("Lx") ** 2 + ctx.col("Ly") ** 2).sqrt()


@_quantity("Ekin", ["vX", "vY", "vZ"])
def _Ekin(ctx):
    """Kinetic energy per unit mass (km/s)^2."""
    return 0.5 * (ctx.col("vX") ** 2 + ctx.col("vY") ** 2 + ctx.col("vZ") ** 2)


@_quantity("Epot", ["X", "Y", "Z"], potential=True)
def _Epot(ctx):
    """Potential energy per unit mass at ``time`` (km/s)^2."""
    m = ctx.model
    t = ctx.time
    return _numpy_map(ctx, ["X", "Y", "Z"], lambda a: m.epot(a, t), pl.Float64)


@_quantity("E", ["Epot", "Ekin"])
def _E(ctx):
    """Total energy per unit mass (km/s)^2."""
    return ctx.col("Epot") + ctx.col("Ekin")


@_quantity("EJ", ["E", "Lz"], potential=True)
def _EJ(ctx):
    """Jacobi energy E - Omega_p Lz for a rotating (barred) potential; = E without a bar (km/s)^2."""
    om = ctx.pattern_speed
    if om == 0.0:
        return ctx.col("E")
    return ctx.col("E") - om * ctx.col("Lz")


# -- orbit extent and circular orbits ---------------------------------------------------
@_quantity("_periapo", ["E", "L"], potential=True)
def _periapo(ctx):
    """Pericentre and apocentre (struct)."""
    m = ctx.model
    dtype = pl.Struct({"peri": pl.Float64, "apo": pl.Float64})
    return _numpy_map(ctx, ["E", "L"], m.peri_apo, dtype)


@_quantity("peri", ["_periapo"])
def _peri(ctx):
    """Pericentre radius from (E, L) (kpc); exact for spherical potentials."""
    return ctx.col("_periapo").struct.field("peri")


@_quantity("apo", ["_periapo"])
def _apo(ctx):
    """Apocentre radius from (E, L) (kpc); exact for spherical potentials."""
    return ctx.col("_periapo").struct.field("apo")


@_quantity("ecc", ["peri", "apo"])
def _ecc(ctx):
    """Eccentricity (apo - peri) / (apo + peri)."""
    return (ctx.col("apo") - ctx.col("peri")) / (ctx.col("apo") + ctx.col("peri"))


@_quantity("RcircE", ["E"], potential=True)
def _RcircE(ctx):
    """Radius of the circular orbit with energy E (kpc)."""
    m = ctx.model
    return _numpy_map(ctx, ["E"], lambda a: m.rcirc_E(a[:, 0]), pl.Float64)


@_quantity("RcircL", ["L"], potential=True)
def _RcircL(ctx):
    """Radius of the circular orbit with angular momentum L (kpc)."""
    m = ctx.model
    return _numpy_map(ctx, ["L"], lambda a: m.rcirc_L(a[:, 0]), pl.Float64)


@_quantity("Tcirc", ["E"], potential=True)
def _Tcirc(ctx):
    """Period of the circular orbit with energy E (kpc / (km/s), about 0.978 Gyr)."""
    m = ctx.model
    return _numpy_map(ctx, ["E"], lambda a: m.tcirc(a[:, 0]), pl.Float64)


@_quantity("Lcirc", ["E"], potential=True)
def _Lcirc(ctx):
    """Angular momentum of the circular orbit with energy E (kpc km/s)."""
    m = ctx.model
    return _numpy_map(ctx, ["E"], lambda a: m.lcirc(a[:, 0]), pl.Float64)


@_quantity("circ", ["Lz", "Lcirc"])
def _circ(ctx):
    """Circularity Lz / Lcirc(E): +1 prograde circular, -1 retrograde circular."""
    return ctx.col("Lz") / ctx.col("Lcirc")


# -- actions, angles, frequencies -------------------------------------------------------
_ACTIONS = ("JR", "Jz", "Jphi")
_ANGLES = ("thetaR", "thetaz", "thetaphi")
_FREQS = ("OmegaR", "Omegaz", "Omegaphi")


@_quantity("_aa", list(PHASE_SPACE), potential=True)
def _aa(ctx):
    """Actions (and angles and frequencies when needed) from the action finder (struct)."""
    m = ctx.model
    names = _ACTIONS + (_ANGLES + _FREQS if ctx.full_angles else ())
    dtype = pl.Struct({n: pl.Float64 for n in names})
    return _numpy_map(ctx, list(PHASE_SPACE), lambda a: m.actions(a, angles=ctx.full_angles), dtype)


_DOCS = {
    "JR": "Radial action (kpc km/s).",
    "Jz": "Vertical action (kpc km/s).",
    "Jphi": "Azimuthal action, = Lz in axisymmetric potentials (kpc km/s).",
    "thetaR": "Radial angle (rad).",
    "thetaz": "Vertical angle (rad).",
    "thetaphi": "Azimuthal angle, increasing along Galactic rotation (rad).",
    "OmegaR": "Radial frequency (km/s/kpc).",
    "Omegaz": "Vertical frequency (km/s/kpc).",
    "Omegaphi": "Azimuthal frequency, positive for prograde orbits (km/s/kpc).",
}
for _c in _ACTIONS + _ANGLES + _FREQS:
    _REGISTRY[_c] = _Quantity(_c, ("_aa",), _field_of("_aa", _c), _DOCS[_c])


@_quantity("Jtot", ["JR", "Jz", "Jphi"])
def _Jtot(ctx):
    """JR + Jz + |Jphi| (kpc km/s)."""
    return ctx.col("JR") + ctx.col("Jz") + ctx.col("Jphi").abs()


@_quantity("Jdiamond", ["JR", "Jz", "Jtot"])
def _Jdiamond(ctx):
    """(Jz - JR) / Jtot: vertical axis of the action diamond."""
    return (ctx.col("Jz") - ctx.col("JR")) / ctx.col("Jtot")


@_quantity("Jphi_Jtot", ["Jphi", "Jtot"])
def _Jphi_Jtot(ctx):
    """Jphi / Jtot: horizontal axis of the action diamond."""
    return ctx.col("Jphi") / ctx.col("Jtot")


def _signed_sqrt(e: pl.Expr) -> pl.Expr:
    return e.abs().sqrt() * e.sign()


@_quantity("sqrt_JR", ["JR"])
def _sqrt_JR(ctx):
    """sqrt(JR)."""
    return ctx.col("JR").sqrt()


@_quantity("sqrt_Jz", ["Jz"])
def _sqrt_Jz(ctx):
    """sqrt(Jz)."""
    return ctx.col("Jz").sqrt()


@_quantity("sqrt_Jphi", ["Jphi"])
def _sqrt_Jphi(ctx):
    """sign(Jphi) sqrt(|Jphi|)."""
    return _signed_sqrt(ctx.col("Jphi"))


@_quantity("sqrt_Lz", ["Lz"])
def _sqrt_Lz(ctx):
    """sign(Lz) sqrt(|Lz|)."""
    return _signed_sqrt(ctx.col("Lz"))


del _c


# =============================================================================
# Resolution
# =============================================================================
def available() -> pl.DataFrame:
    """Every quantity `calc` can add: name, inputs, whether it needs a potential, description."""
    rows = [q for n, q in _REGISTRY.items() if not n.startswith("_")]
    return pl.DataFrame(
        {
            "name": [q.name for q in rows],
            "requires": [list(q.requires) for q in rows],
            "potential": [q.potential or _needs_potential(q.name) for q in rows],
            "description": [q.doc for q in rows],
        }
    )


def _needs_potential(name: str) -> bool:
    q = _REGISTRY.get(name)
    if q is None:
        return False
    if q.potential:
        return True
    return any(_needs_potential(r) for r in q.requires)


#: Quantities that change with the solar parameters (and everything built on them).
_SOLAR_ROOTS = ("_gcpos", "_gcvel", "v_toomre")


def _depends_on_solar(name: str) -> bool:
    q = _REGISTRY.get(name)
    if q is None:
        return False
    return name in _SOLAR_ROOTS or any(_depends_on_solar(r) for r in q.requires)


def _plan(
    targets: Sequence[str],
    existing: set[str],
    overwrite: bool,
    pinned: frozenset = frozenset(),
) -> tuple[list[list[str]], list[str]]:
    """Quantities to compute, grouped in waves that only depend on earlier waves.

    Also returns the existing columns that are reused although they depend on
    the solar parameters or the potential and could be recomputed from other
    columns (candidates for being out of date). With ``overwrite`` those are
    recomputed, except the ``pinned`` ones (mapped by the user with ``columns``).
    """
    needed: dict[str, int] = {}  # name -> wave
    missing: dict[str, str] = {}
    reused: list[str] = []
    derivable_cache: dict[str, bool] = {}

    def derivable(name: str, stack: tuple = ()) -> bool:
        """Can ``name`` be computed from the columns present (without using itself)?"""
        if name not in derivable_cache:
            q = _REGISTRY.get(name)
            derivable_cache[name] = (
                q is not None
                and name not in stack
                and all(r in existing or derivable(r, stack + (name,)) for r in q.requires)
            )
        return derivable_cache[name]

    def refreshable(name: str) -> bool:
        return (
            name not in pinned
            and (_depends_on_solar(name) or _needs_potential(name))
            and derivable(name)
        )

    def visit(name: str, stack: tuple, is_target: bool) -> int:
        if name in needed:
            return needed[name]
        if name in existing:
            fresh = refreshable(name)
            if not (overwrite and (is_target or fresh)):
                if fresh and name not in reused:
                    reused.append(name)
                return -1
        q = _REGISTRY.get(name)
        if q is None:
            missing[name] = stack[-1] if stack else name
            return -1
        if name in stack:
            raise ValueError(f"circular dependency: {' -> '.join(stack + (name,))}")
        wave = 1 + max([visit(r, stack + (name,), False) for r in q.requires], default=-1)
        needed[name] = wave
        return wave

    for t in targets:
        visit(t, (), True)
    if missing:
        detail = ", ".join(
            f"{m!r} (needed by {by!r})" if by != m else repr(m) for m, by in missing.items()
        )
        raise ValueError(f"cannot compute: missing column or unknown quantity {detail}")
    waves: list[list[str]] = [[] for _ in range(1 + max(needed.values(), default=-1))]
    for n, w in needed.items():
        waves[w].append(n)
    return waves, reused


def _canonical(names: str | Iterable[str]) -> list[str]:
    names = [names] if isinstance(names, str) else list(names)
    return [ALIASES.get(n, n) for n in names]


def calc_exprs(
    names: str | Iterable[str],
    schema: Iterable[str] = (),
    *,
    solar: SolarParameters | None = None,
    potential=None,
    interp: bool = False,
    columns: dict[str, str] | None = None,
    overwrite: bool = False,
    time: float = 0.0,
    pattern_speed: float | None = None,
) -> list[list[pl.Expr]]:
    """Expressions for `calc`, in waves: apply each list with one ``with_columns``.

    ``schema`` holds the column names already present (they are reused, not
    recomputed). Intermediate columns start with ``_``.
    """
    targets = _canonical(names)
    columns = dict(columns or {})
    existing = set(schema) | set(columns)
    waves, _ = _plan(targets, existing, overwrite, frozenset(columns))
    planned = {n for w in waves for n in w}
    full = any(n in planned for n in _ANGLES + _FREQS)
    ctx = _Context(solar, potential, interp, columns, full, time, pattern_speed)
    return [[_REGISTRY[n].build(ctx).alias(n) for n in w] for w in waves]


@pl.api.register_dataframe_namespace("galactic")
@pl.api.register_lazyframe_namespace("galactic")
class Galactic:
    """Galactocentric coordinates and dynamics on a DataFrame or LazyFrame.

    Distances in kpc, proper motions in mas/yr, velocities in km/s.
    """

    def __init__(self, df: pl.DataFrame | pl.LazyFrame):
        self._df = df

    def calc(
        self,
        quantities: str | Iterable[str],
        *,
        potential=None,
        solar: SolarParameters | None = None,
        columns: dict[str, str] | None = None,
        interp: bool = False,
        overwrite: bool = False,
        keep_intermediate: bool = False,
        time: float = 0.0,
        pattern_speed: float | None = None,
    ):
        """Add derived kinematic and dynamical quantities, with their dependencies.

        Existing columns are reused, so ``calc`` works from observables
        (``ra, dec, distance`` or ``parallax, pmra, pmdec, radial_velocity``)
        or from Galactocentric ``X, Y, Z, vX, vY, vZ``.

        Reused columns keep the solar parameters and the potential they were
        made with: ``solar=`` and ``potential=`` only act on what this call
        computes. After changing either, pass ``overwrite=True``. On a
        DataFrame, a reused column that disagrees with the ``solar`` /
        ``potential`` of this call gives a warning (a LazyFrame is not checked).

        Energies and angular momenta are only conserved along an orbit when
        ``solar`` is the frame the orbit lives in and ``potential`` the one it
        was integrated in. For data made with astropy's or AGAMA's default
        Galactocentric frame use ``solar=SolarParameters.astropy()``.

        Parameters
        ----------
        quantities
            Names from `available` (e.g. ``["R", "vphi", "Lz", "E", "JR"]``);
            the names of the original polars_astro (``U``, ``ke``, ``AR``,
            ``FreqR``, ...) are accepted too, see `ALIASES`.
        potential
            AGAMA potential (name, ``.ini`` path, ``agama.Potential`` or
            `GalaxyModel`); default `DEFAULT_POTENTIAL`. Only loaded if a
            requested quantity needs it.
        solar
            `astro_polars.galactic.SolarParameters`; default the package default.
        columns
            Map from the names used here to your column names, e.g.
            ``{"radial_velocity": "rv_corrected"}`` or ``{"X": "x_gc"}``. Any
            input (``ra``, ``dec``, ``distance``, ``parallax``, ``pmra``,
            ``pmdec``, ``radial_velocity``, ``X`` ... ``vZ``) or quantity
            that you already have under another name can be mapped.
        interp
            Use AGAMA's interpolated action finder.
        overwrite
            Recompute requested quantities that already exist as columns, and
            also the existing columns they are built from that depend on
            ``solar`` or ``potential`` (``X`` ... ``vZ``, ``Epot``, ``E``,
            ``L``, ...) when their own inputs are present. Columns mapped with
            ``columns`` are never recomputed as intermediates.
        keep_intermediate
            Keep helper columns (``_aa``, ``_periapo``, ...) instead of dropping them.
        time
            Time at which a time-dependent potential (e.g. a rotating bar) is
            evaluated for ``Epot``, ``E`` and ``EJ``, in AGAMA time units
            (kpc / (km/s), about 0.978 Gyr). Give the time of the snapshot.
            Other potential quantities (actions, peri/apo, ...) use the
            potential at time 0.
        pattern_speed
            Bar pattern speed for ``EJ`` (km/s/kpc), positive when the bar
            rotates with the Galaxy (the sign of ``Lz``). ``None`` reads it from
            the potential's AGAMA ``rotation`` modifier (0 if nothing rotates,
            and then ``EJ = E``); see `pattern_speed`. Give it explicitly for a
            static bar with orbits integrated in a rotating frame
            (``agama.orbit(..., Omega=W)`` means ``pattern_speed=-W``).
        """
        df = self._df
        names = df.collect_schema().names()
        kwargs = dict(
            solar=solar,
            potential=potential,
            interp=interp,
            columns=columns,
            time=time,
            pattern_speed=pattern_speed,
        )
        waves = calc_exprs(quantities, names, overwrite=overwrite, **kwargs)
        if not overwrite and isinstance(df, pl.DataFrame):
            _warn_if_stale(df, quantities, names, kwargs)
        added: list[str] = []
        for exprs in waves:
            df = df.with_columns(exprs)
            added += [e.meta.output_name() for e in exprs]
        aliases = {a: c for a, c in ALIASES.items() if a in _as_list(quantities)}
        if aliases:
            df = df.with_columns(pl.col(c).alias(a) for a, c in aliases.items())
        if not keep_intermediate:
            drop = [n for n in added if n.startswith("_")]
            if drop:
                df = df.drop(drop)
        return df

    def from_observed(
        self,
        ra: str = "ra",
        dec: str = "dec",
        distance: str | pl.Expr | None = "distance",
        pmra: str | None = "pmra",
        pmdec: str | None = "pmdec",
        radial_velocity: str | None = "radial_velocity",
        *,
        parallax: str | None = None,
        solar: SolarParameters | None = None,
        out: Sequence[str] = PHASE_SPACE,
    ):
        """Add Galactocentric ``X, Y, Z`` (kpc) and ``vX, vY, vZ`` (km/s).

        Give ``parallax`` (mas) instead of ``distance`` to use 1/parallax
        (null for non-positive parallaxes).
        Velocities are skipped when ``pmra``, ``pmdec`` or ``radial_velocity`` is None.
        """
        if parallax is not None:
            p = pl.col(parallax)
            d = pl.when(p > 0).then(1.0 / p)
        else:
            d = distance
        s = galactic.galactocentric(ra, dec, d, pmra, pmdec, radial_velocity, solar)
        nfields = 6 if None not in (pmra, pmdec, radial_velocity) else 3
        return _unpack(self._df, s, PHASE_SPACE[:nfields], out[:nfields])

    def to_observed(
        self,
        X: str = "X",
        Y: str = "Y",
        Z: str = "Z",
        vX: str | None = "vX",
        vY: str | None = "vY",
        vZ: str | None = "vZ",
        *,
        solar: SolarParameters | None = None,
        out: Sequence[str] = ("ra", "dec", "distance", "pmra", "pmdec", "radial_velocity"),
    ):
        """Add ICRS ``ra, dec, distance, pmra, pmdec, radial_velocity`` from Galactocentric columns."""
        s = galactic.from_galactocentric(X, Y, Z, vX, vY, vZ, solar)
        fields = ("ra", "dec", "distance", "pmra", "pmdec", "radial_velocity")
        n = 6 if None not in (vX, vY, vZ) else 3
        return _unpack(self._df, s, fields[:n], out[:n])

    def reflex_correct(
        self,
        lon: str = "ra",
        lat: str = "dec",
        distance: str | float | pl.Expr = "distance",
        pmlon: str = "pmra",
        pmlat: str = "pmdec",
        *,
        solar: SolarParameters | None = None,
        frame: str = "icrs",
        out: Sequence[str] | None = None,
    ):
        """Add proper motions corrected for the solar reflex motion.

        Output names default to ``{pmlon}_gsr, {pmlat}_gsr`` (``pmra_gsr``,
        ``pmdec_gsr``). See `astro_polars.galactic.reflex_correct`.
        """
        out = out or (f"{pmlon}_gsr", f"{pmlat}_gsr")
        s = galactic.reflex_correct(lon, lat, distance, pmlon, pmlat, solar, frame)
        return _unpack(self._df, s, ("pmlon", "pmlat"), out)

    def vgsr(
        self,
        lon: str = "ra",
        lat: str = "dec",
        radial_velocity: str = "radial_velocity",
        *,
        solar: SolarParameters | None = None,
        frame: str = "icrs",
        name: str = "vgsr",
    ):
        """Add the line-of-sight velocity in the Galactic standard of rest."""
        e = galactic.vgsr(lon, lat, radial_velocity, solar, frame)
        return self._df.with_columns(e.alias(name))


def _warn_if_stale(df: pl.DataFrame, quantities, names, kwargs, nrows: int = 32) -> None:
    """Warn when reused columns do not match the solar parameters / potential of this call.

    The reused columns that depend on ``solar`` or the potential are
    recomputed on the first rows and compared with the stored values.
    """
    columns = kwargs.get("columns") or {}
    existing = set(names) | set(columns)
    _, reused = _plan(_canonical(quantities), existing, False, frozenset(columns))
    reused = [n for n in reused if not n.startswith("_")]
    if not reused or df.height == 0:
        return
    head = df.head(nrows)
    stale = []
    for n in reused:
        try:
            fresh = head.galactic.calc(n, overwrite=True, **kwargs)
            a = head[n].cast(pl.Float64).to_numpy()
            b = fresh[n].cast(pl.Float64).to_numpy()
        except Exception:  # e.g. AGAMA missing: nothing to compare with
            continue
        ok = np.isfinite(a) & np.isfinite(b)
        if ok.any() and not np.allclose(a[ok], b[ok], rtol=1e-6, atol=1e-6):
            stale.append(n)
    if stale:
        warnings.warn(
            f"existing column(s) {stale} are reused, but differ from what this call "
            "computes from the other columns with its solar parameters and potential "
            "(were they made with other ones?). Quantities built on them inherit the "
            "stored values: pass overwrite=True to recompute them, or drop the columns.",
            UserWarning,
            stacklevel=3,
        )


def _as_list(x) -> list[str]:
    return [x] if isinstance(x, str) else list(x)


def _unpack(df, struct_expr: pl.Expr, fields: Sequence[str], out: Sequence[str]):
    tmp = "__ap_gal"
    return (
        df.with_columns(struct_expr.alias(tmp))
        .with_columns(pl.col(tmp).struct.field(f).alias(o) for f, o in zip(fields, out))
        .drop(tmp)
    )
