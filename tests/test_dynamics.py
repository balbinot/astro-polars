import numpy as np
import polars as pl
import pytest

import astro_polars  # noqa: F401
from astro_polars import dynamics
from astro_polars.dynamics import GalaxyModel

G = 4.300917270038e-06  # kpc (km/s)^2 / Msun


class Kepler:
    """Point-mass potential with AGAMA's Potential interface (analytic everything)."""

    def __init__(self, mass=1e12):
        self.gm = G * mass

    def potential(self, xyz):
        return -self.gm / np.linalg.norm(np.atleast_2d(xyz), axis=1)

    def force(self, xyz):
        xyz = np.atleast_2d(xyz)
        r = np.linalg.norm(xyz, axis=1)[:, None]
        return -self.gm * xyz / r**3

    def Rcirc(self, E=None, L=None):
        return -self.gm / (2 * np.asarray(E)) if E is not None else np.asarray(L) ** 2 / self.gm

    def Tcirc(self, E):
        a = -self.gm / (2 * np.asarray(E))
        return 2 * np.pi * np.sqrt(a**3 / self.gm)

    def Rperiapo(self, EL):
        E, L = EL[:, 0], EL[:, 1]
        a = -self.gm / (2 * E)
        e = np.sqrt(1 + 2 * E * L**2 / self.gm**2)
        return np.column_stack([a * (1 - e), a * (1 + e)])


class KeplerActions:
    """Kepler actions in AGAMA's convention (Jphi = (r x v)_z)."""

    def __init__(self, gm):
        self.gm = gm

    def __call__(self, xv, actions=True, angles=False, frequencies=None):
        x, v = xv[:, :3], xv[:, 3:]
        L = np.cross(x, v)
        Ltot = np.linalg.norm(L, axis=1)
        E = 0.5 * (v**2).sum(1) - self.gm / np.linalg.norm(x, axis=1)
        J = np.column_stack([self.gm / np.sqrt(-2 * E) - Ltot, Ltot - np.abs(L[:, 2]), L[:, 2]])
        if not angles:
            return J
        om = (-2 * E) ** 1.5 / self.gm
        omega = np.column_stack([om, om, om * np.sign(L[:, 2])])
        theta = np.column_stack([np.full_like(om, 0.5)] * 3)
        return J, theta, omega


@pytest.fixture
def model():
    pot = Kepler()
    return GalaxyModel(pot, action_finder=KeplerActions(pot.gm))


@pytest.fixture
def halo(rng):
    """Bound orbits around a 1e12 Msun point mass."""
    n = 500
    xyz = rng.normal(0, 10, (n, 3))
    v = rng.normal(0, 120, (n, 3))
    return pl.DataFrame(dict(zip(dynamics.PHASE_SPACE, np.hstack([xyz, v]).T)))


def test_kinematics_conventions():
    # the Sun: X < 0, moving towards +Y -> prograde, vphi and Lz positive
    df = pl.DataFrame({"X": [-8.2], "Y": [0.0], "Z": [0.0], "vX": [11.1], "vY": [245.0]})
    df = df.with_columns(vZ=7.25)
    out = df.galactic.calc(["R", "r", "phi", "vR", "vphi", "vT", "Lz", "L", "v_toomre"])
    row = out.row(0, named=True)
    assert row["vphi"] == pytest.approx(245.0) and row["vT"] == row["vphi"]
    assert row["Lz"] == pytest.approx(8.2 * 245.0)
    assert row["phi"] == pytest.approx(180.0)
    assert row["vR"] == pytest.approx(-11.1)  # towards the centre
    assert row["v_toomre"] == pytest.approx(np.sqrt((245 - 232.8) ** 2 + 11.1**2 + 7.25**2))


def test_angular_momentum_is_minus_r_cross_v(halo):
    out = halo.galactic.calc(["Lx", "Ly", "Lz", "L", "Lp", "vr", "vtheta", "vt", "Ekin"])
    x = halo.select("X", "Y", "Z").to_numpy()
    v = halo.select("vX", "vY", "vZ").to_numpy()
    L = -np.cross(x, v)
    np.testing.assert_allclose(out.select("Lx", "Ly", "Lz").to_numpy(), L, rtol=1e-12)
    np.testing.assert_allclose(out["L"], np.linalg.norm(L, axis=1), rtol=1e-12)
    np.testing.assert_allclose(out["Lp"], np.hypot(L[:, 0], L[:, 1]), rtol=1e-12)
    # speed decomposes into radial + tangential
    np.testing.assert_allclose(out["vr"] ** 2 + out["vt"] ** 2, (v**2).sum(1), rtol=1e-10)
    np.testing.assert_allclose(out["Ekin"], 0.5 * (v**2).sum(1), rtol=1e-12)


def test_energy_and_orbit_extent(halo, model):
    out = halo.galactic.calc(
        ["E", "peri", "apo", "ecc", "RcircE", "RcircL", "Tcirc", "Lcirc", "circ"],
        potential=model,
    )
    r = np.linalg.norm(halo.select("X", "Y", "Z").to_numpy(), axis=1)
    v2 = (halo.select("vX", "vY", "vZ").to_numpy() ** 2).sum(1)
    E = 0.5 * v2 - model.potential.gm / r
    np.testing.assert_allclose(out["E"], E, rtol=1e-12)
    bound = out.filter(pl.col("E") < 0)
    assert len(bound) > 100
    rr = np.linalg.norm(bound.select("X", "Y", "Z").to_numpy(), axis=1)
    assert np.all(bound["peri"].to_numpy() <= rr * (1 + 1e-9))
    assert np.all(bound["apo"].to_numpy() >= rr * (1 - 1e-9))
    assert bound["ecc"].is_between(0, 1).all()
    # Kepler: Lcirc(E) = GM / sqrt(-2E); |circ| <= 1
    np.testing.assert_allclose(
        bound["Lcirc"], model.potential.gm / np.sqrt(-2 * bound["E"]), rtol=1e-4
    )
    assert (bound["circ"].abs() <= 1 + 1e-4).all()
    assert "_periapo" not in out.columns


def test_actions_signs_and_aliases(halo, model):
    out = halo.galactic.calc(
        ["JR", "Jz", "Jphi", "Jtot", "Jdiamond", "Lz", "U", "E"], potential=model
    )
    bound = out.filter(pl.col("E") < 0)
    np.testing.assert_allclose(bound["Jphi"], bound["Lz"], rtol=1e-10)
    assert (bound["JR"] >= -1e-9).all() and (bound["Jz"] >= -1e-9).all()
    assert bound["Jdiamond"].is_between(-1, 1).all()
    np.testing.assert_allclose(out["U"], out["Epot"])
    assert "_aa" not in out.columns


def test_angles_and_frequencies_in_one_call(halo, model):
    calls = []
    finder = model.action_finder

    def counting(*a, **k):
        calls.append(k)
        return finder(*a, **k)

    model.action_finder = counting
    out = halo.galactic.calc(["JR", "thetaphi", "Omegaphi", "OmegaR", "E", "Lz"], potential=model)
    assert len(calls) == 1 and calls[0]["angles"]
    # Omegaphi follows the sign of Jphi (prograde positive)
    bound = out.filter(pl.col("E") < 0)
    assert (np.sign(bound["Omegaphi"]) == np.sign(bound["Lz"])).all()
    np.testing.assert_allclose(bound["thetaphi"], 2 * np.pi - 0.5)


def test_calc_from_observables(rng, model):
    n = 50
    df = pl.DataFrame(
        {
            "ra": rng.uniform(0, 360, n),
            "dec": rng.uniform(-60, 60, n),
            "parallax": rng.uniform(0.2, 2, n),
            "pmra": rng.normal(0, 5, n),
            "pmdec": rng.normal(0, 5, n),
            "rv_corr": rng.normal(0, 50, n),
        }
    )
    out = df.lazy().galactic.calc(
        ["Lz", "E", "vtan", "l"], columns={"radial_velocity": "rv_corr"}, potential=model
    )
    assert isinstance(out, pl.LazyFrame)
    out = out.collect()
    ref = df.galactic.from_observed(
        distance=1 / pl.col("parallax"), radial_velocity="rv_corr"
    ).galactic.calc("Lz")
    np.testing.assert_allclose(out["Lz"], ref["Lz"], rtol=1e-12)
    assert {"distance", "X", "vZ", "l", "vtan"} <= set(out.columns)
    assert not any(c.startswith("_") for c in out.columns)


def test_existing_columns_are_reused():
    df = pl.DataFrame({"X": [1.0], "Y": [2.0], "Z": [3.0], "R": [99.0]})
    with pytest.warns(UserWarning, match=r"\['R'\] are kept"):
        assert df.galactic.calc("R")["R"].item() == 99.0
    assert df.galactic.calc("R", overwrite=True)["R"].item() == pytest.approx(np.sqrt(5))


def test_missing_inputs_message():
    with pytest.raises(ValueError, match="radial_velocity"):
        pl.DataFrame({"ra": [1.0], "dec": [1.0], "distance": [1.0]}).galactic.calc("vX")
    with pytest.raises(ValueError, match="nope"):
        pl.DataFrame({"X": [1.0]}).galactic.calc("nope")


def test_available_lists_everything():
    av = dynamics.available()
    names = set(av["name"])
    for n in ("E", "Lz", "JR", "Jz", "Jphi", "peri", "apo", "ecc", "circ", "v_toomre"):
        assert n in names
    assert not any(n.startswith("_") for n in names)
    assert av.filter(pl.col("name") == "JR")["potential"].item()
    assert not av.filter(pl.col("name") == "Lz")["potential"].item()


def test_streaming_engine(halo, model):
    lf = halo.lazy().galactic.calc(["E", "JR"], potential=model)
    a = lf.collect(engine="streaming")
    b = lf.collect()
    np.testing.assert_allclose(a["JR"], b["JR"])


def test_load_potential_errors():
    obj = Kepler()
    assert dynamics.load_potential(obj) is obj
    pytest.importorskip("agama")
    with pytest.raises(FileNotFoundError):
        dynamics.load_potential("no_such_potential_xyz")


# -- with AGAMA ---------------------------------------------------------------------------
def test_agama_milky_way():
    pytest.importorskip("agama")
    m = GalaxyModel("McMillan17")
    sol = astro_polars.galactic.SolarParameters()
    # the Sun and a star on a near-circular disc orbit at 8.2 kpc
    df = pl.DataFrame(
        {"X": [-sol.R0], "Y": [0.0], "Z": [0.0], "vX": [0.0], "vY": [233.0], "vZ": [0.0]}
    )
    out = df.galactic.calc(["E", "JR", "Jz", "Jphi", "Lz", "circ", "peri", "apo"], potential=m)
    row = out.row(0, named=True)
    assert row["E"] < 0
    assert row["Jphi"] == pytest.approx(row["Lz"], rel=1e-6)
    assert row["Jphi"] > 0
    assert row["JR"] < 20 and row["Jz"] < 1
    assert row["circ"] == pytest.approx(1.0, abs=0.02)
    assert row["peri"] <= sol.R0 * 1.001 <= row["apo"] * 1.002


def test_non_positive_parallax_gives_null_distance():
    df = pl.DataFrame({"ra": [10.0] * 3, "dec": [5.0] * 3, "parallax": [2.0, 0.0, -1.0]})
    assert df.galactic.calc("distance")["distance"].to_list() == [0.5, None, None]
    out = df.galactic.from_observed(parallax="parallax", pmra=None)
    assert out["X"].null_count() == 2


def test_columns_maps_phase_space_too():
    df = pl.DataFrame(
        {"x_gc": [3.0], "Y": [4.0], "Z": [0.0], "vx": [1.0], "vY": [2.0], "vZ": [0.0]}
    )
    out = df.galactic.calc(["R", "Lz", "Ekin"], columns={"X": "x_gc", "vX": "vx"})
    assert out["R"].item() == pytest.approx(5.0)
    assert out["Lz"].item() == pytest.approx(4.0 * 1.0 - 3.0 * 2.0)
    assert out["Ekin"].item() == pytest.approx(2.5)


# -- Jacobi energy in rotating (barred) potentials ------------------------------------------
class RotatingBar:
    """Plummer sphere + quadrupole bar, rotating like AGAMA's ``rotation`` modifier.

    AGAMA convention: the figure turns anticlockwise about +z by psi(t) = W t,
    Phi(R, phi, t) = Phi0(R, phi - psi(t)). ``growth`` makes the bar amplitude
    grow linearly with time (AGAMA's ``scale`` modifier).
    """

    def __init__(self, W, growth=0.0, gm=G * 1e11, amp=3e5, name="Rotating MockBar"):
        self.W, self.growth, self.gm, self.amp, self.name = W, growth, gm, amp, name

    def __repr__(self):
        return f"{self.name} (symmetry: Bisymmetric)"

    def potential(self, xyz, t=0.0):
        x, y, z = np.atleast_2d(xyz).T
        psi = self.W * t
        xp = x * np.cos(psi) + y * np.sin(psi)
        yp = -x * np.sin(psi) + y * np.cos(psi)
        r2 = x**2 + y**2 + z**2
        amp = self.amp * (1 + self.growth * t)
        return -self.gm / np.sqrt(r2 + 1.0) - amp * (xp**2 - yp**2) / (r2 + 9.0) ** 2


class Composite:
    """Minimal stand-in for an AGAMA composite potential (repr, len, indexing)."""

    def __init__(self, *parts):
        self.parts = parts

    def __repr__(self):
        return "CompositePotential{ " + ", ".join(repr(p) for p in self.parts) + " }"

    def __len__(self):
        return len(self.parts)

    def __getitem__(self, i):
        return self.parts[i]

    def potential(self, xyz, t=0.0):
        return sum(p.potential(xyz, t=t) for p in self.parts)


class Static(Kepler):
    def potential(self, xyz, t=0.0):
        return super().potential(xyz)


def _leapfrog(pot, xv, dt, nstep, every):
    """Inertial-frame orbit in a time-dependent potential (numerical gradient)."""
    eps = 1e-5
    offs = np.vstack([np.eye(3), -np.eye(3)]) * eps

    def acc(x, t):
        p = pot.potential(x + offs, t=t)
        return -(p[:3] - p[3:]) / (2 * eps)

    x, v, t = xv[:3].copy(), xv[3:].copy(), 0.0
    out = [(t, *x, *v)]
    for i in range(1, nstep + 1):
        v = v + 0.5 * dt * acc(x, t)
        x = x + dt * v
        t += dt
        v = v + 0.5 * dt * acc(x, t)
        if i % every == 0:
            out.append((t, *x, *v))
    return np.array(out)


@pytest.mark.parametrize("growth", [0.0, 2.0])
def test_pattern_speed_read_from_rotating_potential(growth):
    # anticlockwise in AGAMA = retrograde here: AGAMA W = -40 is a pattern speed of +40
    bar = RotatingBar(W=-40.0, growth=growth)
    assert dynamics.pattern_speed(bar) == pytest.approx(40.0, rel=1e-6)
    assert dynamics.pattern_speed(bar, time=0.3) == pytest.approx(40.0, rel=1e-6)
    assert dynamics.pattern_speed(Composite(Static(), bar)) == pytest.approx(40.0, rel=1e-6)
    assert GalaxyModel(Composite(Static(), bar)).pattern_speed() == pytest.approx(40.0, rel=1e-6)
    assert dynamics.pattern_speed(Static()) == 0.0
    # a "Rotating" axisymmetric component has no pattern
    assert dynamics.pattern_speed(RotatingBar(W=-40.0, amp=0.0)) == 0.0


def test_pattern_speed_errors():
    with pytest.raises(ValueError, match="different pattern speeds"):
        dynamics.pattern_speed(Composite(RotatingBar(-40.0), RotatingBar(-20.0)))
    with pytest.raises(ValueError, match="tilted or shifted"):
        dynamics.pattern_speed(RotatingBar(-40.0, name="Tilted Rotating MockBar"))


def test_jacobi_energy_without_bar_is_energy(halo, model):
    out = halo.galactic.calc(["E", "EJ", "Lz"], potential=model)
    assert out["EJ"].to_list() == out["E"].to_list()
    out = halo.galactic.calc(["E", "EJ", "Lz"], potential=model, pattern_speed=30.0)
    np.testing.assert_allclose(out["EJ"], out["E"] - 30.0 * out["Lz"], rtol=1e-12)
    assert dynamics.available().filter(pl.col("name") == "EJ")["potential"].item()


@pytest.mark.parametrize("W", [-40.0, 25.0])
def test_jacobi_energy_conserved_in_rotating_bar(W):
    bar = RotatingBar(W=W)
    # prograde (clockwise, Lz > 0 here) disc-like orbit at R ~ 4 kpc
    xv = np.array([4.0, 0.3, 0.2, 30.0, -250.0, 15.0])
    orbit = _leapfrog(bar, xv, dt=2e-5, nstep=10_000, every=1000)
    E, EJ = [], []
    for t, *ps in orbit:
        df = pl.DataFrame(dict(zip(dynamics.PHASE_SPACE, [[p] for p in ps])))
        row = df.galactic.calc(["E", "EJ"], potential=bar, time=t).row(0, named=True)
        E.append(row["E"])
        EJ.append(row["EJ"])
    E, EJ = np.array(E), np.array(EJ)
    assert np.ptp(E) > 100  # the bar does work on the star...
    assert np.ptp(EJ) < 1e-3 * np.ptp(E)  # ...but the Jacobi energy is conserved


def test_jacobi_energy_uses_time_for_epot():
    bar = RotatingBar(W=-40.0)
    df = pl.DataFrame(
        dict(zip(dynamics.PHASE_SPACE, [[4.0], [1.0], [0.0], [0.0], [-200.0], [0.0]]))
    )
    e0 = df.galactic.calc("Epot", potential=bar)["Epot"].item()
    e1 = df.galactic.calc("Epot", potential=bar, time=0.01)["Epot"].item()
    assert e0 == pytest.approx(bar.potential(np.array([[4.0, 1.0, 0.0]]))[0])
    assert e1 == pytest.approx(bar.potential(np.array([[4.0, 1.0, 0.0]]), t=0.01)[0])
    assert e0 != pytest.approx(e1)


def test_agama_rotating_bar_jacobi_energy():
    agama = pytest.importorskip("agama")
    agama.setUnits(length=1, velocity=1, mass=1)
    disc = agama.Potential(type="MiyamotoNagai", mass=6e10, scaleRadius=3.0, scaleHeight=0.3)
    halo = agama.Potential(type="NFW", mass=8e11, scaleRadius=20.0)
    # the Milky Way rotates clockwise in this frame: a prograde bar has a negative AGAMA rate
    bar = agama.Potential(
        type="Ferrers",
        mass=1e10,
        scaleRadius=4.0,
        axisRatioY=0.4,
        axisRatioZ=0.3,
        rotation=[[0.0, 0.4], [1.0, 0.4 - 40.0]],
    )
    pot = agama.Potential(disc, halo, bar)
    assert dynamics.pattern_speed(pot) == pytest.approx(40.0, rel=1e-5)
    assert dynamics.pattern_speed(agama.Potential(disc, halo)) == 0.0

    ic = np.array([4.0, 0.5, 0.2, 20.0, -190.0, 10.0])
    times, traj = agama.orbit(potential=pot, ic=ic, time=1.0, trajsize=11)
    E, EJ = [], []
    for t, ps in zip(times, traj):
        df = pl.DataFrame(dict(zip(dynamics.PHASE_SPACE, [[p] for p in ps])))
        row = df.galactic.calc(["E", "EJ"], potential=pot, time=t).row(0, named=True)
        E.append(row["E"])
        EJ.append(row["EJ"])
    E, EJ = np.array(E), np.array(EJ)
    assert np.ptp(E) > 100
    assert np.ptp(EJ) < 1e-3 * np.ptp(E)

    # static bar, orbit integrated in a frame rotating with AGAMA's Omega=-40
    static = agama.Potential(
        disc,
        halo,
        agama.Potential(type="Ferrers", mass=1e10, scaleRadius=4.0, axisRatioY=0.4, axisRatioZ=0.3),
    )
    times, traj = agama.orbit(potential=static, ic=ic, time=1.0, trajsize=11, Omega=-40.0)
    df = pl.DataFrame(dict(zip(dynamics.PHASE_SPACE, traj.T)))
    out = df.galactic.calc(["E", "EJ"], potential=static, pattern_speed=40.0)
    assert np.ptp(out["EJ"].to_numpy()) < 1e-3 * max(np.ptp(out["E"].to_numpy()), 1.0)


# -- audit: independent checks of energies and angular momenta -------------------------------
class Triaxial:
    """Triaxial logarithmic halo plus a Miyamoto-Nagai disc, written out in numpy."""

    def potential(self, xyz, t=0.0):
        x, y, z = np.atleast_2d(xyz).T
        halo = 0.5 * 200.0**2 * np.log(1.0 + x**2 + (y / 0.8) ** 2 + (z / 0.6) ** 2)
        disc = -G * 6e10 / np.sqrt(x**2 + y**2 + (3.0 + np.sqrt(z**2 + 0.3**2)) ** 2)
        return halo + disc


def _sky_frame(rng, n=300):
    return pl.DataFrame(
        {
            "ra": rng.uniform(0, 360, n),
            "dec": np.degrees(np.arcsin(rng.uniform(-1, 1, n))),
            "distance": 10 ** rng.uniform(-1, 1.7, n),
            "pmra": rng.normal(0, 2, n),
            "pmdec": rng.normal(0, 2, n),
            "radial_velocity": rng.normal(0, 150, n),
        }
    )


def test_energy_in_a_triaxial_potential(halo):
    # a spherical test potential cannot see a mix-up of X, Y, Z
    pot = Triaxial()
    xv = halo.to_numpy()
    ref = pot.potential(xv[:, :3]) + 0.5 * (xv[:, 3:] ** 2).sum(1)
    shuffled = halo.select("vZ", "Z", "vY", "Y", "vX", "X")
    for frame in (halo, shuffled):
        out = frame.galactic.calc(["E", "Lx", "Ly", "Lz", "L"], potential=GalaxyModel(pot))
        np.testing.assert_allclose(out["E"], ref, rtol=1e-13)
        L = -np.cross(xv[:, :3], xv[:, 3:])
        np.testing.assert_allclose(out.select("Lx", "Ly", "Lz").to_numpy(), L, rtol=1e-12)
        np.testing.assert_allclose(out["L"], np.linalg.norm(L, axis=1), rtol=1e-12)
    renamed = halo.rename({"X": "xg", "vY": "vyg"})
    out = renamed.galactic.calc("E", potential=pot, columns={"X": "xg", "vY": "vyg"})
    np.testing.assert_allclose(out["E"], ref, rtol=1e-13)


def test_null_inputs_give_null_energy(halo, model):
    df = halo.with_columns(pl.when(pl.int_range(pl.len()) % 5 != 0).then(pl.col("Y")).alias("Y"))
    out = df.galactic.calc(["E", "Lz", "JR", "peri"], potential=model)
    for c in ("E", "Lz", "JR", "peri"):
        assert out[c].is_null().to_list() == df["Y"].is_null().to_list(), c
    ok = out.drop_nulls("E")
    ref = halo.galactic.calc("E", potential=model).filter(df["Y"].is_not_null())
    np.testing.assert_allclose(ok["E"], ref["E"])


def _no_warnings():
    import warnings

    ctx = warnings.catch_warnings()
    ctx.__enter__()
    warnings.simplefilter("error", UserWarning)
    return ctx


def test_overwrite_refreshes_potential_quantities(rng):
    sky = _sky_frame(rng)
    a, b = GalaxyModel(Kepler(1e12)), GalaxyModel(Kepler(2e12))
    first = sky.galactic.calc(["E", "ecc"], potential=a)
    want = sky.galactic.calc(["E", "ecc"], potential=b)
    assert not np.allclose(first["E"], want["E"], rtol=1e-3)

    # without overwrite the stored columns win, and that is reported
    with pytest.warns(UserWarning, match=r"\['E'\] are kept"):
        stale = first.galactic.calc("E", potential=b)
    np.testing.assert_allclose(stale["E"], first["E"])
    with pytest.warns(UserWarning, match=r"\['Epot'\] are kept"):
        first.drop("E").galactic.calc("E", potential=b)
    with pytest.warns(UserWarning, match=r"\['E'\] are kept"):
        first.drop("ecc", "peri", "apo").galactic.calc("ecc", potential=b)

    # overwrite: the stored Epot (and E under ecc) follow the potential of the call
    ctx = _no_warnings()
    new = first.drop("ecc", "peri", "apo").galactic.calc("E", potential=b, overwrite=True)
    np.testing.assert_allclose(new["Epot"], want["Epot"], rtol=1e-12)
    np.testing.assert_allclose(new["E"], want["E"], rtol=1e-12)
    new = first.galactic.calc("ecc", potential=b, overwrite=True)
    for c in ("Epot", "E", "peri", "apo", "ecc"):
        np.testing.assert_allclose(new[c], want[c], rtol=1e-12, err_msg=c)
    # consistent reuse is silent
    again = first.galactic.calc(["E", "ecc", "vphi"], potential=a)
    np.testing.assert_allclose(again["E"], first["E"])
    ctx.__exit__(None, None, None)
    # E recomputed, the stored orbit extent built on the old E is not: reported
    with pytest.warns(UserWarning, match=r"\['peri', 'apo', 'ecc'\] are built on"):
        first.galactic.calc("E", potential=b, overwrite=True)


def test_overwrite_keeps_stored_phase_space(rng):
    # the Gaia workflow: X..vZ are made once (here with corrected radial velocities)
    from astro_polars.galactic import SolarParameters
    from astro_polars.surveys import gaia

    n = 200
    sky = _sky_frame(rng, n).with_columns(
        grvs_mag=pl.Series(rng.uniform(8, 14, n)),
        rv_template_teff=pl.Series(rng.uniform(4000, 12000, n)),
    )
    a, b = GalaxyModel(Kepler(1e12)), GalaxyModel(Kepler(2e12))
    out = gaia.process(sky, correct_rv=True)
    plain = gaia.process(sky)
    assert np.abs(out["vX"].to_numpy() - plain["vX"].to_numpy()).max() > 0.1

    ctx = _no_warnings()
    first = out.galactic.calc(["E", "Lz"], potential=a)
    # naming the Sun they were made with is fine too: only the radial velocity column differs
    out.galactic.calc(["E", "Lz"], potential=a, solar=SolarParameters())
    new = first.galactic.calc(["E", "Lz"], potential=b, overwrite=True)
    ctx.__exit__(None, None, None)
    for c in dynamics.PHASE_SPACE:
        assert new[c].equals(out[c]), c
    xv = out.select(dynamics.PHASE_SPACE).to_numpy()
    E = b.potential.potential(xv[:, :3]) + 0.5 * (xv[:, 3:] ** 2).sum(1)
    np.testing.assert_allclose(new["E"], E, rtol=1e-12)


def test_reused_phase_space_is_checked_against_the_sun_of_the_call(rng):
    from astro_polars.galactic import SolarParameters

    sky = _sky_frame(rng)
    sun = SolarParameters.astropy()
    first = sky.galactic.calc(list(dynamics.PHASE_SPACE))  # package default Sun
    want = sky.galactic.calc([*dynamics.PHASE_SPACE, "Lz"], solar=sun)

    with pytest.warns(UserWarning, match=r"\['X', 'Y', 'vX', 'vY'\] are kept"):
        stale = first.galactic.calc("Lz", solar=sun)
    assert not np.allclose(stale["Lz"], want["Lz"], rtol=1e-4)
    # overwrite recomputes Lz, not the stored X..vZ it is built on: still reported
    with pytest.warns(UserWarning, match="are kept"):
        first.galactic.calc("Lz", solar=sun, overwrite=True)
    # same position of the Sun, another velocity
    with pytest.warns(UserWarning, match="'vX'"):
        first.galactic.calc("Lz", solar=SolarParameters(U=9.0))
    # only the height of the Sun differs (20.8 pc)
    with pytest.warns(UserWarning, match="'X'"):
        first.galactic.calc("Lz", solar=SolarParameters(z0=0.0208))
    # positions made with one Sun, velocities computed now with another
    with pytest.warns(UserWarning, match=r"\['X', 'Y', 'Z'\] are kept"):
        sky.galactic.calc(["X", "Y", "Z"], solar=sun).galactic.calc("Lz")
    # a new component next to stored ones made with another Sun, although it does not use them
    with pytest.warns(UserWarning, match=r"\['X'\] are kept"):
        sky.galactic.calc("X").galactic.calc("Z", solar=sun)

    ctx = _no_warnings()
    first.galactic.calc("Lz", solar=SolarParameters())  # the Sun they were made with
    first.galactic.calc("Lz")  # no Sun used in the call: nothing to compare with
    first.cast(pl.Float32).galactic.calc("Lz", solar=SolarParameters())  # float32 storage
    # rebuilt when listed, whatever the order of the names
    for names in ([*dynamics.PHASE_SPACE, "Lz"], ["Lz", *dynamics.PHASE_SPACE]):
        new = first.galactic.calc(names, solar=sun, overwrite=True)
        for c in (*dynamics.PHASE_SPACE, "Lz"):
            np.testing.assert_allclose(new[c], want[c], rtol=1e-12, err_msg=c)
    # columns mapped by the user are theirs: never recomputed, never questioned
    mapped = want.rename({"X": "my_x"}).with_columns(pl.col("my_x") + 1.0)
    out = mapped.galactic.calc("Lz", columns={"X": "my_x"}, solar=sun, overwrite=True)
    ref = want["Y"] * want["vX"] - (want["X"] + 1.0) * want["vY"]
    np.testing.assert_allclose(out["Lz"], ref)
    ctx.__exit__(None, None, None)


def test_rebuilding_phase_space_reports_what_is_left_behind(rng):
    from astro_polars.galactic import SolarParameters

    sky = _sky_frame(rng)
    a = GalaxyModel(Kepler(1e12))
    sun = SolarParameters.astropy()
    names = [*dynamics.PHASE_SPACE, "R", "vphi", "Lz", "E"]
    first = sky.galactic.calc(names, potential=a)
    want = sky.galactic.calc(names, potential=a, solar=sun)

    for frame in (first, first.lazy()):
        with pytest.warns(UserWarning, match="left as they were") as rec:
            frame.galactic.calc(list(dynamics.PHASE_SPACE), solar=sun, overwrite=True)
        text = str(rec[0].message)
        assert all(f"'{c}'" in text for c in ("R", "vphi", "Lz", "Ekin", "Epot", "E"))
        assert "'distance'" not in text and "'X'" not in text

    # E listed with X..vZ: the stored Epot and Ekin under it are recomputed too
    with pytest.warns(UserWarning, match="left as they were") as rec:
        new = first.galactic.calc(
            [*dynamics.PHASE_SPACE, "E"], solar=sun, overwrite=True, potential=a
        )
    assert "'Ekin'" not in str(rec[0].message) and "'Lz'" in str(rec[0].message)
    for c in ("Epot", "Ekin", "E"):
        np.testing.assert_allclose(new[c], want[c], rtol=1e-12, err_msg=c)

    # everything listed: nothing is left behind
    ctx = _no_warnings()
    new = first.galactic.calc(names, solar=sun, potential=a, overwrite=True)
    ctx.__exit__(None, None, None)
    for c in names:
        np.testing.assert_allclose(new[c], want[c], rtol=1e-12, err_msg=c)


def test_columns_that_share_a_name_with_a_quantity_are_reported(rng):
    # photometric bands called r and Y next to the astrometry
    n = 100
    sky = _sky_frame(rng, n).with_columns(
        r=pl.Series(rng.uniform(16, 22, n)), Y=pl.Series(rng.uniform(16, 22, n))
    )
    with pytest.warns(UserWarning, match=r"\['Y'\] are kept"):
        out = sky.galactic.calc("Lz")
    assert out["Y"].equals(sky["Y"])
    with pytest.warns(UserWarning, match="'r'"):
        sky.galactic.calc("vr")
    # renamed: nothing to report, and Lz is the real one
    ctx = _no_warnings()
    clean = sky.rename({"r": "mag_r", "Y": "mag_Y"}).galactic.calc(["Lz", "vr"])
    ctx.__exit__(None, None, None)
    assert not np.allclose(out["Lz"], clean["Lz"])


def test_kept_helper_columns_are_not_trusted(halo, model):
    from astro_polars.galactic import SolarParameters

    m = model
    sky = halo.galactic.to_observed().drop(dynamics.PHASE_SPACE)
    kept = sky.galactic.calc(["X", "JR"], potential=m, keep_intermediate=True)
    assert {"_gcpos", "_gcvel", "_aa"} <= set(kept.columns)

    ctx = _no_warnings()
    # the kept _aa has no angles and frequencies: it is computed again
    out = kept.galactic.calc(["thetaR", "OmegaR"], potential=m)
    assert out["thetaR"].is_not_null().all()
    # recomputing a helper is no reason to rebuild the stored X ... vZ
    new = kept.galactic.calc("E", potential=m, overwrite=True)
    assert new["X"].equals(kept["X"])
    ctx.__exit__(None, None, None)

    # X ... vZ listed with another Sun: rebuilt from the observables, not from the kept helpers
    sun = SolarParameters.astropy()
    with pytest.warns(UserWarning, match=r"\['JR'\] are built on"):
        new = kept.galactic.calc(list(dynamics.PHASE_SPACE), solar=sun, overwrite=True)
    want = sky.galactic.calc(list(dynamics.PHASE_SPACE), solar=sun)
    for c in dynamics.PHASE_SPACE:
        np.testing.assert_allclose(new[c], want[c], rtol=1e-12, err_msg=c)


def test_stored_columns_are_only_checked_against_what_the_call_uses(halo, model, monkeypatch):
    # stored actions (here: not the model's) and a call that needs no potential
    df = halo.with_columns(JR=pl.lit(1.0), Jz=pl.lit(2.0), Jphi=pl.lit(3.0))
    used = []
    get_model = dynamics.get_model
    monkeypatch.setattr(dynamics, "get_model", lambda *a, **k: used.append(a) or get_model(*a, **k))
    ctx = _no_warnings()
    assert df.galactic.calc("Jtot")["Jtot"].to_list() == [6.0] * df.height
    ctx.__exit__(None, None, None)
    assert not used
    with pytest.warns(UserWarning, match="'JR'"):
        df.galactic.calc("Jtot", potential=model)
    assert used
    # a stored Lz without the X ... vZ it was made from, in a call that does not use the Sun
    lz = halo.galactic.to_observed().galactic.calc("Lz").drop(dynamics.PHASE_SPACE)
    ctx = _no_warnings()
    lz.galactic.calc("sqrt_Lz")
    ctx.__exit__(None, None, None)
    # a stored kinematic column that is not what calc computes (another sign convention)
    flipped = halo.with_columns(Lz=pl.col("X") * pl.col("vY") - pl.col("Y") * pl.col("vX"))
    with pytest.warns(UserWarning, match=r"\['Lz'\] are kept"):
        flipped.galactic.calc("sqrt_Lz")


def _astropy_galactocentric(df, **frame):
    u = pytest.importorskip("astropy.units")
    c = pytest.importorskip("astropy.coordinates")
    s = c.SkyCoord(
        ra=df["ra"].to_numpy() * u.deg,
        dec=df["dec"].to_numpy() * u.deg,
        distance=df["distance"].to_numpy() * u.kpc,
        pm_ra_cosdec=df["pmra"].to_numpy() * u.mas / u.yr,
        pm_dec=df["pmdec"].to_numpy() * u.mas / u.yr,
        radial_velocity=df["radial_velocity"].to_numpy() * u.km / u.s,
    ).transform_to(c.Galactocentric(**frame))
    kms = u.km / u.s
    return np.column_stack(
        [s.x.to_value(u.kpc), s.y.to_value(u.kpc), s.z.to_value(u.kpc)]
        + [s.v_x.to_value(kms), s.v_y.to_value(kms), s.v_z.to_value(kms)]
    )


def test_energy_from_sky_matches_astropy_frame(rng):
    from astro_polars.galactic import SolarParameters

    sky = _sky_frame(rng)
    xv = _astropy_galactocentric(sky)  # astropy's default frame
    pot = Triaxial()
    E = pot.potential(xv[:, :3]) + 0.5 * (xv[:, 3:] ** 2).sum(1)
    Lz = xv[:, 0] * xv[:, 4] - xv[:, 1] * xv[:, 3]
    out = sky.galactic.calc(["E", "Lz", "L"], potential=pot, solar=SolarParameters.astropy())
    assert np.abs(out["E"].to_numpy() - E).max() < 2.0  # (km/s)^2, of ~1e5
    assert np.abs(out["Lz"].to_numpy() + Lz).max() < 0.5  # kpc km/s; opposite sign convention
    Ltot = np.linalg.norm(np.cross(xv[:, :3], xv[:, 3:]), axis=1)
    assert np.abs(out["L"].to_numpy() - Ltot).max() < 0.5
    # the package default Sun is another frame: energies move by hundreds of (km/s)^2
    other = sky.galactic.calc("E", potential=pot)
    assert np.abs(other["E"].to_numpy() - E).max() > 100.0
    assert SolarParameters.from_astropy().velocity == pytest.approx((12.9, 245.6, 7.78))
    assert SolarParameters.from_astropy().R0 == pytest.approx(8.122)
    assert SolarParameters.from_astropy().z0 == pytest.approx(0.0208)


def _agama_milky_way(agama):
    """Axisymmetric Milky-Way-like potential, and its parts (disc, halo, bulge)."""
    agama.setUnits(length=1, velocity=1, mass=1)
    parts = (
        agama.Potential(type="MiyamotoNagai", mass=6e10, scaleRadius=3.0, scaleHeight=0.3),
        agama.Potential(type="NFW", mass=8e11, scaleRadius=20.0),
        agama.Potential(type="Plummer", mass=1e10, scaleRadius=0.5),
    )
    return agama.Potential(*parts), parts


def test_agama_energy_and_actions_match_direct_calls(halo):
    agama = pytest.importorskip("agama")
    pot, parts = _agama_milky_way(agama)
    # units are kpc, km/s and Msun: the Plummer sphere has a closed form
    here = np.array([[3.0, 0.0, 4.0]])
    assert parts[2].potential(here)[0] == pytest.approx(-G * 1e10 / np.sqrt(25.25), rel=1e-4)

    xv = halo.to_numpy()
    kin = 0.5 * (xv[:, 3:] ** 2).sum(1)
    E = pot.potential(xv[:, :3]) + kin
    Lz = xv[:, 0] * xv[:, 4] - xv[:, 1] * xv[:, 3]
    out = halo.galactic.calc(["E", "Epot", "Lz", "JR", "Jz", "Jphi"], potential=pot)
    np.testing.assert_allclose(out["E"], E, rtol=1e-12)
    np.testing.assert_allclose(out["Lz"], -Lz, rtol=1e-12)
    J = agama.ActionFinder(pot)(xv)
    bound = E < 0
    assert bound.sum() > 100
    np.testing.assert_allclose(out["JR"].to_numpy()[bound], J[bound, 0], rtol=1e-10)
    np.testing.assert_allclose(out["Jz"].to_numpy()[bound], J[bound, 1], rtol=1e-10)
    np.testing.assert_allclose(out["Jphi"].to_numpy()[bound], -J[bound, 2], rtol=1e-10)
    np.testing.assert_allclose(out["Jphi"].to_numpy()[bound], out["Lz"].to_numpy()[bound])

    # a triaxial potential tells X, Y and Z apart
    bar = agama.Potential(
        type="Ferrers", mass=3e10, scaleRadius=6.0, axisRatioY=0.4, axisRatioZ=0.3
    )
    tri = agama.Potential(*parts, bar)
    xyz = xv[:, :3]
    assert np.abs(tri.potential(xyz[:, [1, 0, 2]]) - tri.potential(xyz)).max() > 10.0
    assert np.abs(tri.potential(xyz[:, [0, 2, 1]]) - tri.potential(xyz)).max() > 10.0
    out = halo.select("vZ", "Z", "vY", "Y", "vX", "X").galactic.calc("E", potential=tri)
    np.testing.assert_allclose(out["E"], tri.potential(xyz) + kin, rtol=1e-12)

    # a potential loaded by name is the file AGAMA ships
    named = dynamics.load_potential("McMillan17")
    sun = np.array([[-8.2, 0.0, 0.0]])
    vc = np.sqrt(-sun[0, 0] * named.force(sun)[0, 0])
    assert 225 < vc < 240  # km/s: McMillan (2017) has 233 at 8.2 kpc


def test_agama_energy_from_sky_matches_astropy_and_direct_agama(rng):
    # the same inputs through astropy's Galactocentric frame and direct AGAMA calls
    agama = pytest.importorskip("agama")
    from astro_polars.galactic import SolarParameters

    sky = _sky_frame(rng)
    xv = _astropy_galactocentric(sky)  # astropy's default frame
    pot, _ = _agama_milky_way(agama)
    E = pot.potential(xv[:, :3]) + 0.5 * (xv[:, 3:] ** 2).sum(1)
    L = np.cross(xv[:, :3], xv[:, 3:])
    out = sky.galactic.calc(["E", "Lz", "L"], potential=pot, solar=SolarParameters.astropy())
    assert np.abs(out["E"].to_numpy() - E).max() < 2.0  # (km/s)^2, of ~1e5
    assert np.abs(out["Lz"].to_numpy() + L[:, 2]).max() < 0.5  # kpc km/s, of ~1e3
    assert np.abs(out["L"].to_numpy() - np.linalg.norm(L, axis=1)).max() < 0.5


def _orbit(agama, pot):
    ic = np.array([-12.0, 3.0, 6.0, 60.0, -150.0, 90.0])
    _, traj = agama.orbit(potential=pot, ic=ic, time=3.0, trajsize=300)
    E0 = pot.potential(ic[None, :3])[0] + 0.5 * (ic[3:] ** 2).sum()
    Lz0 = ic[0] * ic[4] - ic[1] * ic[3]
    return traj, E0, Lz0


def test_agama_orbit_from_sky_conserves_energy():
    # an orbit sent to the sky with astropy, and back through calc
    agama = pytest.importorskip("agama")
    u = pytest.importorskip("astropy.units")
    c = pytest.importorskip("astropy.coordinates")
    from astro_polars.galactic import SolarParameters

    pot, _ = _agama_milky_way(agama)
    traj, E0, Lz0 = _orbit(agama, pot)
    assert np.ptp(np.linalg.norm(traj[:, :3], axis=1)) > 3.0  # not a circular orbit
    kms = u.km / u.s
    s = c.SkyCoord(
        x=traj[:, 0] * u.kpc,
        y=traj[:, 1] * u.kpc,
        z=traj[:, 2] * u.kpc,
        v_x=traj[:, 3] * kms,
        v_y=traj[:, 4] * kms,
        v_z=traj[:, 5] * kms,
        frame=c.Galactocentric(),
    ).icrs
    sky = pl.DataFrame(
        {
            "ra": s.ra.deg,
            "dec": s.dec.deg,
            "distance": s.distance.kpc,
            "pmra": s.pm_ra_cosdec.to_value(u.mas / u.yr),
            "pmdec": s.pm_dec.to_value(u.mas / u.yr),
            "radial_velocity": s.radial_velocity.to_value(kms),
        }
    )
    out = sky.galactic.calc(["E", "Lz"], potential=pot, solar=SolarParameters.astropy())
    assert np.abs(out["E"].to_numpy() - E0).max() < 0.5  # (km/s)^2, of ~1.5e5
    assert np.abs(out["Lz"].to_numpy() + Lz0).max() < 0.05  # kpc km/s, of ~1.6e3
    # the same sky positions read with the package default Sun: not the orbit's frame
    off = sky.galactic.calc(["E", "Lz"], potential=pot)
    assert np.ptp(off["E"].to_numpy()) > 300.0
    assert np.ptp(off["Lz"].to_numpy()) > 10.0


def test_agama_orbit_through_agama_sky_coordinates():
    # the route of a simulated stream: AGAMA orbit -> AGAMA's own sky coordinates -> calc
    agama = pytest.importorskip("agama")
    from astro_polars.galactic import K_PM, SolarParameters

    pot, _ = _agama_milky_way(agama)
    traj, E0, Lz0 = _orbit(agama, pot)
    # AGAMA: angles in radians, proper motions as velocity / distance (km/s/kpc)
    lon, lat, dist, pml, pmb, vlos = agama.getGalacticFromGalactocentric(*traj.T)
    ra, dec, pmra, pmdec = agama.transformCelestialCoords(
        agama.fromGalactictoICRS, lon, lat, pml, pmb
    )
    sky = pl.DataFrame(
        {
            "ra": np.degrees(ra),
            "dec": np.degrees(dec),
            "distance": dist,
            "pmra": pmra / K_PM,  # mas/yr
            "pmdec": pmdec / K_PM,
            "radial_velocity": vlos,
        }
    )
    out = sky.galactic.calc(
        [*dynamics.PHASE_SPACE, "E", "Lz"], potential=pot, solar=SolarParameters.astropy()
    )
    got = out.select(dynamics.PHASE_SPACE).to_numpy()
    assert np.abs(got[:, :3] - traj[:, :3]).max() < 1e-4  # kpc
    assert np.abs(got[:, 3:] - traj[:, 3:]).max() < 0.01  # km/s
    assert np.abs(out["E"].to_numpy() - E0).max() < 0.5  # (km/s)^2
    assert np.abs(out["Lz"].to_numpy() + Lz0).max() < 0.05  # kpc km/s


def test_agama_default_frame_is_solar_astropy(rng):
    agama = pytest.importorskip("agama")
    from astro_polars import coords
    from astro_polars.galactic import SolarParameters

    n = 200
    df = pl.DataFrame(
        {
            "l": rng.uniform(0, 360, n),
            "b": np.degrees(np.arcsin(rng.uniform(-1, 1, n))),
            "distance": 10 ** rng.uniform(-1, 1.7, n),
            "pmra": np.zeros(n),
            "pmdec": np.zeros(n),
            "radial_velocity": rng.normal(0, 150, n),
        }
    )
    ref = np.column_stack(
        agama.getGalactocentricFromGalactic(
            np.radians(df["l"].to_numpy()),
            np.radians(df["b"].to_numpy()),
            df["distance"].to_numpy(),
            np.zeros(n),
            np.zeros(n),
            df["radial_velocity"].to_numpy(),
        )
    )
    eq = df.with_columns(
        coords.rotate("l", "b", coords.GALACTIC_TO_ICRS)
        .struct.rename_fields(["ra", "dec"])
        .struct.unnest()
    )
    out = eq.galactic.calc(list(dynamics.PHASE_SPACE), solar=SolarParameters.astropy())
    got = out.select(dynamics.PHASE_SPACE).to_numpy()
    assert np.abs(got[:, :3] - ref[:, :3]).max() < 1e-3  # kpc
    assert np.abs(got[:, 3:] - ref[:, 3:]).max() < 0.02  # km/s
