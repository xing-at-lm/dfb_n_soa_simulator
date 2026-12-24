import numpy as np
import pytest
from scipy.integrate import quad
from scipy.optimize import brentq

from dfb_n_soa_simulator.params import C0, H, Device, PassiveSection
from dfb_n_soa_simulator.solver import (
    carrier_density, cavity_modes, equations, propagate, solve,
)


@pytest.mark.parametrize("kappa_l", [1.0, 1.5, 2.0, 3.0])
def test_quarter_wave_threshold(kappa_l):
    """Closed form at the Bragg wavelength: (kappa + a) tanh(gL/2) = g."""
    dev = Device(kappa_l=kappa_l, r_back=0.0, r_out=0.0, back_wg=PassiveSection(length=0.0))

    def condition(a):
        g = np.hypot(a, kappa_l)
        return (kappa_l + a) * np.tanh(g / 2) - g

    expected = brentq(condition, 1e-3, 10)
    mode = cavity_modes(dev, np.zeros(dev.dfb.cells + dev.soa.cells, complex))[0]
    assert mode.real * dev.dfb.length == pytest.approx(expected, rel=1e-6)
    assert mode.imag * dev.dfb.length == pytest.approx(0, abs=1e-6)


def test_no_reflection_decouples_dfb_from_soa():
    dev = Device(r_out=0.0, r_th_cross=0.0)
    a, b = solve(dev, 0.05, 0.03), solve(dev, 0.05, 0.08)
    assert a.p_back == pytest.approx(b.p_back, rel=1e-6)
    assert a.frequency == pytest.approx(b.frequency, abs=1e4)
    assert b.p_front > a.p_front


def test_saturated_soa_gain():
    """Without reflection dP/dz = net(P) P, so the integral of dP/(net P) is L."""
    dev = Device(r_back=0.0, r_out=0.0, back_wg=PassiveSection(length=0.0))
    st = solve(dev, 0.05, 0.06)
    w = propagate(dev, st.i_dfb, st.i_soa, st.x[:, None])
    n = dev.dfb.cells
    flux_in = st.i_dfb * (dev.dfb.v0 + st.i_dfb * dev.dfb.r_series)
    p_in = flux_in - w.heat_dfb[0] - w.p_back[0]
    lam = st.wavelength

    def inverse_rate(p):
        _, g = carrier_density(
            dev, dev.soa.length, st.i_soa, np.array([p]), st.t_soa, lam, np.array([2e24]))
        return 1 / (p * (dev.mat.confinement * g[0] - dev.mat.loss))

    length, _ = quad(inverse_rate, p_in, st.p_front)
    assert len(w.s) == n + dev.soa.cells
    assert length == pytest.approx(dev.soa.length, rel=2e-3)


def test_solution_satisfies_equations_and_power_balance():
    dev = Device(back_wg=PassiveSection(length=100e-6, loss=0.0))
    st = solve(dev, 0.06, 0.06)
    assert st.lasing and st.margin > 0
    assert np.max(np.abs(equations(dev, st.i_dfb, st.i_soa, st.x[:, None]))) < 1e-7
    w = propagate(dev, st.i_dfb, st.i_soa, st.x[:, None])
    h = np.r_[np.full(dev.dfb.cells, dev.dfb.length / dev.dfb.cells),
              np.full(dev.soa.cells, dev.soa.length / dev.soa.cells)]
    generated = np.sum(2 * w.s[:, 0].real * w.power[:, 0] * h)
    assert generated == pytest.approx(st.p_front + st.p_back, rel=5e-3)
    # Emitted photons cannot exceed injected electrons.
    photon_v = H * C0 / st.wavelength / 1.602176634e-19
    assert st.p_front + st.p_back < dev.mat.eta_i * (st.i_dfb + st.i_soa) * photon_v


def test_grid_convergence():
    coarse, fine = Device(), Device()
    fine.dfb.cells, fine.soa.cells = 80, 100
    a, b = solve(coarse, 0.06, 0.06), solve(fine, 0.06, 0.06)
    assert a.p_front == pytest.approx(b.p_front, rel=1e-2)
    assert a.frequency == pytest.approx(b.frequency, abs=0.5e9)


def test_long_soa_finds_single_mode():
    """Closely spaced modes of a long cavity must not hide the stable solution."""
    dev = Device(r_out=1e-3)
    dev.soa.length = 1000e-6
    st = solve(dev, 0.04, 0.04)
    assert st.lasing and st.margin > 0


def test_back_passive_waveguide_reflection():
    """Back passive waveguide + AR facet reflection shifts the lasing mode."""
    a = Device(back_wg=PassiveSection(length=100e-6, loss=500.0), r_back=1e-2, phi_back=0.0, r_out=1e-4)
    b = Device(back_wg=PassiveSection(length=100e-6, loss=500.0), r_back=1e-2, phi_back=np.pi, r_out=1e-4)
    sa, sb = solve(a, 0.06, 0.04), solve(b, 0.06, 0.04)
    assert sa.lasing and sb.lasing
    assert np.max(np.abs(equations(a, sa.i_dfb, sa.i_soa, sa.x[:, None]))) < 1e-7
    assert np.max(np.abs(equations(b, sb.i_dfb, sb.i_soa, sb.x[:, None]))) < 1e-7
    assert abs(sa.frequency - sb.frequency) > 1e8 or abs(sa.p_back - sb.p_back) > 1e-5
