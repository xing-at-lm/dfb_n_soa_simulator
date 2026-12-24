"""Steady-state solver for a lambda/4-shifted DFB followed by an SOA.

Coupled-mode equations, time convention exp(+i w t), |R|^2 and |S|^2 in watts:

    dR/dz =  s R - i kappa S        s = (Gamma g - loss)/2 - i delta
    dS/dz = -s S + i kappa R

They are integrated from the rear facet to the SOA output facet. The local
carrier density is solved in every cell, so spatial hole burning and SOA
saturation by both waves are included. A lasing state is a root in four
unknowns (rear-facet power, frequency, DFB temperature, SOA temperature) of the
complex output-facet boundary condition and the two heat balances.

All candidate states are evaluated as numpy batches.
"""

from dataclasses import dataclass

import numpy as np

from .params import C0, H, Q, Device

P_FLOOR = 1e-12  # rear-facet power used for the unsaturated state [W]


class ConvergenceError(RuntimeError):
    """No steady state could be found although the device is above threshold."""


@dataclass
class Wave:
    """Batched result of one integration through the device."""

    residual: np.ndarray  # output boundary condition, referred to the DFB/SOA junction
    p_back: np.ndarray
    p_front: np.ndarray
    heat_dfb: np.ndarray
    heat_soa: np.ndarray
    s: np.ndarray  # (cells, batch) complex propagation term
    s_back: np.ndarray  # (batch,) complex propagation term in the back passive waveguide
    density: np.ndarray  # (cells, batch)
    power: np.ndarray  # (cells, batch) |R|^2 + |S|^2 at the cell midpoint


@dataclass
class State:
    i_dfb: float
    i_soa: float
    lasing: bool
    p_back: float
    p_front: float
    frequency: float  # [Hz], nan below threshold
    t_dfb: float
    t_soa: float
    margin: float  # extra modal gain needed by the next mode [1/m]
    x: np.ndarray  # solver unknowns: ln(P_rear), detuning [Hz], T_dfb, T_soa

    @property
    def wavelength(self) -> float:
        return C0 / self.frequency


def gain(dev: Device, n, t, lam):
    """Material gain and its derivative with respect to carrier density."""
    m = dev.mat
    dt = t - dev.t_ref
    peak = m.gain_peak + m.gain_peak_shift * dt
    g0 = m.g0 * np.exp(-dt / m.t0_gain) * (1 - ((lam - peak) / m.gain_width) ** 2)
    n_tr = m.n_tr * np.exp(dt / m.t0_ntr)
    return g0 * np.log((n + m.n_s) / (n_tr + m.n_s)), g0 / (n + m.n_s)


def carrier_density(dev: Device, length, current, power, t, lam, guess):
    """Solve the local carrier rate equation. Returns density and compressed gain."""
    m = dev.mat
    area = m.width * m.thickness
    pump = m.eta_i * current / (Q * area * length)
    flux = m.confinement * power * lam / (H * C0 * area)  # photon flux density
    compress = 1 + m.eps * flux * m.n_group / C0
    c = m.c * np.exp((t - dev.t_ref) / m.t0_auger)
    n = guess
    for _ in range(40):
        g, dg = gain(dev, n, t, lam)
        f = n * (m.a + n * (m.b + n * c)) + g * flux / compress - pump
        df = m.a + n * (2 * m.b + 3 * n * c) + dg * flux / compress
        new = np.clip(n - f / df, 0.2 * n, 5 * n + 1e20)
        done = np.max(np.abs(new - n) / (n + 1e18)) < 1e-10
        n = new
        if done:
            break
    return n, gain(dev, n, t, lam)[0] / compress


def cell_step(r, s_wave, s, kappa, h):
    """Exact transfer through a uniform cell."""
    root = np.sqrt(s * s + kappa * kappa + 0j)
    root = np.where(np.abs(root) < 1e-6, 1e-6, root)
    ch, sh = np.cosh(root * h), np.sinh(root * h) / root
    return (
        (ch + s * sh) * r - 1j * kappa * sh * s_wave,
        1j * kappa * sh * r + (ch - s * sh) * s_wave,
    )


def shift_cell(dev: Device) -> int:
    return int(round(dev.shift_position * dev.dfb.cells))


def propagate(dev: Device, i_dfb, i_soa, x) -> Wave:
    """Integrate a batch of states x with shape (4, batch)."""
    m = dev.mat
    ln_p, detuning, t_dfb, t_soa = np.atleast_2d(np.asarray(x, float).T).T
    lam = C0 / (dev.nu_ref + detuning)
    bw = dev.back_wg
    delta_back = 2 * np.pi * bw.n_group * detuning / C0
    s_back = -0.5 * bw.loss - 1j * delta_back
    s_wave = np.exp(ln_p / 2).astype(complex)
    s0 = s_wave
    p_back = (1 - dev.r_back) * np.abs(s0) ** 2
    r = np.sqrt(dev.r_back) * np.exp(1j * dev.phi_back) * s_wave
    if bw.length > 0:
        r = r * np.exp(s_back * bw.length)
        s_wave = s_wave * np.exp(-s_back * bw.length)
    back_flux = np.abs(s_wave) ** 2 - np.abs(r) ** 2
    dn_dt = m.dlambda_dt * m.n_group / dev.lambda_bragg
    k_ref = 2 * np.pi / dev.lambda_bragg
    n = np.full_like(ln_p, 2e24)
    s_all, n_all, p_all = [], [], []

    def advance(r, s_wave, n, sec, current, t, kappa):
        h = sec.length / sec.cells

        def local_s(power, n):
            n, g = carrier_density(dev, sec.length, current, power, t, lam, n)
            modal = m.confinement * g
            delta = 2 * np.pi * m.n_group * detuning / C0
            delta = delta + k_ref * dn_dt * (t - dev.t_ref)
            delta = delta - 0.5 * m.alpha_h * (modal - dev.gamma_g_ref)
            return 0.5 * (modal - m.loss) - 1j * delta, n

        s, n = local_s(np.abs(r) ** 2 + np.abs(s_wave) ** 2, n)
        for _ in range(2):
            rm, sm = cell_step(r, s_wave, s, kappa, h / 2)
            p_mid = np.abs(rm) ** 2 + np.abs(sm) ** 2
            s, n = local_s(p_mid, n)
        s_all.append(s)
        n_all.append(n)
        p_all.append(p_mid)
        return (*cell_step(r, s_wave, s, kappa, h), n)

    for j in range(dev.dfb.cells):
        if j == shift_cell(dev):
            r = r * np.exp(-1j * dev.phase_shift)
            s_wave = s_wave * np.exp(1j * dev.phase_shift)
        r, s_wave, n = advance(r, s_wave, n, dev.dfb, i_dfb, t_dfb, dev.kappa)
    junction = np.abs(r) ** 2 - np.abs(s_wave) ** 2
    s_junction = s_wave
    r_junction = r

    for _ in range(dev.soa.cells):
        r, s_wave, n = advance(r, s_wave, n, dev.soa, i_soa, t_soa, 0.0)

    s_arr = np.array(s_all)
    one_way = np.sum(s_arr[dev.dfb.cells :], axis=0) * dev.soa.length / dev.soa.cells
    r_eff = np.sqrt(dev.r_out) * np.exp(1j * dev.phi_out + 2 * one_way)
    p_front = (1 - dev.r_out) * np.abs(r) ** 2
    exit_flux = np.abs(r) ** 2 - np.abs(s_wave) ** 2
    return Wave(
        residual=(s_junction - r_eff * r_junction) / s0,
        p_back=p_back,
        p_front=p_front,
        heat_dfb=i_dfb * (dev.dfb.v0 + i_dfb * dev.dfb.r_series) - junction - back_flux,
        heat_soa=i_soa * (dev.soa.v0 + i_soa * dev.soa.r_series) - exit_flux + junction,
        s=s_arr,
        s_back=s_back,
        density=np.array(n_all),
        power=np.array(p_all),
    )


def temperatures(dev: Device, q_dfb, q_soa):
    return (
        dev.t_sink + dev.dfb.r_th * q_dfb + dev.r_th_cross * q_soa,
        dev.t_sink + dev.soa.r_th * q_soa + dev.r_th_cross * q_dfb,
    )


def dark_temperatures(dev: Device, i_dfb, i_soa):
    """Temperatures when no optical power is extracted."""
    return temperatures(
        dev,
        i_dfb * (dev.dfb.v0 + i_dfb * dev.dfb.r_series),
        i_soa * (dev.soa.v0 + i_soa * dev.soa.r_series),
    )


def equations(dev: Device, i_dfb, i_soa, x):
    w = propagate(dev, i_dfb, i_soa, x)
    t_dfb, t_soa = temperatures(dev, w.heat_dfb, w.heat_soa)
    return np.array([w.residual.real, w.residual.imag, x[2] - t_dfb, x[3] - t_soa])


def newton_batch(dev: Device, i_dfb, i_soa, x0, max_iter=40):
    """Damped Newton solve of many guesses, shape (4, n). Returns converged columns."""
    x = np.array(x0, float)
    steps = np.array([1e-5, 1e5, 1e-4, 1e-4])
    limit = np.array([1.0, 20e9, 3.0, 3.0])
    scales = 0.5 ** np.arange(7)
    shifts = np.c_[np.zeros(4), np.diag(steps)]
    solved = []
    for _ in range(max_iter):
        n = x.shape[1]
        if n == 0:
            break
        f = equations(dev, i_dfb, i_soa, (x[:, :, None] + shifts[:, None, :]).reshape(4, -1))
        f = f.reshape(4, n, 5)
        f0 = f[:, :, 0]
        size = np.max(np.abs(f0), axis=0)
        solved.extend(x[:, k] for k in np.flatnonzero(size < 1e-8))
        jac = ((f[:, :, 1:] - f0[:, :, None]) / steps).transpose(1, 0, 2)
        # Scale columns so that the singularity test is meaningful
        scaled = jac * limit
        keep = (size >= 1e-8) & np.all(np.isfinite(f), axis=(0, 2))
        keep[keep] = np.abs(np.linalg.det(scaled[keep])) > 1e-14
        x, f0, scaled = x[:, keep], f0[:, keep], scaled[keep]
        n = x.shape[1]
        if n == 0:
            break
        dx = -np.linalg.solve(scaled, f0.T[:, :, None])[:, :, 0].T
        dx = dx / np.maximum(1.0, np.max(np.abs(dx), axis=0)) * limit[:, None]
        trial = x[:, :, None] + dx[:, :, None] * scales
        norms = np.linalg.norm(
            equations(dev, i_dfb, i_soa, trial.reshape(4, -1)), axis=0).reshape(n, -1)
        norms = np.where(np.isfinite(norms), norms, np.inf)
        x = trial[:, np.arange(n), np.argmin(norms, axis=1)]
        x = x[:, (x[0] > np.log(P_FLOOR)) & (x[0] < np.log(10.0))]
    return solved


def newton(dev: Device, i_dfb, i_soa, x0):
    """Solve from one guess. Returns the unknowns, or None if it does not converge."""
    solved = newton_batch(dev, i_dfb, i_soa, np.asarray(x0, float)[:, None])
    return solved[0] if solved else None


def frozen_residual(dev: Device, s_cells, offset, s_back=0.0j):
    """Boundary residual with a frozen gain/index profile.

    ``offset`` is added to s everywhere: its real part is half the extra modal
    gain and minus its imaginary part is the extra detuning.
    """
    s_wave = np.ones_like(offset)
    r = np.sqrt(dev.r_back) * np.exp(1j * dev.phi_back) * s_wave
    if dev.back_wg.length > 0:
        bw_phase = (s_back + offset) * dev.back_wg.length
        r = r * np.exp(bw_phase)
        s_wave = s_wave * np.exp(-bw_phase)
    h = dev.dfb.length / dev.dfb.cells
    for j in range(dev.dfb.cells):
        if j == shift_cell(dev):
            r = r * np.exp(-1j * dev.phase_shift)
            s_wave = s_wave * np.exp(1j * dev.phase_shift)
        r, s_wave = cell_step(r, s_wave, s_cells[j] + offset, dev.kappa, h)
    one_way = s_cells[dev.dfb.cells :].sum() * dev.soa.length / dev.soa.cells
    one_way = one_way + offset * dev.soa.length
    return s_wave - np.sqrt(dev.r_out) * np.exp(1j * dev.phi_out + 2 * one_way) * r


def cavity_modes(dev: Device, s_cells, s_back=0.0j):
    """Modes of a frozen profile as complex offsets, sorted by required extra gain.

    A negative real part means the mode has more gain than it needs to lase.
    """
    ld = dev.dfb.length
    center = 1j * np.mean(s_cells[: dev.dfb.cells].imag)
    span = dev.kappa + 10.0 / ld
    # At least six seeds per longitudinal mode of the full cavity
    spacing = np.pi / (dev.back_wg.length + ld + dev.soa.length)
    im = np.linspace(-span, span, max(121, int(np.ceil(12 * span / spacing)) + 1))
    re = np.linspace(-4.0 / ld, 8.0 / ld, 25)
    z = (re[None, :] + 1j * im[:, None]).ravel() - center
    eps = 1e-3 / ld
    for _ in range(40):
        f = frozen_residual(dev, s_cells, z, s_back)
        df = (frozen_residual(dev, s_cells, z + eps, s_back) - f) / eps
        with np.errstate(all="ignore"):
            step = f / df
        step = np.where(np.isfinite(step), step, 0)
        size = np.abs(step)
        z = z - step * np.minimum(1, 0.5 / ld / np.maximum(size, 1e-30))
        z = np.clip(z.real, -20 / ld, 20 / ld) + 1j * z.imag
    good = (np.abs(step) < 1e-6 / ld) & (np.abs((z + center).imag) < span)
    good &= np.abs(z.real) < 19 / ld
    modes = []
    for root in sorted(z[good], key=lambda v: v.real):
        if all(abs(root - other) > 1e-3 / ld for other in modes):
            modes.append(root)
    return np.array(modes)


def finish(dev: Device, i_dfb, i_soa, x) -> State:
    """Build a State and compute the gain margin of the strongest other mode."""
    w = propagate(dev, i_dfb, i_soa, x[:, None])
    modes = cavity_modes(dev, w.s[:, 0], w.s_back[0])
    others = modes[np.abs(modes) > 1e-2 / dev.dfb.length]
    margin = 2 * others[0].real if len(others) else np.inf
    return State(
        i_dfb, i_soa, True, float(w.p_back[0]), float(w.p_front[0]),
        dev.nu_ref + x[1], x[2], x[3], float(margin), x,
    )


def all_solutions(dev: Device, i_dfb, i_soa):
    """Global search over power and frequency for every lasing solution."""
    t_dfb, t_soa = dark_temperatures(dev, i_dfb, i_soa)
    m = dev.mat
    # Bragg frequency of the DFB, assuming its gain sits at the reference value
    bragg = -dev.nu_ref * m.dlambda_dt * (t_dfb - dev.t_ref) / dev.lambda_bragg
    span = (dev.kappa + 15.0 / dev.dfb.length) * C0 / (2 * np.pi * m.n_group)
    # Resolve the longitudinal modes of the full cavity, which get closer as it grows
    spacing = C0 / (2 * m.n_group * (dev.back_wg.length + dev.dfb.length + dev.soa.length))
    nu = bragg + np.linspace(-span, span, max(241, int(np.ceil(24 * span / spacing)) + 1))
    lnp = np.linspace(np.log(1e-9), np.log(0.2), 120)
    grid = np.array(np.meshgrid(lnp, nu, indexing="ij")).reshape(2, -1)
    x = np.vstack([grid, np.full(grid.shape[1], t_dfb), np.full(grid.shape[1], t_soa)])
    err = np.abs(propagate(dev, i_dfb, i_soa, x).residual).reshape(len(lnp), len(nu))
    pad = np.pad(err, 1, constant_values=np.inf)
    neighbours = [
        np.roll(pad, (a, b), (0, 1))[1:-1, 1:-1]
        for a in (-1, 0, 1) for b in (-1, 0, 1) if (a, b) != (0, 0)
    ]
    # Every local minimum is refined. Ranking them by residual would drop real modes.
    i, j = np.nonzero(err <= np.min(neighbours, axis=0))
    guesses = np.array([lnp[i], nu[j], np.full(len(i), t_dfb), np.full(len(i), t_soa)])
    found = []
    for sol in newton_batch(dev, i_dfb, i_soa, guesses):
        if all(abs(sol[1] - o[1]) > 1e7 or abs(sol[0] - o[0]) > 1e-3 for o in found):
            found.append(sol)
    return [finish(dev, i_dfb, i_soa, sol) for sol in found]


def follow(dev: Device, i_dfb, i_soa, previous: State) -> State | None:
    """Track a mode to a new bias, shortening the bias step if it is lost."""
    state, done, step = previous, 0.0, 1.0
    while done < 1.0:
        target = min(1.0, done + step)
        bias = (previous.i_dfb + target * (i_dfb - previous.i_dfb),
                previous.i_soa + target * (i_soa - previous.i_soa))
        old = dark_temperatures(dev, state.i_dfb, state.i_soa)
        new = dark_temperatures(dev, *bias)
        guess = state.x.copy()
        guess[2:] += np.array(new) - np.array(old)
        guess[1] -= dev.nu_ref * dev.mat.dlambda_dt * (new[0] - old[0]) / dev.lambda_bragg
        x = newton(dev, *bias, guess)
        trial = finish(dev, *bias, x) if x is not None else None
        if trial is not None and trial.margin > 0:
            state, done = trial, target
        else:
            step /= 2
            if step < 1 / 16:
                return None
    return state


def solve(dev: Device, i_dfb, i_soa, previous: State | None = None) -> State:
    """Steady state at one bias point.

    ``previous`` is the neighbouring bias point. Its mode is followed for as long
    as no other mode has excess gain; otherwise a global search picks the solution
    with the largest margin.
    """
    if previous is not None and previous.lasing and previous.margin > 0:
        state = follow(dev, i_dfb, i_soa, previous)
        if state is not None:
            return state

    # Is the unsaturated device above threshold?
    t_dfb, t_soa = dark_temperatures(dev, i_dfb, i_soa)
    dark = np.array([np.log(P_FLOOR), 0.0, t_dfb, t_soa])
    dark[1] = -dev.nu_ref * dev.mat.dlambda_dt * (t_dfb - dev.t_ref) / dev.lambda_bragg
    # The seed wave itself must not saturate the SOA, so remove its power.
    dark[0] = np.log(1e-30)
    w_dark = propagate(dev, i_dfb, i_soa, dark[:, None])
    modes = cavity_modes(dev, w_dark.s[:, 0], w_dark.s_back[0])
    if len(modes) == 0 or modes[0].real > 0:
        margin = 2 * modes[0].real if len(modes) else np.inf
        return State(i_dfb, i_soa, False, 0.0, 0.0, np.nan, t_dfb, t_soa, float(margin), dark)

    states = all_solutions(dev, i_dfb, i_soa)
    if not states:
        raise ConvergenceError(f"no lasing solution at I_dfb={i_dfb}, I_soa={i_soa}")
    return max(states, key=lambda st: st.margin)


def sweep_dfb(dev: Device, currents, i_soa):
    """Sweep DFB current at fixed SOA current, following the lasing mode."""
    states, previous = [], None
    for current in currents:
        previous = solve(dev, float(current), i_soa, previous)
        states.append(previous)
    return states
