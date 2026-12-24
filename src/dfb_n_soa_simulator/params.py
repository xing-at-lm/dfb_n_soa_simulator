"""Device parameters (SI units). Defaults are generic literature-style values."""

from dataclasses import dataclass, field

import numpy as np

Q = 1.602176634e-19
H = 6.62607015e-34
C0 = 299792458.0


@dataclass
class Material:
    """1310 nm InGaAsP MQW active region, shared by the DFB and the SOA."""

    width: float = 1.5e-6  # active width [m]
    thickness: float = 42e-9  # total well thickness [m]
    confinement: float = 0.08
    n_group: float = 3.6
    alpha_h: float = 3.0  # linewidth enhancement factor
    loss: float = 1500.0  # internal loss [1/m]
    g0: float = 1.8e5  # log-gain coefficient [1/m]
    n_tr: float = 1.5e24  # transparency density [1/m^3]
    n_s: float = 0.5e24  # log-gain offset [1/m^3]
    eps: float = 1e-23  # gain compression [m^3]
    a: float = 1e8  # [1/s]
    b: float = 1e-16  # [m^3/s]
    c: float = 3e-41  # [m^6/s]
    eta_i: float = 0.8
    # Temperature dependence, relative to Device.t_ref
    t0_gain: float = 150.0  # g0 ~ exp(-dT / t0_gain)
    t0_ntr: float = 100.0  # n_tr ~ exp(dT / t0_ntr)
    t0_auger: float = 80.0  # c ~ exp(dT / t0_auger)
    gain_peak: float = 1310e-9  # at t_ref [m]
    gain_peak_shift: float = 0.5e-9  # [m/K]
    gain_width: float = 50e-9  # parabolic gain half-width [m]
    dlambda_dt: float = 0.09e-9  # Bragg wavelength shift [m/K]


@dataclass
class Section:
    length: float
    v0: float = 1.0  # diode turn-on voltage [V]
    r_series: float = 4.0  # [ohm]
    r_th: float = 50.0  # self-heating [K/W]
    cells: int = 40


@dataclass
class PassiveSection:
    """Passive waveguide section (no carrier injection, no grating)."""

    length: float = 100e-6  # [m]
    loss: float = 500.0  # propagation loss [1/m] (5 cm^-1)
    n_group: float = 3.6


@dataclass
class Device:
    mat: Material = field(default_factory=Material)
    back_wg: PassiveSection = field(default_factory=PassiveSection)
    dfb: Section = field(default_factory=lambda: Section(length=400e-6, r_th=60.0))
    soa: Section = field(default_factory=lambda: Section(length=500e-6, cells=50))
    lambda_bragg: float = 1310e-9  # at t_ref and reference gain [m]
    kappa_l: float = 1.5
    phase_shift: float = np.pi / 2  # per-pass optical phase; pi/2 is lambda/4
    shift_position: float = 0.5  # fraction of the DFB length
    r_back: float = 1e-4  # back AR facet POWER reflectivity
    phi_back: float = 0.0  # back AR facet reflection phase [rad]
    r_out: float = 1e-3  # SOA output facet POWER reflectivity
    phi_out: float = 0.0  # SOA facet reflection phase [rad]
    t_ref: float = 298.15
    t_sink: float = 298.15
    r_th_cross: float = 10.0  # DFB <-> SOA thermal crosstalk [K/W]
    gamma_g_ref: float = 7000.0  # modal gain at which carrier index shift is 0 [1/m]

    @property
    def kappa(self) -> float:
        return self.kappa_l / self.dfb.length

    @property
    def nu_ref(self) -> float:
        return C0 / self.lambda_bragg
