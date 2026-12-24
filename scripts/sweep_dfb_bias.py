"""Sweep DFB bias at fixed SOA bias; plot facet powers and lasing frequency."""

import argparse
import csv
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from dfb_n_soa_simulator.params import C0, Device, PassiveSection
from dfb_n_soa_simulator.solver import sweep_dfb


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--soa-ma", type=float, default=40.0, help="fixed SOA bias [mA]")
    p.add_argument("--dfb-max-ma", type=float, default=150.0)
    p.add_argument("--step-ma", type=float, default=2.0)
    p.add_argument("--r-out", type=float, default=1e-4, help="SOA facet power reflectivity")
    p.add_argument("--phase", type=float, default=0.0, help="SOA facet phase [rad]")
    p.add_argument("--back-wg-um", type=float, default=100.0, help="back passive WG length [um]")
    p.add_argument("--r-back", type=float, default=1e-4, help="back AR facet power reflectivity")
    p.add_argument("--phi-back", type=float, default=0.0, help="back AR facet phase [rad]")
    p.add_argument("--out", type=Path, default=Path("results"))
    args = p.parse_args()

    dev = Device(
        back_wg=PassiveSection(length=args.back_wg_um * 1e-6),
        r_back=args.r_back,
        phi_back=args.phi_back,
        r_out=args.r_out,
        phi_out=args.phase,
    )
    currents = np.arange(0, args.dfb_max_ma + args.step_ma / 2, args.step_ma) * 1e-3
    states = sweep_dfb(dev, currents, args.soa_ma * 1e-3)

    args.out.mkdir(parents=True, exist_ok=True)
    stem = f"dfb_sweep_soa{args.soa_ma:g}mA_R{args.r_out:g}_phi{args.phase:g}"
    with open(args.out / f"{stem}.csv", "w", newline="") as fh:
        out = csv.writer(fh)
        out.writerow(["i_dfb_mA", "p_back_mW", "p_front_mW", "freq_THz", "wavelength_nm",
                      "t_dfb_C", "t_soa_C", "mode_margin_per_cm"])
        for s in states:
            out.writerow([f"{v:.6f}" for v in (
                s.i_dfb * 1e3, s.p_back * 1e3, s.p_front * 1e3, s.frequency / 1e12,
                s.wavelength * 1e9, s.t_dfb - 273.15, s.t_soa - 273.15, s.margin / 100)])

    ma = currents * 1e3
    freq = np.array([s.frequency for s in states]) / 1e12
    title = f"SOA bias {args.soa_ma:g} mA, facet R = {args.r_out:g}, phase = {args.phase:g} rad"
    fig, (a, b) = plt.subplots(1, 2, figsize=(12, 4.8), layout="constrained")
    a.plot(ma, [s.p_front * 1e3 for s in states], ".-", label="front (SOA output)")
    a.plot(ma, [s.p_back * 1e3 for s in states], ".-", label="back (DFB rear)")
    a.set(xlabel="DFB bias (mA)", ylabel="Output power (mW)", title="Facet power")
    a.legend()
    b.plot(ma, freq, ".-", color="tab:green")
    b.set(xlabel="DFB bias (mA)", ylabel="Lasing frequency (THz)", title="Lasing frequency")
    b.ticklabel_format(useOffset=False)
    multi = [k for k, s in enumerate(states) if s.lasing and s.margin <= 0]
    if multi:
        b.plot(ma[multi], freq[multi], "rx", ms=9, label="no stable single mode")
        b.legend()
    to_other = lambda v: C0 / 1e3 / np.maximum(v, 1e-9)  # THz <-> nm
    b.secondary_yaxis("right", functions=(to_other, to_other)).set_ylabel("Wavelength (nm)")
    for ax in (a, b):
        ax.grid(alpha=0.3)
    fig.suptitle(title)
    fig.savefig(args.out / f"{stem}.png", dpi=150)
    print(args.out / f"{stem}.png")

    for s in states:
        print(f"{s.i_dfb*1e3:6.1f} mA  back {s.p_back*1e3:8.3f}  front {s.p_front*1e3:8.3f} mW  "
              f"{s.frequency/1e12:10.5f} THz  T {s.t_dfb-273.15:5.1f}/{s.t_soa-273.15:5.1f} C  "
              f"margin {s.margin/100:7.2f}/cm")


if __name__ == "__main__":
    main()
