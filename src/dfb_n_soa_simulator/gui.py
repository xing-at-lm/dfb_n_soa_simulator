"""Tkinter GUI for the DFB + SOA steady-state simulator."""

from __future__ import annotations

import csv
import queue
import threading
import tkinter as tk
from pathlib import Path
from tkinter import filedialog, messagebox, ttk

import matplotlib
matplotlib.use("TkAgg")
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg, NavigationToolbar2Tk
from matplotlib.figure import Figure
import numpy as np

from .params import Device, PassiveSection, Section
from .solver import State, solve


class SimulatorGUI(tk.Tk):
    def __init__(self) -> None:
        super().__init__()
        self.title("DFB + SOA Steady-State Simulator")
        self.geometry("1500x720")
        self.minsize(1020, 600)

        self._worker: threading.Thread | None = None
        self._stop_event = threading.Event()
        self._queue: queue.Queue[tuple[str, object]] = queue.Queue()
        self._states: list[State] = []
        self._last_params: dict[str, float] = {}

        self._vars: dict[str, tk.StringVar] = {}
        self._build_ui()
        self._reset_defaults()
        self.after(100, self._poll_queue)

    def _build_ui(self) -> None:
        self.columnconfigure(1, weight=1)
        self.rowconfigure(0, weight=1)

        # Left control panel
        ctrl = ttk.Frame(self, padding=10)
        ctrl.grid(row=0, column=0, sticky="nsew")

        self._add_section(
            ctrl,
            "Bias Sweep",
            [
                ("soa_ma", "SOA bias (mA)"),
                ("dfb_start_ma", "DFB start (mA)"),
                ("dfb_max_ma", "DFB max (mA)"),
                ("step_ma", "DFB step (mA)"),
            ],
        )
        self._add_section(
            ctrl,
            "Cavity & Facets",
            [
                ("back_wg_um", "Back WG length (µm)"),
                ("back_wg_loss", "Back WG loss (1/cm)"),
                ("r_back", "Back AR R_back"),
                ("phi_back", "Back phase φ_back (rad)"),
                ("dfb_len_um", "DFB length (µm)"),
                ("soa_len_um", "SOA length (µm)"),
                ("kappa_l", "κL"),
                ("r_out", "SOA front R_out"),
                ("phi_out", "SOA phase φ_out (rad)"),
            ],
        )
        self._add_section(
            ctrl,
            "Thermal",
            [
                ("t_sink_c", "Heatsink T (°C)"),
                ("r_th_dfb", "DFB R_th (K/W)"),
                ("r_th_soa", "SOA R_th (K/W)"),
                ("r_th_cross", "Crosstalk R_th (K/W)"),
            ],
        )

        # Action buttons
        btns = ttk.Frame(ctrl, padding=(0, 8, 0, 4))
        btns.pack(fill="x")
        self._run_btn = ttk.Button(btns, text="Run Sweep", command=self._start_sweep)
        self._run_btn.pack(side="left", expand=True, fill="x", padx=(0, 4))
        self._stop_btn = ttk.Button(btns, text="Stop", command=self._stop_sweep, state="disabled")
        self._stop_btn.pack(side="left", expand=True, fill="x", padx=(4, 0))

        btns2 = ttk.Frame(ctrl, padding=(0, 4, 0, 4))
        btns2.pack(fill="x")
        ttk.Button(btns2, text="Reset Defaults", command=self._reset_defaults).pack(
            side="left", expand=True, fill="x", padx=(0, 4)
        )
        self._save_btn = ttk.Button(btns2, text="Save CSV + PNG", command=self._save_results, state="disabled")
        self._save_btn.pack(side="left", expand=True, fill="x", padx=(4, 0))

        # Right plot panel
        right = ttk.Frame(self, padding=(0, 10, 10, 10))
        right.grid(row=0, column=1, sticky="nsew")
        right.rowconfigure(0, weight=1)
        right.columnconfigure(0, weight=1)

        self._fig = Figure(figsize=(12, 5.2), dpi=100, layout="constrained")
        self._ax_p, self._ax_w, self._ax_fb = self._fig.subplots(1, 3)
        self._setup_axes()

        self._canvas = FigureCanvasTkAgg(self._fig, master=right)
        self._canvas.get_tk_widget().grid(row=0, column=0, sticky="nsew")

        toolbar_frame = ttk.Frame(right)
        toolbar_frame.grid(row=1, column=0, sticky="ew")
        NavigationToolbar2Tk(self._canvas, toolbar_frame)

        # Bottom status bar
        status_frame = ttk.Frame(self, padding=(10, 4, 10, 8))
        status_frame.grid(row=1, column=0, columnspan=2, sticky="ew")
        status_frame.columnconfigure(0, weight=1)
        self._status_var = tk.StringVar(value="Ready.")
        ttk.Label(status_frame, textvariable=self._status_var).grid(row=0, column=0, sticky="w")
        self._progress = ttk.Progressbar(status_frame, mode="determinate", length=220)
        self._progress.grid(row=0, column=1, sticky="e", padx=(10, 0))

    def _add_section(self, parent: ttk.Frame, title: str, fields: list[tuple[str, str]]) -> None:
        box = ttk.LabelFrame(parent, text=title, padding=(8, 4))
        box.pack(fill="x", pady=(0, 8))
        box.columnconfigure(1, weight=1)
        for row, (key, label) in enumerate(fields):
            ttk.Label(box, text=label).grid(row=row, column=0, sticky="w", padx=(0, 8), pady=2)
            var = tk.StringVar()
            self._vars[key] = var
            ttk.Entry(box, textvariable=var, width=12).grid(row=row, column=1, sticky="ew", pady=2)

    def _reset_defaults(self) -> None:
        defaults = {
            "soa_ma": "40.0",
            "dfb_start_ma": "0.0",
            "dfb_max_ma": "150.0",
            "step_ma": "5.0",
            "back_wg_um": "100.0",
            "back_wg_loss": "5.0",
            "r_back": "1e-4",
            "phi_back": "0.0",
            "dfb_len_um": "400.0",
            "soa_len_um": "500.0",
            "kappa_l": "1.5",
            "r_out": "1e-4",
            "phi_out": "0.0",
            "t_sink_c": "25.0",
            "r_th_dfb": "60.0",
            "r_th_soa": "50.0",
            "r_th_cross": "10.0",
        }
        for k, v in defaults.items():
            self._vars[k].set(v)

    def _setup_axes(self) -> None:
        for ax in (self._ax_p, self._ax_w, self._ax_fb):
            ax.clear()
            ax.grid(alpha=0.3)
        self._ax_p.set(xlabel="DFB bias (mA)", ylabel="Output power (mW)", title="Facet power")
        self._ax_w.set(xlabel="DFB bias (mA)", ylabel="Wavelength (nm)", title="Lasing wavelength")
        self._ax_fb.set(
            xlabel="Back facet power (mW)", ylabel="Front facet power (mW)", title="Front vs. back power"
        )

    def _parse_inputs(self) -> tuple[Device, np.ndarray, float, dict[str, float]]:
        p = {k: float(v.get()) for k, v in self._vars.items()}
        if p["step_ma"] <= 0:
            raise ValueError("DFB step must be > 0.")
        if p["dfb_max_ma"] < p["dfb_start_ma"]:
            raise ValueError("DFB max must be >= DFB start.")
        if not (0.0 <= p["r_back"] < 1.0 and 0.0 <= p["r_out"] < 1.0):
            raise ValueError("Facet reflectivities must be in [0, 1).")

        dev = Device(
            back_wg=PassiveSection(
                length=p["back_wg_um"] * 1e-6,
                loss=p["back_wg_loss"] * 100.0,
            ),
            dfb=Section(length=p["dfb_len_um"] * 1e-6, r_th=p["r_th_dfb"]),
            soa=Section(length=p["soa_len_um"] * 1e-6, r_th=p["r_th_soa"], cells=50),
            kappa_l=p["kappa_l"],
            r_back=p["r_back"],
            phi_back=p["phi_back"],
            r_out=p["r_out"],
            phi_out=p["phi_out"],
            t_sink=p["t_sink_c"] + 273.15,
            r_th_cross=p["r_th_cross"],
        )
        currents = np.arange(p["dfb_start_ma"], p["dfb_max_ma"] + p["step_ma"] / 2, p["step_ma"]) * 1e-3
        return dev, currents, p["soa_ma"] * 1e-3, p

    def _start_sweep(self) -> None:
        if self._worker is not None and self._worker.is_alive():
            return
        try:
            dev, currents, i_soa, p = self._parse_inputs()
        except ValueError as exc:
            messagebox.showerror("Invalid input", str(exc))
            return

        self._states = []
        self._last_params = p
        self._stop_event.clear()
        self._progress.configure(maximum=len(currents), value=0)
        self._run_btn.configure(state="disabled")
        self._stop_btn.configure(state="normal")
        self._save_btn.configure(state="disabled")
        self._status_var.set(f"Running sweep ({len(currents)} points)...")
        self._setup_axes()
        self._canvas.draw_idle()

        self._worker = threading.Thread(
            target=self._run_worker, args=(dev, currents, i_soa), daemon=True
        )
        self._worker.start()

    def _stop_sweep(self) -> None:
        self._stop_event.set()
        self._status_var.set("Stopping...")

    def _run_worker(self, dev: Device, currents: np.ndarray, i_soa: float) -> None:
        previous: State | None = None
        try:
            for idx, current in enumerate(currents, start=1):
                if self._stop_event.is_set():
                    self._queue.put(("stopped", None))
                    return
                previous = solve(dev, float(current), i_soa, previous)
                self._queue.put(("point", (idx, len(currents), previous)))
            self._queue.put(("done", None))
        except Exception as exc:
            self._queue.put(("error", str(exc)))

    def _poll_queue(self) -> None:
        updated = False
        while True:
            try:
                kind, payload = self._queue.get_nowait()
            except queue.Empty:
                break

            if kind == "point":
                idx, total, state = payload  # type: ignore[misc]
                self._states.append(state)
                self._progress.configure(value=idx)
                wavelength_str = f"{state.wavelength*1e9:.4f} nm" if state.lasing else "below threshold"
                self._status_var.set(
                    f"[{idx}/{total}] I_dfb={state.i_dfb*1e3:.1f} mA | "
                    f"front={state.p_front*1e3:.2f} mW, back={state.p_back*1e3:.2f} mW | "
                    f"{wavelength_str} | margin={state.margin/100:.2f}/cm"
                )
                updated = True
            elif kind == "done":
                self._run_btn.configure(state="normal")
                self._stop_btn.configure(state="disabled")
                self._save_btn.configure(state="normal" if self._states else "disabled")
                self._status_var.set(f"Done ({len(self._states)} points).")
            elif kind == "stopped":
                self._run_btn.configure(state="normal")
                self._stop_btn.configure(state="disabled")
                self._save_btn.configure(state="normal" if self._states else "disabled")
                self._status_var.set(f"Stopped at {len(self._states)} points.")
            elif kind == "error":
                self._run_btn.configure(state="normal")
                self._stop_btn.configure(state="disabled")
                self._save_btn.configure(state="normal" if self._states else "disabled")
                self._status_var.set(f"Error: {payload}")
                messagebox.showerror("Simulation error", str(payload))

        if updated:
            self._redraw()

        self.after(100, self._poll_queue)

    def _redraw(self) -> None:
        self._setup_axes()
        if not self._states:
            self._canvas.draw_idle()
            return

        ma = np.array([s.i_dfb * 1e3 for s in self._states])
        p_front = np.array([s.p_front * 1e3 for s in self._states])
        p_back = np.array([s.p_back * 1e3 for s in self._states])
        wavelength = np.array([s.wavelength * 1e9 for s in self._states])

        self._ax_p.plot(ma, p_front, ".-", label="front (SOA output)")
        self._ax_p.plot(ma, p_back, ".-", label="back (DFB rear)")
        self._ax_p.legend()

        self._ax_w.plot(ma, wavelength, ".-", color="tab:green")
        self._ax_w.ticklabel_format(useOffset=False)
        self._ax_fb.plot(p_back, p_front, ".-", color="tab:purple")
        multi = [k for k, s in enumerate(self._states) if s.lasing and s.margin <= 0]
        if multi:
            self._ax_w.plot(ma[multi], wavelength[multi], "rx", ms=9, label="no stable single mode")
            self._ax_w.legend()
            self._ax_fb.plot(p_back[multi], p_front[multi], "rx", ms=9)

        p = self._last_params
        self._fig.suptitle(
            f"SOA bias {p.get('soa_ma', 0):g} mA, facet R = {p.get('r_out', 0):g}, "
            f"phase = {p.get('phi_out', 0):g} rad"
        )
        self._canvas.draw_idle()

    def _save_results(self) -> None:
        if not self._states:
            return
        p = self._last_params
        default_dir = Path("results")
        default_dir.mkdir(parents=True, exist_ok=True)
        stem = f"dfb_sweep_soa{p['soa_ma']:g}mA_R{p['r_out']:g}_phi{p['phi_out']:g}"
        path = filedialog.asksaveasfilename(
            initialdir=str(default_dir),
            initialfile=f"{stem}.csv",
            defaultextension=".csv",
            filetypes=[("CSV files", "*.csv")],
        )
        if not path:
            return
        csv_path = Path(path)
        png_path = csv_path.with_suffix(".png")
        with open(csv_path, "w", newline="") as fh:
            out = csv.writer(fh)
            out.writerow([
                "i_dfb_mA", "p_back_mW", "p_front_mW", "freq_THz", "wavelength_nm",
                "t_dfb_C", "t_soa_C", "mode_margin_per_cm",
            ])
            for s in self._states:
                out.writerow([
                    f"{v:.6f}"
                    for v in (
                        s.i_dfb * 1e3, s.p_back * 1e3, s.p_front * 1e3,
                        s.frequency / 1e12, s.wavelength * 1e9,
                        s.t_dfb - 273.15, s.t_soa - 273.15, s.margin / 100,
                    )
                ])
        self._fig.savefig(png_path, dpi=150)
        self._status_var.set(f"Saved {csv_path.name} and {png_path.name}")


def main() -> None:
    app = SimulatorGUI()
    app.mainloop()


if __name__ == "__main__":
    main()
