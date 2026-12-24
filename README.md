# dfb_n_soa_simulator

Simulator for distributed feedback (DFB) lasers and semiconductor optical amplifiers (SOAs).

## Overview

Steady-state model of a 1310 nm quarter-wave-shifted DFB followed by an SOA with a
reflective output facet. The two sections are solved as one cavity: coupled-mode
equations, local carrier density (spatial hole burning, SOA saturation by both
waves) and self-heating are all satisfied together.

```bash
python scripts/sweep_dfb_bias.py                 # SOA 40 mA, R = 1e-4, phase 0
python scripts/sweep_dfb_bias.py --soa-ma 30 --r-out 1e-5 --phase 1.57
```

Each run writes a plot and a CSV to `results/`. `mode_margin_per_cm` is the extra
modal gain the next mode needs to lase; zero or below means no stable single mode.

Device defaults in `params.py` are generic literature-style values, not a
calibrated device. Reflectivities are power reflectivities.

Limits: no spontaneous emission (power is exactly zero below threshold, and
unsaturated SOA gain is overestimated), no dynamics (feedback instability is not
detected), and no gap or reflection between the DFB and the SOA. The facet phase
is defined at the reference index, so bias also tunes the total feedback phase.

## Layout

- `src/dfb_n_soa_simulator/params.py` — device parameters
- `src/dfb_n_soa_simulator/solver.py` — solver
- `scripts/sweep_dfb_bias.py` — DFB bias sweep and plots
- `tests/` — validation (`python -m pytest`, about 2 minutes)

## Setup

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -e '.[test]'
```
