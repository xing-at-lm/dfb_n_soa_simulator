# DFB + SOA Steady-State Model and Solver

This document describes the physical models in `src/dfb_n_soa_simulator/params.py` and the numerical solver algorithm in `src/dfb_n_soa_simulator/solver.py`.

---

## 1. Device Geometry

The simulator models a 1310 nm quarter-wave-shifted distributed feedback (DFB) laser integrated with a semiconductor optical amplifier (SOA) on the front side and a short passive waveguide with an AR-coated facet on the back side. Because both facets have finite reflectivity, all three sections are solved together as a single coupled cavity.

```mermaid
flowchart LR
    BF["Back AR Facet<br/>R_back, φ_back"] --- WG["Back Passive WG<br/>L_back, α_back"]
    WG --- DFB1["DFB Left<br/>κ, I_dfb, T_dfb"]
    DFB1 --- PS["λ/4 Phase Shift<br/>Δφ = π/2"]
    PS --- DFB2["DFB Right<br/>κ, I_dfb, T_dfb"]
    DFB2 --- SOA["SOA<br/>κ = 0, I_soa, T_soa"]
    SOA --- FF["Front AR Facet<br/>R_out, φ_out"]
```

- **Back passive waveguide (`back_wg`):** uniform, no carrier injection, no grating ($\kappa = 0$).
- **DFB (`dfb`):** active region with index-coupled grating ($\kappa = \kappa L / L_{\text{dfb}}$) and a discrete phase shift (default $\pi/2$, i.e. $\lambda/4$) at `shift_position` (default $0.5$).
- **SOA (`soa`):** active region with $\kappa = 0$, independently biased (`i_soa`) and thermally coupled to the DFB.

---

## 2. Optical Coupled-Mode Model

### 2.1 Coupled-Mode Equations

Using the time convention $e^{+i\omega t}$ and normalizing the forward- and backward-traveling slowly varying envelopes $R(z)$ and $S(z)$ so that $|R(z)|^2$ and $|S(z)|^2$ are optical powers in watts, the steady-state coupled-mode equations are:

$$
\frac{dR}{dz} = s R - i\kappa S, \qquad
\frac{dS}{dz} = -s S + i\kappa R
$$

where the local complex propagation constant is:

$$
s(z) = \frac{1}{2}\big(\Gamma g(z) - \alpha_i\big) - i\delta(z)
$$

- $\Gamma$: optical confinement factor
- $g(z)$: compressed material gain $[\text{m}^{-1}]$
- $\alpha_i$: internal waveguide loss $[\text{m}^{-1}]$
- $\delta(z)$: local Bragg detuning $[\text{m}^{-1}]$

### 2.2 Detuning, Thermal Shift, and Linewidth Enhancement

In each active cell at temperature $T$ and optical frequency $\nu = \nu_{\text{ref}} + \Delta\nu$ (with $\nu_{\text{ref}} = c_0 / \lambda_{\text{Bragg}}$):

$$
\delta(z) = \frac{2\pi n_g}{c_0}\Delta\nu
+ \frac{2\pi}{\lambda_{\text{Bragg}}}\frac{dn}{dT}(T - T_{\text{ref}})
- \frac{1}{2}\alpha_H\big(\Gamma g(z) - \Gamma g_{\text{ref}}\big)
$$

where:
- $\dfrac{dn}{dT} = \dfrac{d\lambda}{dT}\dfrac{n_g}{\lambda_{\text{Bragg}}}$ captures the thermal index shift (default $d\lambda/dT = 0.09\ \text{nm/K}$),
- $\alpha_H$ is the linewidth enhancement (Henry) factor, coupling carrier-density/gain variations to refractive index.

### 2.3 Exact Cell Transfer and Phase Shift

Each active section is divided into uniform cells of length $h = L / N_{\text{cells}}$. Over a uniform cell with constant $s$ and $\kappa$, the exact transfer matrix (`cell_step`) is:

$$
\gamma = \sqrt{s^2 + \kappa^2}
$$

$$
\begin{pmatrix} R(z+h) \\ S(z+h) \end{pmatrix}
=
\begin{pmatrix}
\cosh(\gamma h) + s\,\dfrac{\sinh(\gamma h)}{\gamma} & -i\kappa\,\dfrac{\sinh(\gamma h)}{\gamma} \\
i\kappa\,\dfrac{\sinh(\gamma h)}{\gamma} & \cosh(\gamma h) - s\,\dfrac{\sinh(\gamma h)}{\gamma}
\end{pmatrix}
\begin{pmatrix} R(z) \\ S(z) \end{pmatrix}
$$

At the phase-shift cell boundary inside the DFB, the envelopes jump by:

$$
R \leftarrow R\,e^{-i\Delta\phi}, \qquad S \leftarrow S\,e^{+i\Delta\phi}
$$

where $\Delta\phi = \pi/2$ corresponds to a $\lambda/4$ shift.

### 2.4 Back Passive Waveguide and Facet Boundary Conditions

At the **back AR facet** ($z = -L_{\text{back}}$), the backward wave leaving the chip has amplitude $S_0 = e^{\ln P_{\text{rear}}/2}$, giving:

$$
P_{\text{back}} = (1 - R_{\text{back}})|S_0|^2, \qquad
R(-L_{\text{back}}) = \sqrt{R_{\text{back}}}\,e^{i\phi_{\text{back}}} S_0
$$

Propagating across the uniform passive waveguide ($s_{\text{back}} = -\frac{1}{2}\alpha_{\text{back}} - i\frac{2\pi n_{g,\text{back}}}{c_0}\Delta\nu$) to the DFB rear boundary ($z = 0$):

$$
R(0) = R(-L_{\text{back}})\,e^{s_{\text{back}} L_{\text{back}}}, \qquad
S(0) = S_0\,e^{-s_{\text{back}} L_{\text{back}}}
$$

At the **front SOA facet**, the round-trip condition $S_{\text{out}} = \sqrt{R_{\text{out}}}\,e^{i\phi_{\text{out}}} R_{\text{out}}$ is referred back to the DFB/SOA junction for numerical conditioning:

$$
r_{\text{eff}} = \sqrt{R_{\text{out}}}\,\exp\!\left(i\phi_{\text{out}} + 2\sum_{k \in \text{SOA}} s_k h_{\text{soa}}\right)
$$

$$
\text{residual} = \frac{S_{\text{junction}} - r_{\text{eff}} R_{\text{junction}}}{S_0} = 0
$$

The front output power is $P_{\text{front}} = (1 - R_{\text{out}})|R_{\text{out}}|^2$.

---

## 3. Material Gain and Carrier Rate Equation

### 3.1 Logarithmic Gain Model

For carrier density $N$, section temperature $T$, and wavelength $\lambda = c_0 / \nu$:

$$
\lambda_{\text{peak}}(T) = \lambda_{\text{peak},0} + \frac{d\lambda_{\text{peak}}}{dT}(T - T_{\text{ref}})
$$

$$
g_0(T, \lambda) = g_{0,\text{ref}}\,\exp\!\left(-\frac{T - T_{\text{ref}}}{T_{0,\text{gain}}}\right)
\left[1 - \left(\frac{\lambda - \lambda_{\text{peak}}(T)}{\Delta\lambda_g}\right)^2\right]
$$

$$
N_{\text{tr}}(T) = N_{\text{tr,ref}}\,\exp\!\left(\frac{T - T_{\text{ref}}}{T_{0,N_{\text{tr}}}}\right)
$$

$$
g(N, T, \lambda) = g_0(T, \lambda)\,\ln\!\left(\frac{N + N_s}{N_{\text{tr}}(T) + N_s}\right)
$$

### 3.2 Local Steady-State Carrier Balance

In every cell, given total local optical power $P(z) = |R(z)|^2 + |S(z)|^2$, the photon flux density and gain-compression factor are:

$$
\Phi = \frac{\Gamma P \lambda}{h c_0 A_{\text{act}}}, \qquad
\text{compress} = 1 + \varepsilon \Phi \frac{n_g}{c_0}
$$

where $A_{\text{act}} = w \cdot d$ is the active cross-sectional area. The steady-state carrier density $N(z)$ solves:

$$
A N + B N^2 + C(T) N^3 + \frac{g(N, T, \lambda)}{\text{compress}}\,\Phi = \frac{\eta_i I}{q A_{\text{act}} L}
$$

with temperature-dependent Auger coefficient $C(T) = C_{\text{ref}}\exp\big((T - T_{\text{ref}})/T_{0,\text{Auger}}\big)$. This scalar equation is solved by Newton iteration in every cell, which naturally captures **spatial hole burning** in the DFB and **bidirectional gain saturation** in the SOA.

---

## 4. Thermal Model

Each active section has electrical input power $I(V_0 + I R_s)$ minus net optical power extracted from that section:

$$
Q_{\text{dfb}} = I_{\text{dfb}}(V_{0,\text{dfb}} + I_{\text{dfb}} R_{s,\text{dfb}}) - (P_{\text{junc}} + P_{\text{back,flux}})
$$

$$
Q_{\text{soa}} = I_{\text{soa}}(V_{0,\text{soa}} + I_{\text{soa}} R_{s,\text{soa}}) - (P_{\text{exit}} - P_{\text{junc}})
$$

where $P_{\text{back,flux}} = |S(0)|^2 - |R(0)|^2$, $P_{\text{junc}} = |R_{\text{junc}}|^2 - |S_{\text{junc}}|^2$, and $P_{\text{exit}} = |R_{\text{out}}|^2 - |S_{\text{out}}|^2$.

Section temperatures follow a 2-node linear thermal network with self-heating and DFB–SOA thermal crosstalk:

$$
T_{\text{dfb}} = T_{\text{sink}} + R_{\text{th,dfb}} Q_{\text{dfb}} + R_{\text{th,cross}} Q_{\text{soa}}
$$

$$
T_{\text{soa}} = T_{\text{sink}} + R_{\text{th,soa}} Q_{\text{soa}} + R_{\text{th,cross}} Q_{\text{dfb}}
$$

---

## 5. Solver Algorithm

### 5.1 Four-Unknown Steady-State System

A lasing steady state is a root of the 4-component nonlinear system $F(x) = 0$ in the unknown vector:

$$
x = \begin{pmatrix} \ln P_{\text{rear}} \\ \Delta\nu \\ T_{\text{dfb}} \\ T_{\text{soa}} \end{pmatrix}, \qquad
F(x) = \begin{pmatrix}
\operatorname{Re}\big(\text{residual}(x)\big) \\
\operatorname{Im}\big(\text{residual}(x)\big) \\
T_{\text{dfb}} - T_{\text{dfb,calc}}(x) \\
T_{\text{soa}} - T_{\text{soa,calc}}(x)
\end{pmatrix} = 0
$$

All candidate states are evaluated in vectorized NumPy batches inside `propagate()`. Within each active cell, two midpoint predictor–corrector iterations refine the midpoint power $|R_m|^2 + |S_m|^2$ and carrier density before stepping across the full cell.

### 5.2 Damped Batch Newton (`newton_batch`)

Given one or many initial guesses $x_0$:
1. Compute the $4 \times 4$ Jacobian by forward finite differences in a single batched `equations()` call.
2. Scale Jacobian columns by step limits (`[1.0, 20 GHz, 3 K, 3 K]`) and drop singular or out-of-bounds candidates.
3. Compute the Newton step $\Delta x$, clamp to the step limits, and evaluate 7 backtracking scales ($2^0, 2^{-1}, \dots, 2^{-6}$) in parallel, keeping the minimum-norm step.
4. Accept convergence when $\|F(x)\|_\infty < 10^{-8}$.

### 5.3 Competing Modes & Gain Margin (`cavity_modes`)

To check whether a lasing solution is single-mode stable, the solver freezes the converged spatial profile $s(z)$ and searches for all complex roots $\zeta$ of the linear boundary condition (`frozen_residual`) where $s(z) \leftarrow s(z) + \zeta$:

- $2\operatorname{Re}(\zeta)$ is the **extra modal gain** $[\text{m}^{-1}]$ a mode would need to reach threshold.
- $-\operatorname{Im}(\zeta)$ is the detuning shift relative to the lasing mode.

A dense 2D seed grid in $(\operatorname{Re}\zeta, \operatorname{Im}\zeta)$ — with imaginary spacing guaranteed to place at least 6 seeds per longitudinal mode of the full cavity ($L_{\text{back}} + L_{\text{dfb}} + L_{\text{soa}}$) — is refined by vectorized complex Newton iteration.

- The lasing mode sits at $\zeta = 0$.
- The **side-mode gain margin** is `margin = 2 * Re(zeta_next)` for the competing mode with the smallest $\operatorname{Re}(\zeta)$.
- `margin > 0` means all other modes are below threshold (stable single mode); `margin <= 0` means another mode has net excess gain.

### 5.4 Bias-Sweep Continuation and Global Search (`solve`, `follow`, `all_solutions`)

At each bias point $(I_{\text{dfb}}, I_{\text{soa}})$:

1. **Mode continuation (`follow`):** If the previous bias point had a stable lasing mode (`margin > 0`), extrapolate $(T_{\text{dfb}}, T_{\text{soa}}, \Delta\nu)$ from the dark-temperature shift and run `newton()`. If the mode is lost or becomes unstable, recursively halve the bias step (down to $1/16$) to track across sharp kinks.
2. **Threshold check:** If continuation is unavailable or fails, evaluate the unsaturated (dark) profile at negligible optical power ($10^{-30}\ \text{W}$) and run `cavity_modes()`. If no mode has $\operatorname{Re}(\zeta) \le 0$, the device is below threshold (`lasing=False`, $P = 0$).
3. **Global search (`all_solutions`):** Above threshold, evaluate $|\text{residual}|$ on a 2D grid of $(\ln P_{\text{rear}}, \Delta\nu)$ with frequency spacing resolving the full cavity's longitudinal modes. Every local minimum on the grid is refined in parallel with `newton_batch()`, deduplicated, scored by `margin`, and the highest-margin solution is selected.

---

## 6. Key Assumptions and Limitations

- **No spontaneous emission (ASE):** Below threshold, output power is identically zero; unsaturated SOA gain at very low input power is overestimated.
- **Steady-state only:** The solver finds CW equilibrium modes and their side-mode gain margins, but does not perform small-signal or time-domain stability analysis (e.g., feedback-induced self-pulsation or coherence collapse).
- **Ideal internal junctions:** No reflection or coupling loss is modeled at the back-WG/DFB or DFB/SOA interfaces.
- **Single temperature per active section:** Each active section (DFB and SOA) has one uniform temperature; axial thermal gradients are not modeled.
