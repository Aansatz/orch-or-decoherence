# Orch-OR vs. Decoherence: Open Quantum Systems Simulations

A hybrid **Python (`NumPy` / `Matplotlib`)** and **Wolfram Language** computational physics study investigating whether **Diósi–Penrose gravitational objective reduction ($\tau_{\mathrm{OR}}$)** can outpace **physiological thermal/ionic decoherence ($\tau_{\mathrm{dec}}$)** in neuronal microtubules at $T = 310\ \mathrm{K}$—and quantifying the exact open-quantum-systems regimes (Decoherence-Free Subspaces, Non-Markovian memory, Debye–Yukawa screening, and Motional Narrowing) that extend coherence in warm biological environments.

> **Scope Note:** This repository is a quantitative open-quantum-systems benchmark calibrated to peer-reviewed biophysical constants and underground experimental bounds (Gran Sasso, XENONnT). It is an exploratory physics analysis, not a biological proof of Orch-OR.

---

## Repository Structure

    orch-or-decoherence/
    ├── scripts/
    │   └── orch_or_experiments.py           # Self-contained Python engine (NumPy + Matplotlib, zero SciPy)
    ├── notebooks/
    │   └── experiments_1_5_corrected.wl     # Synchronized Wolfram Language implementation (Experiments 1–5)
    ├── figures/
    │   ├── 01_phase_diagram_xenonnt.png     # Exact sphere/nuclear E_G, XENONnT bound & 2D phase diagrams
    │   ├── 02_tubulin_pair_dfs.png          # 4x4 Lindblad: Interaction-picture fidelity, purity & concurrence
    │   ├── 03_nonmarkovian_pseudomode.png   # Structured bath: Exact EP2 (kappa/g=4), BLP backflow & finite-T
    │   ├── 04_debye_yukawa_budget.png       # Consistent linear vs. quadratic Yukawa screening at 310 K
    │   └── 05_symmetry_vs_memory.png        # 8x8 thermal RTN Lindblad: Resonant valley vs. motional narrowing
    ├── requirements.txt
    ├── LICENSE
    └── README.md

---

## Literature-Calibrated Physical Parameters

All five experiments share a unified SI parameter set anchored to primary biophysical and experimental-physics literature:

| Parameter | Symbol | Value | Primary Reference |
| :--- | :---: | :---: | :--- |
| Physiological temperature | $T$ | $310.0\ \mathrm{K}$ ($37^\circ\mathrm{C}$) | Tegmark (2000) |
| Bulk water dielectric constant ($310\ \mathrm{K}$) | $\varepsilon_r$ | $74.2$ | Standard $310\ \mathrm{K}$ water |
| Physiological ionic strength | $I$ | $150\ \mathrm{mM}$ ($150\ \mathrm{mol\,m^{-3}}$) | Intracellular cytosol |
| Debye screening length ($310\ \mathrm{K}, 150\ \mathrm{mM}$) | $\lambda_D$ | $0.78\ \mathrm{nm}$ | Debye–Hückel |
| Tubulin dimer mass ($\sim 110\ \mathrm{kDa}$) | $m_{\mathrm{tub}}$ | $1.8266 \times 10^{-22}\ \mathrm{kg}$ | Hagan, Hameroff & Tuszyński (2002) |
| Effective monomer radius / MT outer diameter | $r_{\mathrm{tub}},\ D_{\mathrm{MT}}$ | $2.0\ \mathrm{nm},\ 25\ \mathrm{nm}$ | Hagan et al. (2002) |
| Heavy nuclei per tubulin dimer (C, N, O) | $N_{\mathrm{nuc}},\ r_{\mathrm{nuc}}$ | $8{,}000,\ 2.5\ \mathrm{fm}$ | Hameroff & Penrose (2014) |
| Axial tubulin dipole moment | $p_z$ | $337\ \mathrm{D}$ ($1.124 \times 10^{-27}\ \mathrm{C\,m}$) | Hagan et al. (2002) |
| Gran Sasso DP cutoff lower bound ($95\%$ C.L.) | $R_0^{\mathrm{GS}}$ | $0.54\ \text{Å}$ ($5.4 \times 10^{-11}\ \mathrm{m}$) | Donadi et al. (2021, *Nat. Phys.*) |
| XENONnT DP cutoff lower bound ($95\%$ C.L.) | $R_0^{\mathrm{Xe}}$ | $4.5\ \text{Å}$ ($4.5 \times 10^{-10}\ \mathrm{m}$) | XENONnT / Derakhshani et al. (2022) |

---

## Experiments, Governing Equations & Results

### Experiment 1: First-Principles Timescales & XENONnT-Constrained Phase Diagrams
Compares the Diósi–Penrose collapse timescale $\tau_{\mathrm{OR}} = \hbar / (N E_G^{(1)}(a))$ against ionic decoherence $\tau_{\mathrm{dec}} \propto N^{-\alpha} a^{-1}$ across $N \in [1, 10^{12}]$ tubulins and superposition displacements $a \in [10^{-15}, 10^{-8}]\ \mathrm{m}$. The gravitational self-energy uses the exact $C^1$-continuous overlap integral for two uniform spheres of mass $M$ and radius $R$ ($u = s/R$):

$$E_G^{\mathrm{sphere}}(s; M, R) = \begin{cases} \dfrac{G M^2}{R}\left(\dfrac{1}{2}u^2 - \dfrac{3}{16}u^3 + \dfrac{1}{160}u^5\right), & u \le 2 \\ \dfrac{G M^2}{R}\left(\dfrac{6}{5} - \dfrac{1}{u}\right), & u > 2 \end{cases}$$

* **Impact of Experimental Bounds:** Underground radiation searches (Gran Sasso $R_0 > 0.54\ \text{Å}$, XENONnT $R_0 > 4.5\ \text{Å}$) rule out the unconstrained nuclear-scale mass separation ($r_{\mathrm{nuc}} \approx 2.5\ \mathrm{fm}$), suppressing single-tubulin $E_G^{(1)}$ back toward the uniform-protein-sphere floor.
* **Scaling Gap:** Under independent noise ($\alpha = 1$), $N$ cancels exactly from $\tau_{\mathrm{dec}} / \tau_{\mathrm{OR}}$, leaving a minimum gap of **$\sim 21$ orders of magnitude** ($\log_{10}(\tau_{\mathrm{dec}}/\tau_{\mathrm{OR}}) \in [-27, -21]$). Under collective superdecoherence ($\alpha = 2$), increasing $N$ widens the gap to **$-38$ orders of magnitude**. Even replacing Tegmark's monopole ($18e$) with Hagan's axial dipole ($337\ \mathrm{D}$) at $\varepsilon_r = 74.2$ shifts $\tau_{\mathrm{dec}}^{(1)}$ up by only $\sim 1.25$ orders of magnitude.

![Experiment 1: Phase Diagrams and XENONnT Bounds](figures/01_phase_diagram_xenonnt.png)

---

### Experiment 2: Interacting Tubulin Pair — Superdecoherence vs. DFS Shielding
Solves the $4 \times 4$ Lindblad master equation for two coupled tubulins under spatial noise correlation $c \in [0, 1]$:

$$\dot{\rho} = -i[H, \rho] + c\gamma\,\mathcal{D}[\sigma_z^{(1)} + \sigma_z^{(2)}]\rho + (1-c)\gamma\left(\mathcal{D}[\sigma_z^{(1)}]\rho + \mathcal{D}[\sigma_z^{(2)}]\rho\right)$$

$$H = \frac{\omega}{2}(\sigma_z^{(1)} + \sigma_z^{(2)}) + J\,\sigma_x^{(1)}\otimes\sigma_x^{(2)}, \qquad \omega = 1.0,\ J = 0.4,\ \gamma = 0.5$$

* **Unitary-Free Diagnostics:** Evaluating fidelity in the interaction picture $F_{\mathrm{int}}(t) = \langle\psi_0|e^{iHt}\rho(t)e^{-iHt}|\psi_0\rangle$ alongside unitary-invariant **Wootters Concurrence $\mathcal{C}(t)$** and **Purity $\mathrm{Tr}(\rho^2)$** cleanly separates genuine decoherence from Hamiltonian precession.
* **Key Result ($\omega t = 5.0$, $c = 0.95$):** The symmetric Bell state $|\Phi^+\rangle$ suffers **superdecoherence** ($F_{\mathrm{int}} \approx 0.51$, $\mathcal{C} \approx 0.01$), whereas the antisymmetric singlet $|\Psi^-\rangle$ resides in a **Decoherence-Free Subspace (DFS)** and retains $F_{\mathrm{int}} \approx 0.80$, $\mathcal{C} \approx 0.61$, and $\mathrm{Tr}(\rho^2) \approx 0.68$.

![Experiment 2: Interacting Tubulin Pair DFS](figures/02_tubulin_pair_dfs.png)

---

### Experiment 3: Structured Biological Bath (Pseudomode Model) — Exact EP2 & Finite-T Suppression
Models a tubulin qubit coupled via Jaynes–Cummings interaction $H = g(\sigma_+ a + \sigma_- a^\dagger)$ to a damped structured bath mode truncated to $n_{\mathrm{bath}} = 12$ Fock states with thermal occupation $\bar{n}_{\mathrm{th}}$:

$$\dot{\rho} = -i[H, \rho] + \kappa(\bar{n}_{\mathrm{th}} + 1)\,\mathcal{D}[I_2 \otimes a]\rho + \kappa\bar{n}_{\mathrm{th}}\,\mathcal{D}[I_2 \otimes a^\dagger]\rho$$

* **Exact Exceptional Point (EP2):** In the single-excitation zero-temperature manifold, eigenvalues transition from oscillatory to overdamped at $\sqrt{g^2 - \kappa^2/16} = 0 \rightarrow \mathbf{\kappa/g = 4.0}$, where BLP-type coherence backflow BLP coherence backflow vanishes identically ($\mathcal{N}_C = 0.000$).
* **UV vs. Thermal Modes:** High-frequency optical/UV excitations (e.g., tryptophan $\pi$-electron networks, $\hbar\omega \gg k_B T \rightarrow \bar{n}_{\mathrm{th}} \approx 0$) sustain strong non-Markovian coherence revivals at $\kappa/g = 0.3$ ($\mathcal{N}_C = 2.22$). Introducing finite thermal bath occupation rapidly suppresses revivals: n_th = 0.5 -> N_C = 0.53; n_th = 1.5 -> N_C = 0.09.

![Experiment 3: Non-Markovian Pseudomode Bath](figures/03_nonmarkovian_pseudomode.png)

---

### Experiment 4: Consistent Debye–Yukawa Screening Budget ($310\ \mathrm{K}$, $\lambda_D = 0.78\ \mathrm{nm}$)
Tests whether electrostatic Debye screening around an ion-free cavity of radius $D$ can close the single-tubulin ($N = 1$, optimistic $q = 1e$) gap using the consistent Yukawa force ratio $F_{\mathrm{Yuk}}/F_{\mathrm{Coul}} = (1 + D/\lambda_D)\,e^{-D/\lambda_D}$ under both scaling laws:

$$\frac{\tau_{\mathrm{dec}}^{\mathrm{Yuk}}}{\tau_{\mathrm{dec}}^{\mathrm{bare}}} = \left(\frac{e^{D/\lambda_D}}{1 + D/\lambda_D}\right)^p, \qquad p = 1\ \text{(linear impulse)},\quad p = 2\ \text{(Born–Markov quadratic)}$$

* **Break-Even Against Microtubule Geometry ($a = 1\ \mathrm{nm}$, XENONnT-consistent):**
  * **Linear impulse ($p = 1$):** Requires $D \approx \mathbf{36.6\ \mathrm{nm}}$—larger than the entire $25\ \mathrm{nm}$ outer diameter of a microtubule.
  * **Born–Markov quadratic ($p = 2$):** Requires $D \approx \mathbf{20.0\ \mathrm{nm}}$ even for the most optimistic $N = 1, q = 1e$ assumption. Thus, passive Debye screening alone cannot plausibly bridge the physiological decoherence gap.

![Experiment 4: Debye-Yukawa Screening Budget](figures/04_debye_yukawa_budget.png)

---

### Experiment 5: Broken Symmetry ($\delta$) vs. Bath Memory ($\kappa/g$) — $8 \times 8$ Thermal RTN Lindblad
Couples the tubulin pair to a thermally fluctuating two-level bath (Random Telegraph Noise limit, $\rho_B(0) = I_2/2$, $\kappa_\downarrow = \kappa_\uparrow = \kappa/2$) with asymmetric coupling $\delta \in [0, 1]$ and consistent ground-state sign $H_B = -\frac{\omega_B}{2}\sigma_z^{(B)}$:

$$H = J\,\sigma_x^{(1)}\sigma_x^{(2)} - \frac{\omega_B}{2}\sigma_z^{(B)} + g\left(\sigma_z^{(1)} + (1-\delta)\sigma_z^{(2)}\right)\sigma_x^{(B)}$$

* **Non-Monotonic Survival Landscape:** At $\delta = 0$, $|\Psi^-\rangle$ is perfectly protected (exact DFS). When biological disorder breaks symmetry ($\delta = 0.5$), decoherence is **non-monotonic** in the bath switching rate $\kappa/g$:
  * **Resonant Decoherence Valley ($\kappa/g \approx 1.00$):** Fastest decay to the exact accessible single-parity 2D subspace floor ($F = 1/2$), with $\langle F \rangle_{t\in[1,10]} = 0.540$.
  * **Non-Markovian Slow Bath ($\kappa/g = 0.1$):** Produces strong coherent fidelity revivals ($F_{\mathrm{peak}} \approx 0.85$ near $gt \approx 6$).
  * **Motional Narrowing / Zeno Suppression ($\kappa/g = 15.0$):** Rapid bath fluctuations average out the asymmetric perturbation, preserving $F(10) = 0.637$.

![Experiment 5: Broken Symmetry vs. Bath Memory](figures/05_symmetry_vs_memory.png)

### Experiment 6: Scalable Many-Body Tubulin Chain (Sparse Liouvillian + Arnoldi–Krylov)

Extends the dense 2/3-qubit RK4 benchmarks to $N \in \{2, 4, 6\}$ interacting tubulins ($d = 2^N$, Liouvillian dimension $d^2 \le 4096$) using `scipy.sparse` CSR superoperators and a first-principles Arnoldi–Krylov subspace propagator ($m_{\mathrm{Krylov}} \le 16$). Under an $S_z$-conserving XY chain with correlated dephasing ($c = 0.95$), the $|\mathrm{GHZ}_N\rangle$ state exhibits quadratic superdecoherence,

$$\Gamma_{\mathcal{P}}^{\mathrm{GHZ}}(0) = 2\gamma\left[c N^2 + (1 - c)N\right],$$

whereas the dimer-singlet chain $|\Psi^-\rangle^{\otimes N/2}$ inside the $S_z = 0$ DFS cancels collective dephasing identically and leaks only linearly as $\Gamma_{\mathcal{P}}^{\mathrm{DFS}}(0) = 2\gamma(1 - c)N$. The resulting DFS protection advantage diverges linearly with chain length (**39×** at $N = 2$, **77×** at $N = 4$, **115×** at $N = 6$), while Arnoldi–Krylov reproduces exact analytical GHZ trajectories and preserves $\operatorname{Tr}(\rho) = 1$.

![Experiment 6: Scalable Many-Body Tubulin Chain](figures/06_scalable_chain_krylov.png)
---

## Summary of Quantitative Findings

| Experiment | Regime / Test Condition | Key Quantitative Metric | Physical Takeaway |
| :--- | :--- | :--- | :--- |
| **1. Phase Diagram** | XENONnT $R_0 = 4.5\ \text{Å}$, $N \in [1, 10^{12}]$ | $\log_{10}(\tau_{\mathrm{dec}}/\tau_{\mathrm{OR}}) \le -21$ ($\alpha=1$), $-38$ ($\alpha=2$) | Experimental $R_0$ bounds eliminate nuclear-scale $E_G$ enhancement |
| **2. Tubulin Pair** | $c = 0.95,\ \omega t = 5.0$ | $\Phi^+: F_{\mathrm{int}}=0.51,\ \mathcal{C}=0.01$ vs. $\Psi^-: F_{\mathrm{int}}=0.80,\ \mathcal{C}=0.61$ | DFS preserves singlet entanglement |
| **3. Structured Bath** | $\kappa/g = 0.3$ vs. $4.0$ (EP2) | $\mathcal{N}_C = 2.22$ ($\bar{n}_{\mathrm{th}}=0$) $\rightarrow 0.09$ ($\bar{n}_{\mathrm{th}}=1.5$); EP2 $= 0.000$ | Non-Markovian revivals survive in UV modes but collapse in thermal baths |
| **4. Debye Screening** | $310\ \mathrm{K}$, $\lambda_D = 0.78\ \mathrm{nm}$, $a = 1\ \mathrm{nm}$ | Break-even $D = 36.6\ \mathrm{nm}$ ($p=1$) / $20.0\ \mathrm{nm}$ ($p=2$) | Passive ion exclusion cannot plausibly close the gap within $25\ \mathrm{nm}$ MT scale |
| **5. Thermal RTN ($8\times 8$)** | $\delta = 0.5$, $gt \in [0, 10]$ | Valley $\kappa/g = 1.00$ ($\langle F\rangle = 0.540$); Fast $\kappa/g = 15$: $F(10) = 0.637$ | Both slow memory and fast motional narrowing outperform resonant noise |
| **6. Many-Body Chain (Krylov)** | $N \in \{2, 4, 6\}$, $c = 0.95$ ($d^2 \le 4096$) | $\Gamma_{\mathcal{P}}(0)$ ratio: $39\times \rightarrow 77\times \rightarrow 115\times$ | $O(N^2)$ GHZ superdecoherence vs. $O(N)$ DFS leakage |
---

## Quick Start & Reproducibility

### Python (Zero SciPy Dependency)
    pip install -r requirements.txt
    python3 scripts/orch_or_experiments.py

All five publication-grade dashboards are generated deterministically inside `figures/`.

### Wolfram Language
Open `notebooks/experiments_1_5_corrected.wl` in Mathematica or Wolfram Cloud and evaluate to reproduce the synchronized symbolic/numerical `NDSolveValue` solutions.

---

## References

* **Penrose, R. (1996):** *On Gravity's Role in Quantum State Reduction*, Gen. Relativ. Gravit. 28, 581–600.
* **Tegmark, M. (2000):** *Importance of quantum decoherence in brain processes*, Phys. Rev. E 61, 4194–4206.
* **Hagan, S., Hameroff, S. R., & Tuszyński, J. A. (2002):** *Quantum computation in brain microtubules: Decoherence and biological feasibility*, Phys. Rev. E 65, 061901.
* **Hameroff, S., & Penrose, R. (2014):** *Consciousness in the universe: A review of the 'Orch OR' theory*, Phys. Life Rev. 11, 39–78.
* **Donadi, S., Piscicchia, K., Curceanu, C., Diósi, L., Laubenstein, M., & Bassi, A. (2021):** *Underground test of gravity-related wave function collapse*, Nature Physics 17, 74–78.
* **Derakhshani, M., et al. (2022):** *At the crossroad of the search for spontaneous radiation and the Orch OR consciousness theory*, Phys. Life Rev. 42, 8–14.
* **Babcock, N. S., et al. (2024):** *Ultraviolet Superradiance from Mega-Networks of Tryptophan in Biological Architectures*, J. Phys. Chem. B 128, 4035–4046.
* **Lidar, D. A., Chuang, I. L., & Whaley, K. B. (1998):** *Decoherence-Free Subspaces for Quantum Computation*, Phys. Rev. Lett. 81, 2594.
* **Breuer, H.-P., Laine, E.-M., & Piilo, J. (2009):** *Measure for the Degree of Non-Markovian Behavior of Quantum Processes in Open Systems*, Phys. Rev. Lett. 103, 210401.
