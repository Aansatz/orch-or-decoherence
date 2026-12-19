"""
Orch-OR vs. Decoherence: Literature-Calibrated Open Quantum Systems Simulations
==============================================================================
Five self-contained numerical experiments (NumPy + Matplotlib, zero SciPy):
  1. Exact Uniform-Sphere & Nuclear Diosi-Penrose E_G(a) + XENONnT R_0 Bound vs. Tegmark/Hagan
  2. Interacting Tubulin Pair (4x4 Lindblad): Interaction-Picture Fidelity, Purity & Concurrence
  3. Structured Biological Bath (12x12 Pseudomode): Exact EP2 (kappa/g=4), BLP Backflow & Finite-T
  4. Consistent Debye/Yukawa Screening Budget (310 K, lambda_D = 0.78 nm): Linear vs. Quadratic
  5. Broken Symmetry vs. Bath Memory (8x8 Thermal RTN Lindblad): Resonant Valley & Motional Narrowing
"""

import os
import numpy as np
import matplotlib.pyplot as plt

os.makedirs("figures", exist_ok=True)

# =============================================================================
# 1. LITERATURE-VALIDATED SI & BIOPHYSICAL CONSTANTS
# =============================================================================
HBAR = 1.054571817e-34       # Reduced Planck constant [J s]
KB = 1.380649e-23            # Boltzmann constant [J / K]
G_NEWTON = 6.67430e-11       # Gravitational constant [m^3 kg^-1 s^-2]
EPS0 = 8.8541878128e-12      # Vacuum permittivity [F / m]
E_CHG = 1.602176634e-19      # Elementary charge [C]
N_AVOGADRO = 6.02214076e23   # Avogadro constant [mol^-1]

# Tubulin & physiological brain parameters (Tegmark 2000; Hagan+02; Hameroff & Penrose 2014)
T_BRAIN = 310.0              # Physiological temperature (37 C) [K]
EPS_R_WATER = 74.2           # Bulk water dielectric constant at 310 K
EPS_R_TUB = 8.41             # Tubulin high-frequency dielectric constant (Tuszynski SPR)
ION_STRENGTH = 150.0         # Physiological ionic strength: 150 mM = 150 mol/m^3
LAMBDA_D = np.sqrt((EPS0 * EPS_R_WATER * KB * T_BRAIN) / (2.0 * N_AVOGADRO * E_CHG**2 * ION_STRENGTH))

M_TUB = 1.8266e-22           # Tubulin dimer mass ~110 kDa [kg]
R_TUB = 2.0e-9               # Effective tubulin monomer/subunit radius [m]
N_NUC = 8000.0               # Heavy nuclei (C, N, O) per 110 kDa tubulin dimer
M_NUC = M_TUB / N_NUC        # Mean heavy nuclear mass (~13.7 Da) [kg]
R_NUC = 2.5e-15              # Nuclear radius (~2.5 fm) [m]

# Experimental Diosi-Penrose localization lower bounds
R0_GRANSASSO = 5.4e-11       # Donadi et al. (2021, Nat. Phys.): R_0 > 0.54 Angstrom (95% C.L.)
R0_XENON = 4.5e-10           # XENONnT bound: R_0 > 4.5 Angstrom (95% C.L.)

# Decoherence parameters
M_ION = 6.5e-26              # K+ ion mass [kg]
D_TEGMARK = 1.4e-8           # Ion distance a_ion = D/2 + n^(-1/3) ~ 14 nm (Tegmark 2000)
Q_TEGMARK = 18.0 * E_CHG     # Effective excess charge (Tegmark 2000)
P_TUB_AXIAL = 337.0 * 3.33564e-30   # Axial tubulin dipole ~337 Debye [C m] (Hagan+02)


# =============================================================================
# PHYSICS KERNELS (EXACT UNIFORM SPHERE SELF-ENERGY & LINDBLAD SOLVERS)
# =============================================================================
def eg_uniform_sphere(s, mass, radius):
    """Exact gravitational self-energy of two overlapping uniform spheres (C^1 continuous)."""
    s = np.asarray(s, dtype=float)
    u = s / radius
    pref = G_NEWTON * (mass ** 2) / radius
    small = pref * (0.5 * u**2 - (3.0 / 16.0) * u**3 + (1.0 / 160.0) * u**5)
    large = pref * (1.2 - 1.0 / np.maximum(u, 1e-30))
    return np.where(u <= 2.0, small, large)


def eg_single_tubulin(a, mode="xenon"):
    """
    Single-tubulin gravitational self-energy E_G^(1)(a) [J]:
      - 'sphere': uniform protein sphere (r = 2 nm)
      - 'nuclear': Hameroff-Penrose unconstrained nuclear separation (r_nuc = 2.5 fm)
      - 'gransasso': Gran Sasso experimental cutoff (R_0 = 0.54 A)
      - 'xenon': XENONnT experimental cutoff (R_0 = 4.5 A)
    """
    e_prot = eg_uniform_sphere(a, M_TUB, R_TUB)
    if mode == "sphere":
        return e_prot
    if mode == "nuclear":
        return N_NUC * eg_uniform_sphere(a, M_NUC, R_NUC) + e_prot
    if mode == "gransasso":
        return N_NUC * eg_uniform_sphere(a, M_NUC, R0_GRANSASSO) + e_prot
    if mode == "xenon":
        return N_NUC * eg_uniform_sphere(a, M_NUC, R0_XENON) + e_prot
    raise ValueError(f"Unknown E_G mode: {mode}")


def tau_or(n_tub, a, mode="xenon"):
    return HBAR / (n_tub * eg_single_tubulin(a, mode=mode))


def tau_dec_tegmark(n_tub, a, alpha=1.0, dist=D_TEGMARK, eps_r=EPS_R_WATER, q_eff=Q_TEGMARK):
    pref = (4.0 * np.pi * EPS0 * eps_r * (dist ** 3) * np.sqrt(M_ION * KB * T_BRAIN)) / (q_eff * E_CHG)
    return pref / (a * (n_tub ** alpha))


def tau_dec_hagan_dipole(n_tub, a, alpha=1.0, dist=D_TEGMARK, eps_r=EPS_R_WATER):
    """Dipole-corrected ion decoherence scaling (Hagan, Hameroff & Tuszynski 2002)."""
    # Replaces monopole force q/(4 pi eps D^2) with dipole field gradient 2p/(4 pi eps D^3)
    q_dip_eff = (2.0 * P_TUB_AXIAL) / dist
    return tau_dec_tegmark(n_tub, a, alpha=alpha, dist=dist, eps_r=eps_r, q_eff=q_dip_eff)


def lindblad_rhs(rho, H, Ls):
    drho = -1j * (H @ rho - rho @ H)
    for L in Ls:
        Ld = L.conj().T
        LdL = Ld @ L
        drho += L @ rho @ Ld - 0.5 * (LdL @ rho + rho @ LdL)
    return drho


def solve_lindblad_rk4(rho0, H, Ls, t_max, dt):
    n_steps = int(np.ceil(t_max / dt))
    dt = t_max / n_steps
    times = np.linspace(0.0, t_max, n_steps + 1)
    traj = np.empty((n_steps + 1,) + rho0.shape, dtype=complex)
    rho = rho0.astype(complex).copy()
    traj[0] = rho
    for i in range(n_steps):
        k1 = lindblad_rhs(rho, H, Ls)
        k2 = lindblad_rhs(rho + 0.5 * dt * k1, H, Ls)
        k3 = lindblad_rhs(rho + 0.5 * dt * k2, H, Ls)
        k4 = lindblad_rhs(rho + dt * k3, H, Ls)
        rho = rho + (dt / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4)
        traj[i + 1] = rho
    return times, traj


def matrix_exp_hermitian(H, factor):
    """Exact exp(factor * H) for Hermitian matrix H via eigendecomposition."""
    evals, evecs = np.linalg.eigh(H)
    return (evecs * np.exp(factor * evals)) @ evecs.conj().T


def wootters_concurrence(rho):
    sy = np.array([[0, -1j], [1j, 0]], dtype=complex)
    sysy = np.kron(sy, sy)
    R = rho @ (sysy @ rho.conj() @ sysy)
    evals = np.linalg.eigvals(R)
    s = np.sort(np.sqrt(np.maximum(evals.real, 0.0)))[::-1]
    return max(0.0, float(s[0] - s[1] - s[2] - s[3]))


# =============================================================================
# EXPERIMENT 1: FIRST-PRINCIPLES PHASE DIAGRAM & XENONnT EXCLUSION BOUNDS
# =============================================================================
def run_experiment_1():
    print("Running Experiment 1: Penrose OR vs. Tegmark/Hagan & XENONnT Bounds...")
    logA_1d = np.linspace(-15.0, -8.0, 400)
    a_1d = 10.0 ** logA_1d

    t_or_sph = tau_or(1.0, a_1d, "sphere")
    t_or_nuc = tau_or(1.0, a_1d, "nuclear")
    t_or_gs = tau_or(1.0, a_1d, "gransasso")
    t_or_xen = tau_or(1.0, a_1d, "xenon")
    t_dec_teg = tau_dec_tegmark(1.0, a_1d, alpha=1.0)
    t_dec_hag = tau_dec_hagan_dipole(1.0, a_1d, alpha=1.0)

    # 2D grids for survival ratio log10(tau_dec / tau_OR) under XENONnT-consistent E_G
    logN_grid = np.linspace(0.0, 12.0, 140)
    logA_grid = np.linspace(-15.0, -8.0, 140)
    LN, LA = np.meshgrid(logN_grid, logA_grid)
    N_m, A_m = 10.0 ** LN, 10.0 ** LA

    ratio_indep = np.log10(tau_dec_tegmark(N_m, A_m, 1.0) / tau_or(N_m, A_m, "xenon"))
    ratio_super = np.log10(tau_dec_tegmark(N_m, A_m, 2.0) / tau_or(N_m, A_m, "xenon"))

    print(f"  [Exp 1] Physiological Debye length (310 K, 150 mM): lambda_D = {LAMBDA_D*1e9:.3f} nm")
    print(f"  [Exp 1] At a = 2.5 fm, N = 1: tau_OR(Nuclear) = {tau_or(1.0, 2.5e-15, 'nuclear'):.2e} s | "
          f"tau_OR(XENONnT) = {tau_or(1.0, 2.5e-15, 'xenon'):.2e} s")
    print(f"  [Exp 1] Best XENONnT-consistent log10(tau_dec/tau_OR): "
          f"alpha=1 -> {ratio_indep.max():.1f} | alpha=2 -> {ratio_super.max():.1f}")

    fig, axes = plt.subplots(1, 3, figsize=(18.0, 5.6), dpi=200)
    fig.suptitle(
        "Experiment 1: First-Principles Timescales & Phase Diagrams (Diósi–Penrose OR vs. Tegmark / Hagan)\n"
        r"Exact Sphere Overlap + Nuclear $E_G$ + Experimental $R_0$ Bounds (Gran Sasso 0.54 Å, XENONnT 4.5 Å)",
        fontsize=12.5, fontweight="bold", y=0.99
    )

    # Panel A: 1D Timescale Comparison (N = 1 tubulin)
    ax0 = axes[0]
    ax0.plot(logA_1d, np.log10(t_or_sph), "k-", lw=2.0, label=r"$\tau_{\mathrm{OR}}^{(1)}$: Uniform Sphere ($r=2$ nm)")
    ax0.plot(logA_1d, np.log10(t_or_xen), "-", lw=2.2, color="#b22222", label=r"$\tau_{\mathrm{OR}}^{(1)}$: XENONnT Bound ($R_0=4.5$ Å)")
    ax0.plot(logA_1d, np.log10(t_or_gs), "--", lw=1.8, color="#ff7f0e", label=r"$\tau_{\mathrm{OR}}^{(1)}$: Gran Sasso ($R_0=0.54$ Å)")
    ax0.plot(logA_1d, np.log10(t_or_nuc), ":", lw=2.2, color="#9467bd", label=r"$\tau_{\mathrm{OR}}^{(1)}$: Unconstrained Nuclei ($2.5$ fm)")
    ax0.plot(logA_1d, np.log10(t_dec_teg), "-", lw=2.2, color="#1f77b4", label=r"$\tau_{\mathrm{dec}}^{(1)}$: Tegmark Monopole ($18e$, $\varepsilon_r=74.2$)")
    ax0.plot(logA_1d, np.log10(t_dec_hag), "--", lw=2.0, color="#17becf", label=r"$\tau_{\mathrm{dec}}^{(1)}$: Hagan Dipole ($337$ D, $\varepsilon_r=74.2$)")
    ax0.fill_between(logA_1d, np.log10(t_dec_hag), np.log10(t_or_nuc), color="gray", alpha=0.10)

    ax0.axvline(np.log10(R_NUC), color="#9467bd", ls=":", lw=1.0, alpha=0.6)
    ax0.text(np.log10(R_NUC) + 0.12, 23.5, "Nuclear\n(2.5 fm)", fontsize=7.5, color="#9467bd")
    ax0.set_xlim(-15, -8)
    ax0.set_ylim(-14, 28)
    ax0.set_xlabel(r"Superposition Displacement $\log_{10}(a\ [\mathrm{m}])$")
    ax0.set_ylabel(r"Single-Tubulin Timescale $\log_{10}(\tau\ [\mathrm{s}])$")
    ax0.set_title("A. Single-Tubulin Gap & Experimental $R_0$ Bounds", fontweight="bold")
    ax0.legend(loc="center left", bbox_to_anchor=(0.01, 0.45), fontsize=6.8, framealpha=0.94)
    ax0.grid(True, ls=":", alpha=0.45)

    # Panel B & C: 2D Phase Diagrams (XENONnT-consistent)
    for ax, data, title in [
        (axes[1], ratio_indep, r"B. Independent Noise ($\alpha=1$): $\log_{10}(\tau_{\mathrm{dec}}/\tau_{\mathrm{OR}})$"),
        (axes[2], ratio_super, r"C. Superdecoherence ($\alpha=2$): $\log_{10}(\tau_{\mathrm{dec}}/\tau_{\mathrm{OR}})$"),
    ]:
        cf = ax.contourf(LN, LA, data, levels=16, cmap="coolwarm")
        cs = ax.contour(LN, LA, data, levels=10, colors="black", linewidths=0.65, alpha=0.7)
        ax.clabel(cs, inline=True, fontsize=7.5, fmt="%.0f")
        cb = fig.colorbar(cf, ax=ax, pad=0.02)
        cb.set_label(r"$\log_{10}(\tau_{\mathrm{dec}}/\tau_{\mathrm{OR}})$", fontsize=8.5)
        ax.set_xlabel(r"$\log_{10}(\mathrm{Number\ of\ Tubulins}\ N)$")
        ax.set_ylabel(r"$\log_{10}(\mathrm{Displacement}\ a\ [\mathrm{m}])$")
        ax.set_title(title, fontweight="bold")

    fig.subplots_adjust(left=0.055, right=0.975, top=0.82, bottom=0.12, wspace=0.30)
    out = "figures/01_phase_diagram_xenonnt.png"
    plt.savefig(out)
    plt.close(fig)
    print(f"  Saved -> {out}")


# =============================================================================
# EXPERIMENT 2: INTERACTING TUBULIN PAIR (INTERACTION FIDELITY, PURITY, CONCURRENCE)
# =============================================================================
def run_experiment_2():
    print("Running Experiment 2: Interacting Tubulin Pair (DFS vs. Superdecoherence)...")
    I2 = np.eye(2, dtype=complex)
    sx = np.array([[0, 1], [1, 0]], dtype=complex)
    sz = np.array([[1, 0], [0, -1]], dtype=complex)

    sz1 = np.kron(sz, I2)
    sz2 = np.kron(I2, sz)
    sxx = np.kron(sx, sx)

    omega, J, gam, t_max = 1.0, 0.4, 0.5, 5.0
    H = 0.5 * omega * (sz1 + sz2) + J * sxx

    psi_phi_p = np.array([1, 0, 0, 1], dtype=complex) / np.sqrt(2.0)
    psi_psi_m = np.array([0, 1, -1, 0], dtype=complex) / np.sqrt(2.0)

    def run_case(psi0, c_corr):
        rho0 = np.outer(psi0, psi0.conj())
        Ls = []
        if c_corr > 0:
            Ls.append(np.sqrt(c_corr * gam) * (sz1 + sz2))
        if c_corr < 1.0:
            s_loc = np.sqrt((1.0 - c_corr) * gam)
            Ls.extend([s_loc * sz1, s_loc * sz2])
        times, traj = solve_lindblad_rk4(rho0, H, Ls, t_max=t_max, dt=0.01)

        f_int = np.empty(len(times))
        pur = np.empty(len(times))
        conc = np.empty(len(times))
        for k, (t, rho) in enumerate(zip(times, traj)):
            U_dag = matrix_exp_hermitian(H, +1j * t)
            rho_int = U_dag @ rho @ U_dag.conj().T
            f_int[k] = float(np.real(psi0.conj() @ rho_int @ psi0))
            pur[k] = float(np.real(np.trace(rho @ rho)))
            conc[k] = wootters_concurrence(rho)
        return times, f_int, pur, conc

    t, f_phi0, p_phi0, c_phi0 = run_case(psi_phi_p, 0.0)
    _, f_phi95, p_phi95, c_phi95 = run_case(psi_phi_p, 0.95)
    _, f_psi0, p_psi0, c_psi0 = run_case(psi_psi_m, 0.0)
    _, f_psi95, p_psi95, c_psi95 = run_case(psi_psi_m, 0.95)

    print(f"  [Exp 2] At t = 5.0 (c=0.95): |Phi+> F_int={f_phi95[-1]:.3f}, C={c_phi95[-1]:.3f} | "
          f"|Psi-> F_int={f_psi95[-1]:.3f}, C={c_psi95[-1]:.3f}")

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.8, 5.4), dpi=200)
    fig.suptitle(
        "Experiment 2: Interacting Tubulin Pair — Superdecoherence vs. Decoherence-Free Subspace (DFS)\n"
        r"Interaction-Picture Fidelity (Unitary $H$ Factored Out) & Unitary-Invariant Entanglement (Concurrence)",
        fontsize=12.0, fontweight="bold", y=0.99
    )

    styles = [
        (f_phi0,  c_phi0,  "#d62728", "--", r"$|\Phi^+\rangle$ (Uncorrelated $c=0$)"),
        (f_phi95, c_phi95, "#d62728", "-",  r"$|\Phi^+\rangle$ (Correlated $c=0.95 \to$ Superdecoherence)"),
        (f_psi0,  c_psi0,  "#1f77b4", "--", r"$|\Psi^-\rangle$ (Uncorrelated $c=0$)"),
        (f_psi95, c_psi95, "#1f77b4", "-",  r"$|\Psi^-\rangle$ (Correlated $c=0.95 \to$ DFS Protection)"),
    ]

    for f_arr, c_arr, col, ls, lbl in styles:
        ax1.plot(t, f_arr, color=col, ls=ls, lw=2.2, label=lbl)
        ax2.plot(t, c_arr, color=col, ls=ls, lw=2.2, label=lbl)

    ax1.axhline(0.5, color="gray", ls=":", lw=1.1)
    ax1.text(2.3, 0.465, "Classical Dephased Limit (0.50)", fontsize=8.0, color="dimgray")
    ax1.set_ylim(0.45, 1.03)
    ax1.set_xlabel(r"Dimensionless Time ($\omega t$)")
    ax1.set_ylabel(r"Interaction-Picture Fidelity $F_{\mathrm{int}}(t)$")
    ax1.set_title("A. Pure Decoherence Decay (Free of Unitary Precession)", fontweight="bold")
    ax1.legend(loc="center right", fontsize=8.0, framealpha=0.93)
    ax1.grid(True, ls=":", alpha=0.45)

    ax2.plot(t, p_psi95, color="#17becf", ls=":", lw=1.7, label=r"$|\Psi^-\rangle$ Purity $\mathrm{Tr}(\rho^2)$ ($c=0.95$)")
    ax2.plot(t, p_phi95, color="#ff7f0e", ls=":", lw=1.7, label=r"$|\Phi^+\rangle$ Purity $\mathrm{Tr}(\rho^2)$ ($c=0.95$)")
    ax2.set_ylim(-0.02, 1.05)
    ax2.set_xlabel(r"Dimensionless Time ($\omega t$)")
    ax2.set_ylabel(r"Concurrence $\mathcal{C}(t)$ & Purity $\mathrm{Tr}(\rho^2)$")
    ax2.set_title("B. Entanglement Survival & State Purity (Unitary-Invariant)", fontweight="bold")
    ax2.legend(loc="center right", bbox_to_anchor=(0.99, 0.42), fontsize=7.5, framealpha=0.94)
    ax2.grid(True, ls=":", alpha=0.45)

    plt.tight_layout(rect=[0, 0, 1, 0.91])
    out = "figures/02_tubulin_pair_dfs.png"
    plt.savefig(out)
    plt.close(fig)
    print(f"  Saved -> {out}")


# =============================================================================
# EXPERIMENT 3: STRUCTURED BATH (EXACT EP2 kappa/g=4, BLP BACKFLOW & FINITE-T)
# =============================================================================
def run_experiment_3():
    print("Running Experiment 3: Structured Bath (Exact EP2 kappa/g=4 & Finite-T Thermal Noise)...")
    n_bath = 12  # Truncated harmonic bath mode (converged up to n_th = 1.5)
    I2 = np.eye(2, dtype=complex)
    sp = np.array([[0, 0], [1, 0]], dtype=complex)   # |1><0|
    sm = np.array([[0, 1], [0, 0]], dtype=complex)   # |0><1|
    a_op = np.diag(np.sqrt(np.arange(1, n_bath, dtype=float)), k=1).astype(complex)
    ad_op = a_op.T

    H_unit = np.kron(sp, a_op) + np.kron(sm, ad_op)
    L_down_unit = np.kron(I2, a_op)
    L_up_unit = np.kron(I2, ad_op)

    psi_q = np.array([1.0, 1.0], dtype=complex) / np.sqrt(2.0)
    rho_q0 = np.outer(psi_q, psi_q.conj())

    def solve_pseudomode(g, kappa, n_th=0.0, t_max=12.0):
        if n_th <= 0.0:
            p_b = np.zeros(n_bath)
            p_b[0] = 1.0
        else:
            r = n_th / (n_th + 1.0)
            p_b = r ** np.arange(n_bath)
            p_b /= p_b.sum()
        rho0 = np.kron(rho_q0, np.diag(p_b).astype(complex))

        Ls = [np.sqrt(kappa * (n_th + 1.0)) * L_down_unit]
        if n_th > 0.0:
            Ls.append(np.sqrt(kappa * n_th) * L_up_unit)

        max_rate = max(kappa * (n_th + 1.0) * n_bath, 3.0 * g, 1.0)
        dt = min(0.01, 0.15 / max_rate)
        times, traj = solve_lindblad_rk4(rho0, g * H_unit, Ls, t_max=t_max, dt=dt)

        # Partial trace over bath -> off-diagonal |rho_Q,01| -> l1 coherence C(t) = 2|rho_Q,01|
        coh = np.empty(len(times))
        for i, m in enumerate(traj):
            rho_01 = np.trace(m[:n_bath, n_bath:2 * n_bath])
            coh[i] = 2.0 * abs(rho_01)

        # BLP-type coherence backflow integral N_C = integral_{dC/dt > 0} dC
        dcoh = np.diff(coh)
        backflow = float(np.sum(dcoh[dcoh > 0.0]))
        return times, coh, backflow

    t_nm, c_nm, blp_nm = solve_pseudomode(1.0, 0.3, n_th=0.0)
    t_ep, c_ep, blp_ep = solve_pseudomode(1.0, 4.0, n_th=0.0)
    t_mk, c_mk, blp_mk = solve_pseudomode(1.0, 8.0, n_th=0.0)

    t_th05, c_th05, blp_th05 = solve_pseudomode(1.0, 0.3, n_th=0.5)
    t_th15, c_th15, blp_th15 = solve_pseudomode(1.0, 0.3, n_th=1.5)

    print(f"  [Exp 3] Zero-T Backflow N_C: kappa/g=0.3 -> {blp_nm:.3f} | "
          f"EP2 (kappa/g=4.0) -> {blp_ep:.4f} | Markov (kappa/g=8.0) -> {blp_mk:.4f}")
    print(f"  [Exp 3] Finite-T (kappa/g=0.3) Backflow N_C: n_th=0.5 -> {blp_th05:.3f} | n_th=1.5 -> {blp_th15:.3f}")

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.8, 5.4), dpi=200)
    fig.suptitle(
        "Experiment 3: Structured Biological Bath (Pseudomode Model) — Exact EP2 & Thermal Suppression\n"
        r"Critical Damping at $\kappa/g = 4.0$ ($\sqrt{g^2 - \kappa^2/16} = 0$) vs. UV ($\bar{n}_{\mathrm{th}}\approx 0$) & GHz/THz Thermal Modes",
        fontsize=11.8, fontweight="bold", y=0.99
    )

    ax1.plot(t_mk, c_mk, color="#d62728", lw=2.2,
             label=rf"Markovian ($\kappa/g = 8.0$, $\mathcal{{N}}_C = {blp_mk:.3f}$)")
    ax1.plot(t_ep, c_ep, color="#ff7f0e", ls="--", lw=2.2,
             label=rf"Exact Critical Point / EP2 ($\kappa/g = 4.0$, $\mathcal{{N}}_C = {blp_ep:.3f}$)")
    ax1.plot(t_nm, c_nm, color="#1f77b4", lw=2.2,
             label=rf"Non-Markovian ($\kappa/g = 0.3$, Backflow $\mathcal{{N}}_C = {blp_nm:.2f}$)")
    ax1.set_xlim(0, 12)
    ax1.set_ylim(0, 1.05)
    ax1.set_xlabel(r"Dimensionless Time ($g t$)")
    ax1.set_ylabel(r"Tubulin $l_1$-Coherence $C(t) = 2|\rho_{Q,01}(t)|$")
    ax1.set_title(r"A. UV / Tryptophan Regime ($\hbar\omega \gg k_B T \Rightarrow \bar{n}_{\mathrm{th}} \approx 0$)", fontweight="bold")
    ax1.legend(loc="upper right", fontsize=8.0, framealpha=0.93)
    ax1.grid(True, ls=":", alpha=0.45)

    ax2.plot(t_nm, c_nm, color="#1f77b4", lw=2.2,
             label=rf"$\bar{{n}}_{{\mathrm{{th}}}} = 0.0$ (UV/Optical at 310 K, $\mathcal{{N}}_C = {blp_nm:.2f}$)")
    ax2.plot(t_th05, c_th05, color="#9467bd", ls="-.", lw=2.1,
             label=rf"$\bar{{n}}_{{\mathrm{{th}}}} = 0.5$ (Warm THz Mode, $\mathcal{{N}}_C = {blp_th05:.2f}$)")
    ax2.plot(t_th15, c_th15, color="#b22222", ls="--", lw=2.1,
             label=rf"$\bar{{n}}_{{\mathrm{{th}}}} = 1.5$ (Thermal Bath, $\mathcal{{N}}_C = {blp_th15:.2f}$)")
    ax2.set_xlim(0, 12)
    ax2.set_ylim(0, 1.05)
    ax2.set_xlabel(r"Dimensionless Time ($g t$)")
    ax2.set_ylabel(r"Tubulin $l_1$-Coherence $C(t)$")
    ax2.set_title(r"B. Thermal Bath Occupation Destroys Revivals ($\kappa/g = 0.3$)", fontweight="bold")
    ax2.legend(loc="upper right", fontsize=8.0, framealpha=0.93)
    ax2.grid(True, ls=":", alpha=0.45)

    plt.tight_layout(rect=[0, 0, 1, 0.90])
    out = "figures/03_nonmarkovian_pseudomode.png"
    plt.savefig(out)
    plt.close(fig)
    print(f"  Saved -> {out}")


# =============================================================================
# EXPERIMENT 4: CONSISTENT DEBYE / YUKAWA SCREENING BUDGET (LINEAR vs QUADRATIC)
# =============================================================================
def run_experiment_4():
    print("Running Experiment 4: Consistent Debye/Yukawa Screening Budget (310 K, lambda_D=0.78 nm)...")
    q_opt = 1.0 * E_CHG  # Optimistic single elementary charge

    def log_ratio_yukawa(D_nm, logA, power=1, eg_mode="xenon"):
        dist = D_nm * 1e-9
        a = 10.0 ** logA
        t_bare = tau_dec_tegmark(1.0, a, alpha=1.0, dist=dist, eps_r=EPS_R_WATER, q_eff=q_opt)
        u_d = dist / LAMBDA_D
        # Consistent Yukawa force screening: F_Yuk/F_Coul = (1 + D/lam_D) exp(-D/lam_D)
        # power=1 -> linear impulse (tau ~ 1/F); power=2 -> Born-Markov scattering (tau ~ 1/F^2)
        log10_yuk = power * (u_d / np.log(10.0) - np.log10(1.0 + u_d))
        return np.log10(t_bare) + log10_yuk - np.log10(tau_or(1.0, a, mode=eg_mode))

    logA = np.linspace(-15.0, -8.0, 160)
    D_lin = np.linspace(1.0, 55.0, 180)
    D_quad = np.linspace(1.0, 30.0, 180)

    DL, LAL = np.meshgrid(D_lin, logA)
    DQ, LAQ = np.meshgrid(D_quad, logA)

    Z_lin_xen = log_ratio_yukawa(DL, LAL, power=1, eg_mode="xenon")
    Z_lin_nuc = log_ratio_yukawa(DL, LAL, power=1, eg_mode="nuclear")
    Z_quad_xen = log_ratio_yukawa(DQ, LAQ, power=2, eg_mode="xenon")
    Z_quad_nuc = log_ratio_yukawa(DQ, LAQ, power=2, eg_mode="nuclear")

    # Find minimum D required to reach break-even (0) at a = 1 nm
    idx_1nm = np.argmin(np.abs(logA - (-9.0)))
    d_be_lin = D_lin[np.argmax(Z_lin_xen[idx_1nm] >= 0)]
    d_be_quad = D_quad[np.argmax(Z_quad_xen[idx_1nm] >= 0)]
    print(f"  [Exp 4] Break-even D (XENONnT-consistent, a=1 nm): "
          f"Linear Yukawa = {d_be_lin:.1f} nm | Quadratic Yukawa = {d_be_quad:.1f} nm (MT outer diam = 25 nm)")

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14.2, 5.6), dpi=200)
    fig.suptitle(
        rf"Experiment 4: Consistent Debye–Yukawa Screening Budget ($T = 310$ K, $I = 150$ mM $\Rightarrow \lambda_D = {LAMBDA_D*1e9:.2f}$ nm)" + "\n"
        r"Optimistic $N=1, q=1e$ Screening: Linear Impulse ($1/F_{\mathrm{Yuk}}$) vs. Born–Markov ($1/F_{\mathrm{Yuk}}^2$) Against MT Geometry",
        fontsize=11.8, fontweight="bold", y=0.99
    )

    levels = np.arange(-25, 16, 5)
    for ax, Dg, Ag, Zx, Zn, title in [
        (ax1, DL, LAL, Z_lin_xen,  Z_lin_nuc,  r"A. Linear Impulse Scaling ($\tau_{\mathrm{dec}} \propto F_{\mathrm{Yuk}}^{-1}$)"),
        (ax2, DQ, LAQ, Z_quad_xen, Z_quad_nuc, r"B. Born–Markov Quadratic Scaling ($\tau_{\mathrm{dec}} \propto F_{\mathrm{Yuk}}^{-2}$)"),
    ]:
        cf = ax.contourf(Dg, Ag, Zx, levels=levels, cmap="coolwarm", extend="both")
        cs = ax.contour(Dg, Ag, Zx, levels=levels, colors="black", linewidths=0.6, alpha=0.55)
        ax.clabel(cs, inline=True, fontsize=7.5, fmt="%d")

        # Highlight exact break-even contours (0)
        ax.contour(Dg, Ag, Zx, levels=[0.0], colors="black", linewidths=2.4, linestyles="--")
        ax.contour(Dg, Ag, Zn, levels=[0.0], colors="#f5f5f5", linewidths=2.0, linestyles="-.")

        # Microtubule physical scale landmarks
        ax.axvline(25.0, color="#111111", ls=":", lw=1.6)
        ax.text(24.3, -8.35, "MT Outer\n(25 nm)", ha="right", va="top", fontsize=8.0, fontweight="bold", color="#111111",
                bbox=dict(facecolor="white", alpha=0.75, edgecolor="none", pad=1.0))

        # Dummy handles for clean legend
        ax.plot([], [], "k--", lw=2.2, label="Break-Even (0): XENONnT-Consistent")
        ax.plot([], [], color="#f5f5f5", ls="-.", lw=2.0, label="Break-Even (0): Unconstrained Nuclei")
        ax.legend(loc="lower right", fontsize=7.6, facecolor="#333333", labelcolor="white", framealpha=0.82)

        cb = fig.colorbar(cf, ax=ax, pad=0.02)
        cb.set_label(r"$\log_{10}(\tau_{\mathrm{dec}} / \tau_{\mathrm{OR}})$", fontsize=8.5)
        ax.set_xlabel("Ion-Free Exclusion Distance $D$ [nm]")
        ax.set_ylabel(r"$\log_{10}(\mathrm{Displacement}\ a\ [\mathrm{m}])$")
        ax.set_title(title, fontweight="bold")

    plt.tight_layout(rect=[0, 0, 1, 0.90])
    out = "figures/04_debye_yukawa_budget.png"
    plt.savefig(out)
    plt.close(fig)
    print(f"  Saved -> {out}")


# =============================================================================
# EXPERIMENT 5: BROKEN SYMMETRY (delta) vs. BATH MEMORY (kappa/g) — 8x8 THERMAL RTN
# =============================================================================
def run_experiment_5():
    print("Running Experiment 5: Broken Symmetry vs. Bath Memory (8x8 Thermal RTN Lindblad)...")
    I2 = np.eye(2, dtype=complex)
    sx = np.array([[0, 1], [1, 0]], dtype=complex)
    sz = np.array([[1, 0], [0, -1]], dtype=complex)
    sm = np.array([[0, 1], [0, 0]], dtype=complex)  # |0><1| relaxation to ground |0>
    sp = sm.T

    def kron3(a, b, c):
        return np.kron(np.kron(a, b), c)

    sz1 = kron3(sz, I2, I2)
    sz2 = kron3(I2, sz, I2)
    sxx = kron3(sx, sx, I2)
    sxB = kron3(I2, I2, sx)
    szB = kron3(I2, I2, sz)
    smB = kron3(I2, I2, sm)
    spB = kron3(I2, I2, sp)

    # Consistent bath ground state: H_B = -(omega_B / 2) sz_B => E(|0>_B) = -omega_B/2 < E(|1>_B)
    J, g, omegaB, t_max = 0.5, 1.0, 1.0, 10.0
    psi_pair = np.array([0, 1, -1, 0], dtype=complex) / np.sqrt(2.0)
    rho_pair0 = np.outer(psi_pair, psi_pair.conj())
    # Thermalized 310 K fluctuator (symmetric RTN limit: rho_B(0) = I_2/2, kappa_down = kappa_up = kappa/2)
    rho0 = np.kron(rho_pair0, 0.5 * I2)

    def trace_bath_fidelity(rho_batch):
        """Partial trace over qubit 3 and compute Re<Psi-|rho_pair|Psi-> for batch (..., 8, 8)."""
        rho_pair = rho_batch[..., 0::2, 0::2] + rho_batch[..., 1::2, 1::2]
        # Re(psi^dagger @ rho_pair @ psi)
        return np.real(np.einsum("i,...ij,j->...", psi_pair.conj(), rho_pair, psi_pair))

    def solve_batch_deltas(deltas, kappa):
        # Vectorized RK4 across all delta values simultaneously: shape (n_d, 8, 8)
        n_d = len(deltas)
        H_batch = (
            J * sxx[None, :, :]
            - 0.5 * omegaB * szB[None, :, :]
            + g * ((sz1[None, :, :] + (1.0 - deltas[:, None, None]) * sz2[None, :, :]) @ sxB[None, :, :])
        )
        rate = 0.5 * kappa
        dt = min(0.02, 0.25 / max(kappa, 2.0))
        n_steps = int(np.ceil(t_max / dt))
        dt = t_max / n_steps

        def rhs(r):
            out = -1j * (H_batch @ r - r @ H_batch)
            # Symmetric RTN bath: (kappa/2) D[smB] + (kappa/2) D[spB]
            out += rate * (smB @ r @ spB - 0.5 * (spB @ smB @ r + r @ spB @ smB))
            out += rate * (spB @ r @ smB - 0.5 * (smB @ spB @ r + r @ smB @ spB))
            return out

        rho = np.broadcast_to(rho0, (n_d, 8, 8)).copy()
        times = np.linspace(0.0, t_max, n_steps + 1)
        fids = np.empty((n_steps + 1, n_d))
        fids[0] = trace_bath_fidelity(rho)
        for i in range(n_steps):
            k1 = rhs(rho)
            k2 = rhs(rho + 0.5 * dt * k1)
            k3 = rhs(rho + 0.5 * dt * k2)
            k4 = rhs(rho + dt * k3)
            rho = rho + (dt / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4)
            fids[i + 1] = trace_bath_fidelity(rho)
        return times, fids

    # 1. High-resolution 2D Phase Diagram: 21 deltas x 31 log10(kappa/g)
    deltas = np.linspace(0.0, 1.0, 21)
    logKs = np.linspace(-1.5, 1.5, 31)
    avg_F = np.empty((len(logKs), len(deltas)))

    for ik, lk in enumerate(logKs):
        times, fids = solve_batch_deltas(deltas, 10.0 ** lk)
        mask = times >= 1.0
        avg_F[ik] = np.mean(fids[mask], axis=0)

    # 2. Time-evolution slices at fixed broken symmetry delta = 0.5
    d_slice = np.array([0.5])
    t_slow, f_slow = solve_batch_deltas(d_slice, 0.1)
    t_res, f_res = solve_batch_deltas(d_slice, 1.5)
    t_fast, f_fast = solve_batch_deltas(d_slice, 15.0)

    idx_d05 = np.argmin(np.abs(deltas - 0.5))
    ik_min = int(np.argmin(avg_F[:, idx_d05]))
    print(f"  [Exp 5] At delta = 0.5: Resonant Valley at kappa/g = {10**logKs[ik_min]:.2f} "
          f"(Avg F = {avg_F[ik_min, idx_d05]:.3f}) | "
          f"Motional Narrowing (kappa/g=15): F(10) = {f_fast[-1, 0]:.3f}")

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14.2, 5.6), dpi=200)
    fig.suptitle(
        "Experiment 5: Broken Symmetry vs. Bath Memory (8×8 Thermal RTN Lindblad Model)\n"
        r"Corrected Ground State ($H_B = -\frac{\omega_B}{2}\sigma_z^{(B)}$), Symmetric Thermal Bath & Exact Single-Parity Floor ($F = 1/2$)",
        fontsize=11.8, fontweight="bold", y=0.99
    )

    DD, LK = np.meshgrid(deltas, logKs)
    cf = ax1.contourf(DD, LK, avg_F, levels=16, cmap="coolwarm")
    cs = ax1.contour(DD, LK, avg_F, levels=10, colors="black", linewidths=0.65, alpha=0.7)
    ax1.clabel(cs, inline=True, fontsize=7.5, fmt="%.2f")
    ax1.axvline(0.5, color="black", ls=":", lw=1.3, alpha=0.8)
    cb = fig.colorbar(cf, ax=ax1, pad=0.02)
    cb.set_label(r"Time-Averaged Fidelity $\langle F \rangle_{t\in[1,10]}$", fontsize=8.5)
    ax1.set_xlabel(r"Symmetry Breaking $\delta$")
    ax1.set_ylabel(r"$\log_{10}(\mathrm{Bath\ Switching\ Rate}\ \kappa/g)$")
    ax1.set_title(r"A. Phase Diagram: DFS ($\delta=0$) vs. Resonant Valley", fontweight="bold")

    ax2.plot(t_slow, f_slow[:, 0], color="#1f77b4", lw=2.2, label=r"Non-Markovian Slow Bath ($\kappa/g = 0.1$)")
    ax2.plot(t_res, f_res[:, 0], color="#d62728", lw=2.2, label=r"Resonant Decoherence Valley ($\kappa/g = 1.5$)")
    ax2.plot(t_fast, f_fast[:, 0], color="#2ca02c", ls="--", lw=2.2, label=r"Motional Narrowing / Zeno ($\kappa/g = 15.0$)")
    ax2.axhline(0.50, color="dimgray", ls="--", lw=1.2)
    ax2.text(5.8, 0.462, "Accessible 2D Subspace Floor (1/2)", fontsize=8.3, style="italic", color="dimgray")

    ax2.set_xlim(0, 10)
    ax2.set_ylim(0.45, 1.03)
    ax2.set_xlabel(r"Dimensionless Time ($g t$)")
    ax2.set_ylabel(r"$|\Psi^-\rangle$ State Fidelity $F(t)$")
    ax2.set_title(r"B. Dynamics at Broken Symmetry ($\delta = 0.5$)", fontweight="bold")
    ax2.legend(loc="upper right", fontsize=8.2, framealpha=0.93)
    ax2.grid(True, ls=":", alpha=0.45)

    plt.tight_layout(rect=[0, 0, 1, 0.90])
    out = "figures/05_symmetry_vs_memory.png"
    plt.savefig(out)
    plt.close(fig)
    print(f"  Saved -> {out}")


if __name__ == "__main__":
    run_experiment_1()
    run_experiment_2()
    run_experiment_3()
    run_experiment_4()
    run_experiment_5()
    print("\nAll 5 corrected Orch-OR experiments completed cleanly inside ./figures/")