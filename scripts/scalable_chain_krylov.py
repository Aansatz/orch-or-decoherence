"""
Experiment 6: Scalable Many-Body Tubulin Chain via Sparse Liouvillian & Arnoldi-Krylov Propagation
==================================================================================================
Extends the dense 2/3-qubit RK4 benchmarks to N = 2, 4, 6 interacting tubulins (Hilbert dim d = 2^N,
Liouvillian dim d^2 up to 4096) using:
  1. scipy.sparse CSR Liouvillian superoperators (exploiting locality/sparsity),
  2. A transparent, first-principles Arnoldi-Krylov subspace propagator (m = 16 << d^2)
     computing exp(L * dt) v ~= ||v|| * V_m * exp(H_m * dt) * e_1 with happy-breakdown detection.

Verifies O(N^2) GHZ superdecoherence vs. O(N) residual leakage inside the S_z = 0 DFS
of an S_z-conserving XY spin chain, cross-checked against exact analytical GHZ dynamics
and trace preservation Tr(rho) = 1.
"""

import os
import time
import numpy as np
import scipy.sparse as sp
from scipy.linalg import expm
import matplotlib.pyplot as plt

os.makedirs("figures", exist_ok=True)


def pauli_sparse():
    I2 = sp.eye(2, format="csr", dtype=complex)
    sx = sp.csr_matrix([[0, 1], [1, 0]], dtype=complex)
    sy = sp.csr_matrix([[0, -1j], [1j, 0]], dtype=complex)
    sz = sp.csr_matrix([[1, 0], [0, -1]], dtype=complex)
    return I2, sx, sy, sz


def single_site_op(op, site, n_qubits):
    I2 = sp.eye(2, format="csr", dtype=complex)
    mats = [op if i == site else I2 for i in range(n_qubits)]
    out = mats[0]
    for m in mats[1:]:
        out = sp.kron(out, m, format="csr")
    return out


def build_xy_chain_liouvillian(n_qubits, J=0.4, gamma=0.5, c_corr=0.95):
    """
    Constructs sparse Liouvillian L in row-major vectorization: vec(A X B) = (A kron B^T) vec(X).
    H_XY = (J/2) sum_i (sx_i sx_{i+1} + sy_i sy_{i+1}) commutes with S_z = sum_i sz_i,
    preserving the exact S_z = 0 Decoherence-Free Subspace for all even N.
    """
    _, sx, sy, sz = pauli_sparse()
    d = 2 ** n_qubits
    Id = sp.eye(d, format="csr", dtype=complex)

    sx_list = [single_site_op(sx, i, n_qubits) for i in range(n_qubits)]
    sy_list = [single_site_op(sy, i, n_qubits) for i in range(n_qubits)]
    sz_list = [single_site_op(sz, i, n_qubits) for i in range(n_qubits)]

    H = sp.csr_matrix((d, d), dtype=complex)
    for i in range(n_qubits - 1):
        H = H + 0.5 * J * (sx_list[i] @ sx_list[i + 1] + sy_list[i] @ sy_list[i + 1])

    L_super = -1j * (sp.kron(H, Id, format="csr") - sp.kron(Id, H.T, format="csr"))

    def add_dissipator(L_op, rate):
        nonlocal L_super
        if rate <= 0.0:
            return
        LdL = L_op.conj().T @ L_op
        term = (
            sp.kron(L_op, L_op.conj(), format="csr")
            - 0.5 * sp.kron(LdL, Id, format="csr")
            - 0.5 * sp.kron(Id, LdL.T, format="csr")
        )
        L_super = L_super + rate * term

    Sz_tot = sum(sz_list[1:], sz_list[0].copy())
    add_dissipator(Sz_tot, c_corr * gamma)

    for sz_i in sz_list:
        add_dissipator(sz_i, (1.0 - c_corr) * gamma)

    return H, L_super.tocsr()


def arnoldi_krylov_step(L_super, v, dt, m=16, tol=1e-13):
    """
    First-principles Arnoldi-Krylov approximation to exp(L_super * dt) @ v.
    Projects the d^2 x d^2 action onto an m-dimensional Krylov subspace K_m(L, v).
    """
    beta = np.linalg.norm(v)
    if beta == 0.0:
        return v.copy(), 0

    n = len(v)
    m = min(m, n)
    V = np.zeros((n, m), dtype=complex)
    H_m = np.zeros((m, m), dtype=complex)
    V[:, 0] = v / beta

    m_eff = m
    for j in range(m):
        w = L_super @ V[:, j]
        # Modified Gram-Schmidt orthogonalization
        for i in range(j + 1):
            h_ij = np.vdot(V[:, i], w)
            H_m[i, j] = h_ij
            w = w - h_ij * V[:, i]
        h_next = np.linalg.norm(w)
        if h_next < tol:
            # Happy breakdown: exact invariant Krylov subspace found
            m_eff = j + 1
            break
        if j + 1 < m:
            H_m[j + 1, j] = h_next
            V[:, j + 1] = w / h_next

    expH = expm(dt * H_m[:m_eff, :m_eff])
    v_next = beta * (V[:, :m_eff] @ expH[:, 0])
    return v_next, m_eff


def make_ghz_state(n_qubits):
    psi = np.zeros(2 ** n_qubits, dtype=complex)
    psi[0] = 1.0 / np.sqrt(2.0)
    psi[-1] = 1.0 / np.sqrt(2.0)
    return psi


def make_dfs_dimer_state(n_qubits):
    assert n_qubits % 2 == 0, "Dimer-singlet chain requires even N."
    singlet = np.array([0.0, 1.0, -1.0, 0.0], dtype=complex) / np.sqrt(2.0)
    psi = singlet
    for _ in range(n_qubits // 2 - 1):
        psi = np.kron(psi, singlet)
    return psi


def propagate_krylov(H, L_super, psi0, t_max=3.0, n_pts=91, krylov_m=16):
    d = len(psi0)
    rho0 = np.outer(psi0, psi0.conj())
    v = rho0.reshape(-1)

    # Exact initial purity decay rate: Gamma_P(0) = -2 Re Tr(rho0 * L[rho0])
    gamma_p0 = float(-2.0 * np.real(np.vdot(v, L_super @ v)))

    times = np.linspace(0.0, t_max, n_pts)
    dt = times[1] - times[0]

    # Exact eigendecomposition of d x d H for interaction-picture fidelity
    evals, evecs = np.linalg.eigh(H.toarray())
    c0 = evecs.conj().T @ psi0

    f_int = np.empty(n_pts)
    purity = np.empty(n_pts)
    f_int[0] = 1.0
    purity[0] = 1.0
    max_trace_err = 0.0
    m_used_max = 0

    t0 = time.perf_counter()
    for k in range(1, n_pts):
        v, m_used = arnoldi_krylov_step(L_super, v, dt, m=krylov_m)
        m_used_max = max(m_used_max, m_used)
        rho = v.reshape((d, d))
        max_trace_err = max(max_trace_err, abs(np.trace(rho) - 1.0))
        psi_t = evecs @ (np.exp(-1j * evals * times[k]) * c0)
        f_int[k] = float(np.real(psi_t.conj() @ rho @ psi_t))
        purity[k] = float(np.real(np.trace(rho @ rho)))
    elapsed = time.perf_counter() - t0

    return times, f_int, purity, gamma_p0, max_trace_err, m_used_max, elapsed


def run_experiment_6():
    print("Running Experiment 6: Sparse Liouvillian + First-Principles Arnoldi-Krylov (N = 2, 4, 6)...")
    J, gamma, c_corr, t_max = 0.4, 0.5, 0.95, 3.0
    n_list = [2, 4, 6]

    results = {}
    for N in n_list:
        H, L_super = build_xy_chain_liouvillian(N, J=J, gamma=gamma, c_corr=c_corr)
        psi_ghz = make_ghz_state(N)
        psi_dfs = make_dfs_dimer_state(N)

        t, f_ghz, p_ghz, gp_ghz, tr_ghz, m_ghz, dt_ghz = propagate_krylov(H, L_super, psi_ghz, t_max=t_max)
        _, f_dfs, p_dfs, gp_dfs, tr_dfs, m_dfs, dt_dfs = propagate_krylov(H, L_super, psi_dfs, t_max=t_max)

        rate_exact = 2.0 * gamma * (c_corr * N**2 + (1.0 - c_corr) * N)
        f_ghz_exact = 0.5 * (1.0 + np.exp(-rate_exact * t))
        max_err = float(np.max(np.abs(f_ghz - f_ghz_exact)))

        density_pct = 100.0 * L_super.nnz / (L_super.shape[0] ** 2)
        results[N] = {
            "t": t, "f_ghz": f_ghz, "f_ghz_exact": f_ghz_exact, "f_dfs": f_dfs,
            "gp_ghz": gp_ghz, "gp_dfs": gp_dfs, "nnz": L_super.nnz,
            "dim_L": L_super.shape[0], "dt": dt_ghz + dt_dfs, "err": max_err,
        }
        print(
            f"  [N={N}] L: {L_super.shape[0]}x{L_super.shape[0]} (nnz={L_super.nnz:,}, {density_pct:.2f}% dense) | "
            f"m_krylov(GHZ/DFS)={m_ghz}/{m_dfs} | GHZ err={max_err:.2e} | max|Tr-1|={max(tr_ghz, tr_dfs):.2e} | "
            f"Gamma_P(0): GHZ={gp_ghz:.2f} vs DFS={gp_dfs:.2f} ({gp_ghz/gp_dfs:.1f}x) | time={dt_ghz+dt_dfs:.2f}s"
        )

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14.0, 5.5), dpi=200)
    fig.suptitle(
        "Experiment 6: Scalable Many-Body Tubulin Chain (Sparse Liouvillian + Arnoldi-Krylov)\n"
        r"$N \in \{2, 4, 6\}$ Qubits ($d^2 \leq 4096$, $m_{\mathrm{Krylov}} \leq 16$, $c = 0.95$): $O(N^2)$ Superdecoherence vs. $O(N)$ DFS Leakage",
        fontsize=11.6, fontweight="bold", y=0.99
    )

    colors_ghz = {2: "#ff9896", 4: "#d62728", 6: "#7f0000"}
    colors_dfs = {2: "#aec7e8", 4: "#1f77b4", 6: "#08306b"}

    for N in n_list:
        r = results[N]
        ax1.plot(r["t"], r["f_dfs"], color=colors_dfs[N], lw=2.2, label=rf"DFS Dimer $|\Psi^-\rangle^{{\otimes {N//2}}}$ ($N={N}$)")
        ax1.plot(r["t"], r["f_ghz"], color=colors_ghz[N], ls="--", lw=2.0, label=rf"GHZ Superdecoherence ($N={N}$)")
        ax1.plot(r["t"][::12], r["f_ghz_exact"][::12], "o", color=colors_ghz[N], ms=3.5, alpha=0.85)

    ax1.axhline(0.5, color="dimgray", ls=":", lw=1.1)
    ax1.text(1.55, 0.468, "GHZ Dephased Floor (0.50)", fontsize=8.0, color="dimgray")
    ax1.set_xlim(0, t_max)
    ax1.set_ylim(0.45, 1.03)
    ax1.set_xlabel(r"Dimensionless Time ($t$)")
    ax1.set_ylabel(r"Interaction-Picture Fidelity $F_{\mathrm{int}}(t)$")
    ax1.set_title("A. Many-Body Fidelity (Lines: Arnoldi-Krylov, Dots: Exact GHZ)", fontweight="bold")
    ax1.legend(loc="lower right", bbox_to_anchor=(0.99, 0.13), ncol=2, fontsize=6.9, framealpha=0.95)
    ax1.grid(True, ls=":", alpha=0.45)

    Ns = np.array(n_list, dtype=float)
    gp_ghz_arr = np.array([results[N]["gp_ghz"] for N in n_list])
    gp_dfs_arr = np.array([results[N]["gp_dfs"] for N in n_list])
    N_cont = np.linspace(2.0, 6.2, 100)

    ax2.plot(N_cont, 2.0 * gamma * (c_corr * N_cont**2 + (1.0 - c_corr) * N_cont),
             color="#d62728", ls="--", lw=1.8, label=r"Analytical $2\gamma[c N^2 + (1-c)N]$")
    ax2.plot(N_cont, 2.0 * gamma * (1.0 - c_corr) * N_cont,
             color="#1f77b4", ls="--", lw=1.8, label=r"Analytical DFS Leakage $2\gamma(1-c)N$")
    ax2.scatter(Ns, gp_ghz_arr, color="#b22222", s=65, zorder=5, label="Sparse Liouvillian: GHZ")
    ax2.scatter(Ns, gp_dfs_arr, color="#08306b", s=65, marker="s", zorder=5, label="Sparse Liouvillian: DFS Dimer")

    for N, g_val, d_val in zip(n_list, gp_ghz_arr, gp_dfs_arr):
        ax2.annotate(f"{g_val/d_val:.0f}x", xy=(N, g_val), xytext=(0, 8),
                     textcoords="offset points", ha="center", fontsize=8.5, fontweight="bold", color="#7f0000")

    ax2.set_yscale("log")
    ax2.set_xticks(n_list)
    ax2.set_xlim(1.6, 6.4)
    ax2.set_ylim(0.05, 100.0)
    ax2.set_xlabel(r"Chain Length (Number of Interacting Tubulins $N$)")
    ax2.set_ylabel(r"Initial Purity Decay Rate $\Gamma_{\mathcal{P}}(0)$")
    ax2.set_title("B. Diverging Protection Ratio (GHZ vs. DFS Scaling)", fontweight="bold")
    ax2.legend(loc="center right", bbox_to_anchor=(0.98, 0.48), fontsize=7.8, framealpha=0.95)
    ax2.grid(True, which="both", ls=":", alpha=0.45)

    plt.tight_layout(rect=[0, 0, 1, 0.90])
    out = "figures/06_scalable_chain_krylov.png"
    plt.savefig(out)
    plt.close(fig)
    print(f"  Saved -> {out}")


if __name__ == "__main__":
    run_experiment_6()