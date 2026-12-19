(* ============================================================================
   Orch-OR vs. Decoherence: Literature-Calibrated Open Quantum Systems (Exp 1-5)
   Synchronized Wolfram Language counterpart to scripts/orch_or_experiments.py
   ============================================================================ *)

(* --- 1. Literature-Validated Constants (SI) --- *)
hbar   = 1.054571817*^-34;
kB     = 1.380649*^-23;
G      = 6.67430*^-11;
eps0   = 8.8541878128*^-12;
eChg   = 1.602176634*^-19;
NA     = 6.02214076*^23;

Tbrain   = 310.0;                 (* 37 C physiological temperature [K] *)
epsWater = 74.2;                  (* Bulk water dielectric constant at 310 K *)
epsTub   = 8.41;                  (* Tubulin dielectric constant (Tuszynski SPR) *)
Iion     = 150.0;                 (* 150 mM = 150 mol/m^3 *)
lamD     = Sqrt[(eps0 * epsWater * kB * Tbrain) / (2.0 * NA * eChg^2 * Iion)];

mTub     = 1.8266*^-22;           (* ~110 kDa tubulin dimer [kg] *)
rTub     = 2.0*^-9;               (* Effective tubulin radius [m] *)
nNuc     = 8000.0;                (* Heavy C/N/O nuclei per dimer *)
mNuc     = mTub / nNuc;
rNuc     = 2.5*^-15;              (* Nuclear radius [m] *)
r0GS     = 5.4*^-11;              (* Gran Sasso bound: 0.54 A (Donadi+21) *)
r0Xenon  = 4.5*^-10;              (* XENONnT bound: 4.5 A *)

mIon     = 6.5*^-26;              (* K+ ion mass [kg] *)
dTeg     = 1.4*^-8;               (* Ion distance ~14 nm (Tegmark 2000) *)
qTeg     = 18.0 * eChg;
pAxial   = 337.0 * 3.33564*^-30;  (* Axial dipole 337 D (Hagan+02) *)

(* Exact C^1 overlap gravitational self-energy of two uniform spheres *)
egSphere[s_, m_, r_] := Module[{u = s / r, pref = G * m^2 / r},
   If[u <= 2.0,
      pref * (0.5 * u^2 - (3.0/16.0) * u^3 + (1.0/160.0) * u^5),
      pref * (1.2 - 1.0 / u)
   ]
];

egTubulin[a_, mode_ : "xenon"] := Switch[mode,
   "sphere",    egSphere[a, mTub, rTub],
   "nuclear",   nNuc * egSphere[a, mNuc, rNuc] + egSphere[a, mTub, rTub],
   "gransasso", nNuc * egSphere[a, mNuc, r0GS] + egSphere[a, mTub, rTub],
   "xenon",     nNuc * egSphere[a, mNuc, r0Xenon] + egSphere[a, mTub, rTub]
];

logTauOR[logN_, logA_, mode_ : "xenon"] :=
   Log10[hbar] - logN - Log10[egTubulin[10.^logA, mode]];

logTauDec[logN_, logA_, alpha_, dist_ : dTeg, epsVal_ : epsWater, qVal_ : qTeg] :=
   Module[{pref = (4.0 * Pi * eps0 * epsVal * dist^3 * Sqrt[mIon * kB * Tbrain]) / (qVal * eChg)},
      Log10[pref] - logA - alpha * logN
   ];

(* === EXPERIMENT 1: Phase Diagrams (XENONnT-Consistent) === *)
pExp1A = ContourPlot[
   logTauDec[logN, logA, 1.0] - logTauOR[logN, logA, "xenon"],
   {logN, 0, 12}, {logA, -15, -8},
   ColorFunction -> "ThermometerColors", PlotLegends -> Automatic,
   Contours -> 12, ContourLabels -> True,
   FrameLabel -> {"Log10(N)", "Log10(a [m])"},
   PlotLabel -> Style["Exp 1 (XENONnT, \[Alpha]=1): Log10(\[Tau]_dec/\[Tau]_OR)", 11, Bold],
   ImageSize -> 360
];
pExp1B = ContourPlot[
   logTauDec[logN, logA, 2.0] - logTauOR[logN, logA, "xenon"],
   {logN, 0, 12}, {logA, -15, -8},
   ColorFunction -> "ThermometerColors", PlotLegends -> Automatic,
   Contours -> 12, ContourLabels -> True,
   FrameLabel -> {"Log10(N)", "Log10(a [m])"},
   PlotLabel -> Style["Exp 1 (XENONnT, \[Alpha]=2): Log10(\[Tau]_dec/\[Tau]_OR)", 11, Bold],
   ImageSize -> 360
];

(* === EXPERIMENT 2: Interacting Tubulin Pair (Interaction-Picture Fidelity & Purity) === *)
I2 = IdentityMatrix[2];
sx = {{0, 1}, {1, 0}}; sy = {{0, -I}, {I, 0}}; sz = {{1, 0}, {0, -1}};
kron[a_, b_] := KroneckerProduct[a, b];
sz1 = kron[sz, I2]; sz2 = kron[I2, sz]; Hpair = 0.5 * (sz1 + sz2) + 0.4 * kron[sx, sx];

diss[L_, r_] := Module[{Ld = ConjugateTranspose[L]},
   L . r . Ld - 0.5 * (Ld . L . r + r . Ld . L)
];

solvePair[psi0_, gam_, c_, tMax_ : 5.0] := Module[{rho0, Lc, L1, L2, eq},
   rho0 = Outer[Times, psi0, Conjugate[psi0]];
   Lc = Sqrt[c * gam] * (sz1 + sz2);
   L1 = Sqrt[(1.0 - c) * gam] * sz1;
   L2 = Sqrt[(1.0 - c) * gam] * sz2;
   eq = rho'[t] == -I * (Hpair . rho[t] - rho[t] . Hpair) + diss[Lc, rho[t]] + diss[L1, rho[t]] + diss[L2, rho[t]];
   NDSolveValue[{eq, rho[0] == rho0}, rho, {t, 0, tMax}]
];

(* Interaction-picture fidelity removes trivial unitary H precession *)
fidInt[sol_, psi_, t_] := Module[{Udag = MatrixExp[I * Hpair * t], rInt},
   rInt = Udag . sol[t] . ConjugateTranspose[Udag];
   Re[Conjugate[psi] . rInt . psi]
];
purity[sol_, t_] := Re[Tr[sol[t] . sol[t]]];

psiPhiP = {1, 0, 0, 1} / Sqrt[2.0]; psiPsiM = {0, 1, -1, 0} / Sqrt[2.0];
sPhi0 = solvePair[psiPhiP, 0.5, 0.0];  sPhi95 = solvePair[psiPhiP, 0.5, 0.95];
sPsi0 = solvePair[psiPsiM, 0.5, 0.0];  sPsi95 = solvePair[psiPsiM, 0.5, 0.95];

pExp2 = Plot[
   {fidInt[sPhi0, psiPhiP, t], fidInt[sPhi95, psiPhiP, t],
    fidInt[sPsi0, psiPsiM, t], fidInt[sPsi95, psiPsiM, t]},
   {t, 0, 5}, PlotRange -> {0.45, 1.03}, Frame -> True,
   PlotStyle -> {{Red, Dashed, Thick}, {Red, Thick}, {Blue, Dashed, Thick}, {Blue, Thick}},
   FrameLabel -> {"Time", "Interaction-Picture Fidelity F_int(t)"},
   PlotLabel -> Style["Exp 2: Pure Decoherence (Superdecoherence vs. DFS)", 12, Bold],
   ImageSize -> 520
];

(* === EXPERIMENT 3: Structured Bath (Exact EP2 at kappa/g = 4 & Finite-T) === *)
nB = 12;
sp = {{0, 0}, {1, 0}}; sm = {{0, 1}, {0, 0}};
aOp = Table[If[j == i + 1, Sqrt[N[i]], 0.0], {i, 1, nB}, {j, 1, nB}];
adOp = Transpose[aOp];
Hnm = kron[sp, aOp] + kron[sm, adOp];
LdownU = kron[I2, aOp]; LupU = kron[I2, adOp];

solveNM[kappa_, nTh_ : 0.0, tMax_ : 12.0] := Module[{rhoQ0, pB, rho0, L1, L2, eq},
   rhoQ0 = {{0.5, 0.5}, {0.5, 0.5}};
   pB = If[nTh <= 0.0, UnitVector[nB, 1],
      Normalize[Table[(nTh / (nTh + 1.0))^(k - 1), {k, 1, nB}], Total]];
   rho0 = kron[rhoQ0, DiagonalMatrix[pB]];
   L1 = Sqrt[kappa * (nTh + 1.0)] * LdownU;
   L2 = Sqrt[kappa * nTh] * LupU;
   eq = rho'[t] == -I * (Hnm . rho[t] - rho[t] . Hnm) + diss[L1, rho[t]] + diss[L2, rho[t]];
   NDSolveValue[{eq, rho[0] == rho0}, rho, {t, 0, tMax}]
];

cohNM[sol_, t_] := Module[{m = sol[t]},
   2.0 * Abs[Sum[m[[k, nB + k]], {k, 1, nB}]]
];

solMark = solveNM[8.0, 0.0]; solEP2 = solveNM[4.0, 0.0]; solNonM = solveNM[0.3, 0.0];
pExp3 = Plot[
   {cohNM[solMark, t], cohNM[solEP2, t], cohNM[solNonM, t]},
   {t, 0, 12}, PlotRange -> {0, 1.05}, Frame -> True,
   PlotStyle -> {{Red, Thick}, {Orange, Dashed, Thick}, {Blue, Thick}},
   FrameLabel -> {"Time (g t)", "l1-Coherence C(t)"},
   PlotLabel -> Style["Exp 3: Exact Critical Point EP2 (\[Kappa]/g = 4.0) vs. Revivals", 12, Bold],
   ImageSize -> 520
];

(* === EXPERIMENT 4: Consistent Debye/Yukawa Screening (Linear vs. Quadratic) === *)
logRatioYuk[Dnm_, logA_, pwr_, mode_ : "xenon"] := Module[{dist = Dnm * 10.^-9, u},
   u = dist / lamD;
   logTauDec[0.0, logA, 1.0, dist, epsWater, eChg] +
      pwr * (u / Log[10.0] - Log10[1.0 + u]) - logTauOR[0.0, logA, mode]
];

pExp4 = ContourPlot[
   logRatioYuk[Dnm, logA, 2, "xenon"], {Dnm, 1, 30}, {logA, -15, -8},
   ColorFunction -> "ThermometerColors", PlotLegends -> Automatic,
   Contours -> {-20, -15, -10, -5, 0, 5, 10}, ContourLabels -> True,
   FrameLabel -> {"Ion-Free Distance D [nm]", "Log10(a [m])"},
   PlotLabel -> Style["Exp 4: Born-Markov Yukawa Budget (310 K, \[Lambda]_D = 0.78 nm)", 12, Bold],
   ImageSize -> 520
];

(* === EXPERIMENT 5: 8x8 Thermal RTN Lindblad (Consistent H_B & Floor = 1/2) === *)
kron3[a_, b_, c_] := KroneckerProduct[a, b, c];
sz1B = kron3[sz, I2, I2]; sz2B = kron3[I2, sz, I2]; sxxB = kron3[sx, sx, I2];
sxB  = kron3[I2, I2, sx]; szB  = kron3[I2, I2, sz];
smB  = kron3[I2, I2, sm]; spB  = kron3[I2, I2, sp];

rho0RTN = KroneckerProduct[Outer[Times, psiPsiM, Conjugate[psiPsiM]], 0.5 * I2];

traceBath[m_] := Table[m[[2(i - 1) + 1, 2(j - 1) + 1]] + m[[2(i - 1) + 2, 2(j - 1) + 2]], {i, 1, 4}, {j, 1, 4}];

solveRTN[delta_, kappa_, tMax_ : 10.0] := Module[{H, Ld, Lu, eq},
   (* Minus sign on szB makes |0>_B the true ground state for smB = |0><1| *)
   H  = 0.5 * sxxB - 0.5 * szB + (sz1B + (1.0 - delta) * sz2B) . sxB;
   Ld = Sqrt[0.5 * kappa] * smB;
   Lu = Sqrt[0.5 * kappa] * spB;
   eq = rho'[t] == -I * (H . rho[t] - rho[t] . H) + diss[Ld, rho[t]] + diss[Lu, rho[t]];
   NDSolveValue[{eq, rho[0] == rho0RTN}, rho, {t, 0, tMax}]
];

fidRTN[sol_, t_] := Re[Conjugate[psiPsiM] . traceBath[sol[t]] . psiPsiM];

sSlow = solveRTN[0.5, 0.1]; sRes = solveRTN[0.5, 1.5]; sFast = solveRTN[0.5, 15.0];
pExp5 = Plot[
   {fidRTN[sSlow, t], fidRTN[sRes, t], fidRTN[sFast, t]},
   {t, 0, 10}, PlotRange -> {0.45, 1.03}, Frame -> True,
   GridLines -> {None, {{0.5, Directive[Gray, Dashed]}}},
   PlotStyle -> {{Blue, Thick}, {Red, Thick}, {Darker[Green], Dashed, Thick}},
   FrameLabel -> {"Time (g t)", "Fidelity F(t)"},
   PlotLabel -> Style["Exp 5: Thermal RTN at \[Delta]=0.5 (Subspace Floor = 1/2)", 12, Bold],
   ImageSize -> 520
];

Print["All 5 literature-calibrated Wolfram Language experiments evaluated successfully."];