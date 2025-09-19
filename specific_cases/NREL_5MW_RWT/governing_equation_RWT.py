import numpy as np
import pandas as pd
from scipy.interpolate import interp1d
from chebyshev import *

def gov_eq(q, qdot, t, n, l, k_vector,fbar, mbar, ftip, ftip_g, mtip, BC, Omega_ref):
    """
    Blade property data is read from a text file stored in the 'Blade_Properties'
    folder (file: NREL_5MW_RWT.txt)
    """

    #---------------------------------------------------------
    # Reading blade properties from NREL_5MW_RWT.txt
    #---------------------------------------------------------
    data_file = "Blade_Properties/NREL_5MW_RWT.txt"
    # Using a raw string for the separator
    df = pd.read_csv(data_file, sep=r'\s+', skiprows=2)
    df.columns = ["Radius", "BlFract", "AeroCent", "StrcTwst", "BMassDen", 
                  "FlpStff", "EdgStff", "GJStff", "EAStff", "Alpha", 
                  "FlpIner", "EdgIner", "PrecrvRef", "PreswpRef", "FlpcgOf", 
                  "EdgcgOf", "FlpEAOf", "EdgEAOf"]
    
    # Extracting columns for interpolation
    x_table       = df["Radius"].to_numpy()           # (m)
    EAStff_data   = df["EAStff"].to_numpy()           # (N)  -> EA
    FlpStff_data  = df["FlpStff"].to_numpy()          # (N·m²) -> EI₂
    EdgStff_data  = df["EdgStff"].to_numpy()          # (N·m²) -> EI₃
    GJStff_data   = df["GJStff"].to_numpy()           # (N·m²) -> GJ
    mu_data       = df["BMassDen"].to_numpy()         # (kg/m)
    FlpIner_data  = df["FlpIner"].to_numpy()          # (kg·m) -> i₂
    EdgIner_data  = df["EdgIner"].to_numpy()          # (kg·m) -> i₃
    EdgcgOf_data  = df["EdgcgOf"].to_numpy()          # (m) -> xbar3
    StrcTwst_data = df["StrcTwst"].to_numpy()         # (º) -> k₁
    
    # Interpolation functions
    EAStff_interp  = interp1d(x_table, EAStff_data, kind='linear', fill_value="extrapolate")
    FlpStff_interp = interp1d(x_table, FlpStff_data, kind='linear', fill_value="extrapolate")
    EdgStff_interp = interp1d(x_table, EdgStff_data, kind='linear', fill_value="extrapolate")
    GJStff_interp  = interp1d(x_table, GJStff_data,  kind='linear', fill_value="extrapolate")
    mu_interp      = interp1d(x_table, mu_data,       kind='linear', fill_value="extrapolate")
    FlpIner_interp = interp1d(x_table, FlpIner_data,  kind='linear', fill_value="extrapolate")
    EdgIner_interp = interp1d(x_table, EdgIner_data,  kind='linear', fill_value="extrapolate")
    EdgcgOf_interp = interp1d(x_table, EdgcgOf_data,  kind='linear', fill_value="extrapolate")
    StrcTwst_interp= interp1d(x_table, StrcTwst_data, kind='linear', fill_value="extrapolate")
    
    #---------------------------------------------------------
    # Defining stiffness matrix from NREL_5MW_RWT.txt
    #---------------------------------------------------------
    def Ka_func(x_val):
        """Top-left 3×3 block: axial (1/EA) and shear (set to 0)."""
        EA_inv = 1.0 / EAStff_interp(x_val)
        GA2_inv = 0.0
        GA3_inv = 0.0
        return np.array([
            [EA_inv, 0.0,    0.0],
            [0.0,    GA2_inv, 0.0],
            [0.0,    0.0,    GA3_inv]
        ])

    def Kb_func(x_val):
        """3×3 coupling block (zero for an uncoupled cross-section)."""
        return np.zeros((3, 3))

    def Kd_func(x_val):
        """
        Bottom-right 3×3 block: torsion and bending.
        Uses 1/GJ, 1/EI₂ (flapwise), and 1/EI₃ (edgewise).
        """
        GJ_inv      = 1.0 / GJStff_interp(x_val)
        FlpStff_inv = 1.0 / FlpStff_interp(x_val)
        EdgStff_inv = 1.0 / EdgStff_interp(x_val)
        return np.array([
            [GJ_inv,       0.0,          0.0],
            [0.0,          FlpStff_inv,  0.0],
            [0.0,          0.0,          EdgStff_inv]
        ])
    
    #---------------------------------------------------------
    # Defining inertia matrix from NREL_5MW_RWT.txt
    #---------------------------------------------------------
    def Inertia_func(x_val):
        i2 = FlpIner_interp(x_val)
        i3 = EdgIner_interp(x_val)
        return np.array([
            [i2 + i3, 0.0, 0.0],
            [0.0,     i2,  0.0],
            [0.0,     0.0, i3]
        ])
    
    #---------------------------------------------------------
    # Defining offset from COG from NREL_5MW_RWT.txt
    #---------------------------------------------------------
    def xbar_tilde(x_val):
        xbar2_val = 0.0
        xbar3_val = EdgcgOf_interp(x_val)
        return np.array([
            [0, -xbar3_val, xbar2_val],
            [xbar3_val, 0, 0],
            [-xbar2_val, 0, 0]
        ])
    
    # Instead of taking k1 from k_vector, we now obtain k1 from the text file.
    # k2 and k3 remain as provided in k_vector.
    def k_tilde_func(x_val):
        k1_val = StrcTwst_interp(x_val)
        k2_val = k_vector[1]
        k3_val = k_vector[2]
        return np.array([
            [0, -k3_val, k2_val],
            [k3_val, 0, -k1_val],
            [-k2_val, k1_val, 0]
        ])
    
    #---------------------------------------------------------
    # Defining Chebyshev points
    #---------------------------------------------------------
    x = np.zeros(n + 1)
    res = np.zeros_like(q)
    for i in range(n + 1):
        x[i] = np.cos((2 * (i + 1) - 1) * np.pi / (2 * n))
        x[i] = (l / 2) * (x[i] + 1)
    
    #---------------------------------------------------------
    # Extracting the Chebyshev coefficients
    #---------------------------------------------------------
    a1 = q[0      :1*(n+1)]
    a2 = q[1*(n+1):2*(n+1)]
    a3 = q[2*(n+1):3*(n+1)]
    b1 = q[3*(n+1):4*(n+1)]
    b2 = q[4*(n+1):5*(n+1)]
    b3 = q[5*(n+1):6*(n+1)]
    c1 = q[6*(n+1):7*(n+1)]
    c2 = q[7*(n+1):8*(n+1)]
    c3 = q[8*(n+1):9*(n+1)]
    d1 = q[9*(n+1):10*(n+1)]
    d2 = q[10*(n+1):11*(n+1)]
    d3 = q[11*(n+1):12*(n+1)]
    m1 = q[12*(n+1):13*(n+1)]
    m2 = q[13*(n+1):14*(n+1)]
    m3 = q[14*(n+1):15*(n+1)]
    
    a1dot = qdot[0      :1*(n+1)]
    a2dot = qdot[1*(n+1):2*(n+1)]
    a3dot = qdot[2*(n+1):3*(n+1)]
    b1dot = qdot[3*(n+1):4*(n+1)]
    b2dot = qdot[4*(n+1):5*(n+1)]
    b3dot = qdot[5*(n+1):6*(n+1)]
    c1dot = qdot[6*(n+1):7*(n+1)]
    c2dot = qdot[7*(n+1):8*(n+1)]
    c3dot = qdot[8*(n+1):9*(n+1)]
    d1dot = qdot[9*(n+1):10*(n+1)]
    d2dot = qdot[10*(n+1):11*(n+1)]
    d3dot = qdot[11*(n+1):12*(n+1)]
    m1dot = qdot[12*(n+1):13*(n+1)]
    m2dot = qdot[13*(n+1):14*(n+1)]
    m3dot = qdot[14*(n+1):15*(n+1)]
    
    #---------------------------------------------------------
    # Defining the Chebyshev series functions
    #---------------------------------------------------------
    def F1(x_val, coeff): return cheb_series(n, 0, l, x_val, coeff)
    def F2(x_val, coeff): return cheb_series(n, 0, l, x_val, coeff)
    def F3(x_val, coeff): return cheb_series(n, 0, l, x_val, coeff)
    def dF1(x_val, coeff): return cheb_series(n, 1, l, x_val, coeff)
    def dF2(x_val, coeff): return cheb_series(n, 1, l, x_val, coeff)
    def dF3(x_val, coeff): return cheb_series(n, 1, l, x_val, coeff)
    def F1dot(x_val, coeff): return cheb_series(n, 0, l, x_val, coeff)
    def F2dot(x_val, coeff): return cheb_series(n, 0, l, x_val, coeff)
    def F3dot(x_val, coeff): return cheb_series(n, 0, l, x_val, coeff)
    
    def M1(x_val, coeff): return cheb_series(n, 0, l, x_val, coeff)
    def M2(x_val, coeff): return cheb_series(n, 0, l, x_val, coeff)
    def M3(x_val, coeff): return cheb_series(n, 0, l, x_val, coeff)
    def dM1(x_val, coeff): return cheb_series(n, 1, l, x_val, coeff)
    def dM2(x_val, coeff): return cheb_series(n, 1, l, x_val, coeff)
    def dM3(x_val, coeff): return cheb_series(n, 1, l, x_val, coeff)
    def M1dot(x_val, coeff): return cheb_series(n, 0, l, x_val, coeff)
    def M2dot(x_val, coeff): return cheb_series(n, 0, l, x_val, coeff)
    def M3dot(x_val, coeff): return cheb_series(n, 0, l, x_val, coeff)
    
    def V1(x_val, coeff): return cheb_series(n, 0, l, x_val, coeff)
    def V2(x_val, coeff): return cheb_series(n, 0, l, x_val, coeff)
    def V3(x_val, coeff): return cheb_series(n, 0, l, x_val, coeff)
    def dV1(x_val, coeff): return cheb_series(n, 1, l, x_val, coeff)
    def dV2(x_val, coeff): return cheb_series(n, 1, l, x_val, coeff)
    def dV3(x_val, coeff): return cheb_series(n, 1, l, x_val, coeff)
    def V1dot(x_val, coeff): return cheb_series(n, 0, l, x_val, coeff)
    def V2dot(x_val, coeff): return cheb_series(n, 0, l, x_val, coeff)
    def V3dot(x_val, coeff): return cheb_series(n, 0, l, x_val, coeff)
    
    def Omega1(x_val, coeff): return cheb_series(n, 0, l, x_val, coeff)
    def Omega2(x_val, coeff): return cheb_series(n, 0, l, x_val, coeff)
    def Omega3(x_val, coeff): return cheb_series(n, 0, l, x_val, coeff)
    def dOmega1(x_val, coeff): return cheb_series(n, 1, l, x_val, coeff)
    def dOmega2(x_val, coeff): return cheb_series(n, 1, l, x_val, coeff)
    def dOmega3(x_val, coeff): return cheb_series(n, 1, l, x_val, coeff)
    def Omega1dot(x_val, coeff): return cheb_series(n, 0, l, x_val, coeff)
    def Omega2dot(x_val, coeff): return cheb_series(n, 0, l, x_val, coeff)
    def Omega3dot(x_val, coeff): return cheb_series(n, 0, l, x_val, coeff)
    
    def g1(x_val, coeff): return cheb_series(n, 0, l, x_val, coeff)
    def g2(x_val, coeff): return cheb_series(n, 0, l, x_val, coeff)
    def g3(x_val, coeff): return cheb_series(n, 0, l, x_val, coeff)
    def dg1(x_val, coeff): return cheb_series(n, 1, l, x_val, coeff)
    def dg2(x_val, coeff): return cheb_series(n, 1, l, x_val, coeff)
    def dg3(x_val, coeff): return cheb_series(n, 1, l, x_val, coeff)
    def g1dot(x_val, coeff): return cheb_series(n, 0, l, x_val, coeff)
    def g2dot(x_val, coeff): return cheb_series(n, 0, l, x_val, coeff)
    def g3dot(x_val, coeff): return cheb_series(n, 0, l, x_val, coeff)
    
    # Define vector-valued functions.
    F = lambda x_val, a1, a2, a3: np.array([F1(x_val, a1), F2(x_val, a2), F3(x_val, a3)])
    M = lambda x_val, b1, b2, b3: np.array([M1(x_val, b1), M2(x_val, b2), M3(x_val, b3)])
    V = lambda x_val, c1, c2, c3: np.array([V1(x_val, c1), V2(x_val, c2), V3(x_val, c3)])
    Omega = lambda x_val, d1, d2, d3: np.array([Omega1(x_val, d1), Omega2(x_val, d2), Omega3(x_val, d3)])
    g   = lambda x_val, m1, m2, m3: np.array([g1(x_val, m1), g2(x_val, m2), g3(x_val, m3)])
    
    dF = lambda x_val, a1, a2, a3: np.array([dF1(x_val, a1), dF2(x_val, a2), dF3(x_val, a3)])
    dM = lambda x_val, b1, b2, b3: np.array([dM1(x_val, b1), dM2(x_val, b2), dM3(x_val, b3)])
    dV = lambda x_val, c1, c2, c3: np.array([dV1(x_val, c1), dV2(x_val, c2), dV3(x_val, c3)])
    dOmega = lambda x_val, d1, d2, d3: np.array([dOmega1(x_val, d1), dOmega2(x_val, d2), dOmega3(x_val, d3)])
    dg = lambda x_val, m1, m2, m3: np.array([dg1(x_val, m1), dg2(x_val, m2), dg3(x_val, m3)])
    
    Fdot = lambda x_val, a1dot, a2dot, a3dot: np.array([F1dot(x_val, a1dot), F2dot(x_val, a2dot), F3dot(x_val, a3dot)])
    Mdot = lambda x_val, b1dot, b2dot, b3dot: np.array([M1dot(x_val, b1dot), M2dot(x_val, b2dot), M3dot(x_val, b3dot)])
    Vdot = lambda x_val, c1dot, c2dot, c3dot: np.array([V1dot(x_val, c1dot), V2dot(x_val, c2dot), V3dot(x_val, c3dot)])
    Omegadot = lambda x_val, d1dot, d2dot, d3dot: np.array([Omega1dot(x_val, d1dot), Omega2dot(x_val, d2dot), Omega3dot(x_val, d3dot)])
    gdot = lambda x_val, m1dot, m2dot, m3dot: np.array([g1dot(x_val, m1dot), g2dot(x_val, m2dot), g3dot(x_val, m3dot)])
    



    Delta = np.eye(3)
    
    # Define variable stiffness functions.
    gamma = lambda x_val, a1, a2, a3, b1, b2, b3: (Ka_func(x_val) @ F(x_val, a1, a2, a3) + Kb_func(x_val) @ M(x_val, b1, b2, b3))
    kappa = lambda x_val, a1, a2, a3, b1, b2, b3: (Kb_func(x_val).T @ F(x_val, a1, a2, a3) + Kd_func(x_val) @ M(x_val, b1, b2, b3))
    
    gammadot = lambda x_val, a1dot, a2dot, a3dot, b1dot, b2dot, b3dot: (Ka_func(x_val) @ Fdot(x_val, a1dot, a2dot, a3dot) + Kb_func(x_val) @ Mdot(x_val, b1dot, b2dot, b3dot))
    kappadot = lambda x_val, a1dot, a2dot, a3dot, b1dot, b2dot, b3dot: (Kb_func(x_val).T @ Fdot(x_val, a1dot, a2dot, a3dot) + Kd_func(x_val) @ Mdot(x_val, b1dot, b2dot, b3dot))
    
    kappa_tilde = lambda x_val, a1, a2, a3, b1, b2, b3: np.array([
        [0, -kappa(x_val, a1, a2, a3, b1, b2, b3)[2],  kappa(x_val, a1, a2, a3, b1, b2, b3)[1]],
        [kappa(x_val, a1, a2, a3, b1, b2, b3)[2], 0, -kappa(x_val, a1, a2, a3, b1, b2, b3)[0]],
        [-kappa(x_val, a1, a2, a3, b1, b2, b3)[1], kappa(x_val, a1, a2, a3, b1, b2, b3)[0], 0]
    ])
    gamma_tilde = lambda x_val, a1, a2, a3, b1, b2, b3: np.array([
        [0, -gamma(x_val, a1, a2, a3, b1, b2, b3)[2],  gamma(x_val, a1, a2, a3, b1, b2, b3)[1]],
        [gamma(x_val, a1, a2, a3, b1, b2, b3)[2], 0, -gamma(x_val, a1, a2, a3, b1, b2, b3)[0]],
        [-gamma(x_val, a1, a2, a3, b1, b2, b3)[1], gamma(x_val, a1, a2, a3, b1, b2, b3)[0], 0]
    ])
    
    # Update L_func, P_func, Ldot, and Pdot.
    L_func = lambda x_val, c1, c2, c3, d1, d2, d3: (mu_interp(x_val) * Delta @ V(x_val, c1, c2, c3) - mu_interp(x_val) * xbar_tilde(x_val) @ Omega(x_val, d1, d2, d3))
    P_func = lambda x_val, c1, c2, c3, d1, d2, d3: (mu_interp(x_val) * xbar_tilde(x_val) @ V(x_val, c1, c2, c3) + Inertia_func(x_val) @ Omega(x_val, d1, d2, d3))
    
    Ldot = lambda x_val, c1dot, c2dot, c3dot, d1dot, d2dot, d3dot: ( mu_interp(x_val) * Delta @ Vdot(x_val, c1dot, c2dot, c3dot) - mu_interp(x_val) * xbar_tilde(x_val) @ Omegadot(x_val, d1dot, d2dot, d3dot))
    Pdot = lambda x_val, c1dot, c2dot, c3dot, d1dot, d2dot, d3dot: (mu_interp(x_val) * xbar_tilde(x_val) @ Vdot(x_val, c1dot, c2dot, c3dot) + Inertia_func(x_val) @ Omegadot(x_val, d1dot, d2dot, d3dot))
    
    V_tilde = lambda x_val, c1, c2, c3: np.array([
        [0, -V3(x_val, c3), V2(x_val, c2)],
        [V3(x_val, c3), 0, -V1(x_val, c1)],
        [-V2(x_val, c2), V1(x_val, c1), 0]
    ])
    Omega_tilde = lambda x_val, d1, d2, d3: np.array([
        [0, -Omega3(x_val, d3), Omega2(x_val, d2)],
        [Omega3(x_val, d3), 0, -Omega1(x_val, d1)],
        [-Omega2(x_val, d2), Omega1(x_val, d1), 0]
    ])
    
    #---------------------------------------------------------
    # Defining Governing Equations
    #---------------------------------------------------------
    RES1 = lambda x_val, a1, a2, a3, b1, b2, b3, c1, c2, c3, d1, d2, d3, c1dot, c2dot, c3dot, d1dot, d2dot, d3dot: (dF(x_val, a1, a2, a3) + (kappa_tilde(x_val, a1, a2, a3, b1, b2, b3) + k_tilde_func(x_val)) @ F(x_val, a1, a2, a3) + fbar - Ldot(x_val, c1dot, c2dot, c3dot, d1dot, d2dot, d3dot) - (Omega_tilde(x_val, d1, d2, d3) @ L_func(x_val, c1, c2, c3, d1, d2, d3)))
    RES2 = lambda x_val, a1, a2, a3, b1, b2, b3, d1, d2, d3, c1dot, c2dot, c3dot, d1dot, d2dot, d3dot: (dM(x_val, b1, b2, b3) + (kappa_tilde(x_val, a1, a2, a3, b1, b2, b3) + k_tilde_func(x_val)) @ M(x_val, b1, b2, b3) + ((np.array([[0,0,0],[0,0,-1.0],[0,1.0,0]]) + gamma_tilde(x_val, a1, a2, a3, b1, b2, b3))  @ F(x_val, a1, a2, a3)) + mbar - Pdot(x_val, c1dot, c2dot, c3dot, d1dot, d2dot, d3dot) - (Omega_tilde(x_val, d1, d2, d3) @ P_func(x_val, c1, c2, c3, d1, d2, d3)) - (V_tilde(x_val, c1, c2, c3) @ L_func(x_val, c1, c2, c3, d1, d2, d3)))
    RES3 = lambda x_val, a1, a2, a3, b1, b2, b3, c1, c2, c3, d1, d2, d3, a1dot, a2dot, a3dot, b1dot, b2dot, b3dot: (dV(x_val, c1, c2, c3) + (kappa_tilde(x_val, a1, a2, a3, b1, b2, b3) + k_tilde_func(x_val)) @ V(x_val, c1, c2, c3) + (np.array([[0,0,0],[0,0,-1.0],[0,1.0,0]]) + gamma_tilde(x_val, a1, a2, a3, b1, b2, b3)) @ Omega(x_val, d1, d2, d3) - gammadot(x_val, a1dot, a2dot, a3dot, b1dot, b2dot, b3dot))
    RES4 = lambda x_val, a1, a2, a3, b1, b2, b3, d1, d2, d3, a1dot, a2dot, a3dot, b1dot, b2dot, b3dot: (dOmega(x_val, d1, d2, d3) + (kappa_tilde(x_val, a1, a2, a3, b1, b2, b3) + k_tilde_func(x_val)) @ Omega(x_val, d1, d2, d3) - kappadot(x_val, a1dot, a2dot, a3dot, b1dot, b2dot, b3dot)) 
    RES5 = lambda x_val, a1, a2, a3, b1, b2, b3, m1, m2, m3: (dg(x_val, m1, m2, m3) + (kappa_tilde(x_val, a1, a2, a3, b1, b2, b3) + k_tilde_func(x_val)) @ g(x_val, m1, m2, m3))    
    RES6 = lambda x_val, d1, d2, d3, m1, m2, m3, m1dot, m2dot, m3dot: (gdot(x_val, m1dot, m2dot, m3dot) + Omega_tilde(x_val, d1, d2, d3) @ g(x_val, m1, m2, m3))
    
    #---------------------------------------------------------
    # Step 8: Assemble the residuals at the collocation points.
    #---------------------------------------------------------
    for i in range(n):
        res[i]         = RES1(x[i], a1, a2, a3, b1, b2, b3, c1, c2, c3, d1, d2, d3, c1dot, c2dot, c3dot, d1dot, d2dot, d3dot)[0]
        res[n + i]     = RES1(x[i], a1, a2, a3, b1, b2, b3, c1, c2, c3, d1, d2, d3, c1dot, c2dot, c3dot, d1dot, d2dot, d3dot)[1]
        res[2*n + i]   = RES1(x[i], a1, a2, a3, b1, b2, b3, c1, c2, c3, d1, d2, d3, c1dot, c2dot, c3dot, d1dot, d2dot, d3dot)[2]

        res[3*n + i]   = RES2(x[i], a1, a2, a3, b1, b2, b3, d1, d2, d3, c1dot, c2dot, c3dot, d1dot, d2dot, d3dot)[0]
        res[4*n + i]   = RES2(x[i], a1, a2, a3, b1, b2, b3, d1, d2, d3, c1dot, c2dot, c3dot, d1dot, d2dot, d3dot)[1]
        res[5*n + i]   = RES2(x[i], a1, a2, a3, b1, b2, b3, d1, d2, d3, c1dot, c2dot, c3dot, d1dot, d2dot, d3dot)[2]

        res[6*n + i]   = RES3(x[i], a1, a2, a3, b1, b2, b3, c1, c2, c3, d1, d2, d3, a1dot, a2dot, a3dot, b1dot, b2dot, b3dot)[0]
        res[7*n + i]   = RES3(x[i], a1, a2, a3, b1, b2, b3, c1, c2, c3, d1, d2, d3, a1dot, a2dot, a3dot, b1dot, b2dot, b3dot)[1]
        res[8*n + i]   = RES3(x[i], a1, a2, a3, b1, b2, b3, c1, c2, c3, d1, d2, d3, a1dot, a2dot, a3dot, b1dot, b2dot, b3dot)[2]

        res[9*n + i]   = RES4(x[i], a1, a2, a3, b1, b2, b3, d1, d2, d3, a1dot, a2dot, a3dot, b1dot, b2dot, b3dot)[0]
        res[10*n + i]  = RES4(x[i], a1, a2, a3, b1, b2, b3, d1, d2, d3, a1dot, a2dot, a3dot, b1dot, b2dot, b3dot)[1]
        res[11*n + i]  = RES4(x[i], a1, a2, a3, b1, b2, b3, d1, d2, d3, a1dot, a2dot, a3dot, b1dot, b2dot, b3dot)[2]

        res[12*n + i]  = RES5(x[i], a1, a2, a3, b1, b2, b3, m1, m2, m3)[0]
        res[13*n + i]  = RES5(x[i], a1, a2, a3, b1, b2, b3, m1, m2, m3)[1]
        res[14*n + i]  = RES5(x[i], a1, a2, a3, b1, b2, b3, m1, m2, m3)[2]
    
    #---------------------------------------------------------
    # Clamped-Free Boundary Conditions
    #---------------------------------------------------------
    if BC == 1:
        # At the tip (x = L)
        res[15*n]   = F1(l, a1) + ftip[0] + ftip_g[0] * g1(l, m1)
        res[15*n+1] = F2(l, a2) + ftip[1] + ftip_g[1] * g2(l, m2)
        res[15*n+2] = F3(l, a3) + ftip[2] + ftip_g[2] * g3(l, m3)
        
        res[15*n+3] = M1(l, b1) + mtip[0]
        res[15*n+4] = M2(l, b2) + mtip[1]
        res[15*n+5] = M3(l, b3) + mtip[2]
        
        # At the root (x = 0)
        res[15*n+6]  = V1(0, c1)
        res[15*n+7]  = V2(0, c2)
        res[15*n+8]  = V3(0, c3)
        res[15*n+9]  = Omega1(0, d1) + Omega_ref[0]
        res[15*n+10] = Omega2(0, d2) + Omega_ref[1]
        res[15*n+11] = Omega3(0, d3) + Omega_ref[2]
        res[15*n+12] = g1(0, m1)
        res[15*n+13] = g2(0, m2)
        res[15*n+14] = g3(0, m3) + 1

    return res
