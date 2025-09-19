import numpy as np
from chebyshev import *

def gov_eq(q, qdot, t, n, l, A, B, D, mu, xbar_vector, Inertia, k_vector, fbar, mbar, ftip, ftip_g, mtip, BC, Omega_ref):

    # -----------------------------
    # Extract parameters and define constants
    # -----------------------------
    # Extracting xbar1, xbar2, xbar3 values from xbar_vector (undeformed position vector)
    xbar2 = xbar_vector[1]
    xbar3 = xbar_vector[2]

    # Extracting k1, k2, k3 values from k_vector (undeformed curvature and twist vector)
    k1 = k_vector[0]
    k2 = k_vector[1]
    k3 = k_vector[2]

    # Calculating Ka, Kb, Kd Matrices
    Ainv = np.linalg.inv(A)

    Kd = np.linalg.inv(D - B.T @ Ainv @ B)
    Ka = Ainv + Ainv @ B @ Kd @ B.T @ Ainv
    Kb = -Ainv @ B @ Kd


    # Initialising X-Values and Residuals Arrays
    x = np.zeros(n+1)
    res = np.zeros_like(q)
    

    for i in range(n+1):
        x[i] = np.cos((2 * (i + 1) - 1) * np.pi / (2 * n))
        x[i] = (l / 2) * (x[i] + 1)


    # Extracting Coefficients from q and qdot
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


    # Calculating Values

    # F, M, V, Omega = q(t) * Tn(x)                 (Defined in cheb_series function)
    # dF, dM, dV, dOmega = qdot(t) * Tn'(x)         (m = 1)
    # Fdot, Mdot, Vdot, Omegadot = qdot(t) * Tn(x) 

    def F1(x, a1): return cheb_series(n, 0, l, x, a1)
    def F2(x, a2): return cheb_series(n, 0, l, x, a2)
    def F3(x, a3): return cheb_series(n, 0, l, x, a3)
    def dF1(x, a1): return cheb_series(n, 1, l, x, a1)
    def dF2(x, a2): return cheb_series(n, 1, l, x, a2)
    def dF3(x, a3): return cheb_series(n, 1, l, x, a3)
    def F1dot(x, a1dot): return cheb_series(n, 0, l, x, a1dot)
    def F2dot(x, a2dot): return cheb_series(n, 0, l, x, a2dot)
    def F3dot(x, a3dot): return cheb_series(n, 0, l, x, a3dot)

    def M1(x, b1): return cheb_series(n, 0, l, x, b1)
    def M2(x, b2): return cheb_series(n, 0, l, x, b2)
    def M3(x, b3): return cheb_series(n, 0, l, x, b3)
    def dM1(x, b1): return cheb_series(n, 1, l, x, b1)
    def dM2(x, b2): return cheb_series(n, 1, l, x, b2)
    def dM3(x, b3): return cheb_series(n, 1, l, x, b3)
    def M1dot(x, b1dot): return cheb_series(n, 0, l, x, b1dot)
    def M2dot(x, b2dot): return cheb_series(n, 0, l, x, b2dot)
    def M3dot(x, b3dot): return cheb_series(n, 0, l, x, b3dot)

    def V1(x, c1): return cheb_series(n, 0, l, x, c1)
    def V2(x, c2): return cheb_series(n, 0, l, x, c2)
    def V3(x, c3): return cheb_series(n, 0, l, x, c3)
    def dV1(x, c1): return cheb_series(n, 1, l, x, c1)
    def dV2(x, c2): return cheb_series(n, 1, l, x, c2)
    def dV3(x, c3): return cheb_series(n, 1, l, x, c3)
    def V1dot(x, c1dot): return cheb_series(n, 0, l, x, c1dot)
    def V2dot(x, c2dot): return cheb_series(n, 0, l, x, c2dot)
    def V3dot(x, c3dot): return cheb_series(n, 0, l, x, c3dot)

    def Omega1(x, d1): return cheb_series(n, 0, l, x, d1)
    def Omega2(x, d2): return cheb_series(n, 0, l, x, d2)
    def Omega3(x, d3): return cheb_series(n, 0, l, x, d3)
    def dOmega1(x, d1): return cheb_series(n, 1, l, x, d1)
    def dOmega2(x, d2): return cheb_series(n, 1, l, x, d2)
    def dOmega3(x, d3): return cheb_series(n, 1, l, x, d3)
    def Omega1dot(x, d1dot): return cheb_series(n, 0, l, x, d1dot)
    def Omega2dot(x, d2dot): return cheb_series(n, 0, l, x, d2dot)
    def Omega3dot(x, d3dot): return cheb_series(n, 0, l, x, d3dot)

    def g1(x, m1): return cheb_series(n, 0, l, x, m1)
    def g2(x, m2): return cheb_series(n, 0, l, x, m2)
    def g3(x, m3): return cheb_series(n, 0, l, x, m3)
    def dg1(x, m1): return cheb_series(n, 1, l, x, m1)
    def dg2(x, m2): return cheb_series(n, 1, l, x, m2)
    def dg3(x, m3): return cheb_series(n, 1, l, x, m3)
    def g1dot(x, m1dot): return cheb_series(n, 0, l, x, m1dot)
    def g2dot(x, m2dot): return cheb_series(n, 0, l, x, m2dot)
    def g3dot(x, m3dot): return cheb_series(n, 0, l, x, m3dot)


    # Storing 1, 2, 3 components of F, M, V, Omega in arrays
    F = lambda x, a1, a2, a3: np.array([F1(x, a1), F2(x, a2), F3(x, a3)])
    M = lambda x, b1, b2, b3: np.array([M1(x, b1), M2(x, b2), M3(x, b3)])
    V = lambda x, c1, c2, c3: np.array([V1(x, c1), V2(x, c2), V3(x, c3)])
    Omega = lambda x, d1, d2, d3: np.array([Omega1(x, d1), Omega2(x, d2), Omega3(x, d3)])
    g = lambda x, m1, m2, m3: np.array([g1(x, m1), g2(x, m2), g3(x, m3)])


    dF = lambda x, a1, a2, a3: np.array([dF1(x, a1), dF2(x, a2), dF3(x, a3)])
    dM = lambda x, b1, b2, b3: np.array([dM1(x, b1), dM2(x, b2), dM3(x, b3)])
    dV = lambda x, c1, c2, c3: np.array([dV1(x, c1), dV2(x, c2), dV3(x, c3)])
    dOmega = lambda x, d1, d2, d3: np.array([dOmega1(x, d1), dOmega2(x, d2), dOmega3(x, d3)])
    dg = lambda x, m1, m2, m3: np.array([dg1(x, m1), dg2(x, m2), dg3(x, m3)])

    Fdot = lambda x, a1dot, a2dot, a3dot: np.array([F1dot(x, a1dot), F2dot(x, a2dot), F3dot(x, a3dot)])
    Mdot = lambda x, b1dot, b2dot, b3dot: np.array([M1dot(x, b1dot), M2dot(x, b2dot), M3dot(x, b3dot)])
    Vdot = lambda x, c1dot, c2dot, c3dot: np.array([V1dot(x, c1dot), V2dot(x, c2dot), V3dot(x, c3dot)])
    Omegadot = lambda x, d1dot, d2dot, d3dot: np.array([Omega1dot(x, d1dot), Omega2dot(x, d2dot), Omega3dot(x, d3dot)])
    gdot = lambda x, m1dot, m2dot, m3dot: np.array([g1dot(x, m1dot), g2dot(x, m2dot), g3dot(x, m3dot)])


    # gamma and kappa calculated using:
    #                                    |gamma| = |Ka   Kb| |F|
    #                                    |kappa|   |Kb^T Kd| |M|

    gamma = lambda x, a1, a2, a3, b1, b2, b3: Ka @ F(x, a1, a2, a3) + Kb @ M(x, b1, b2, b3)
    kappa = lambda x, a1, a2, a3, b1, b2, b3: Kb.T @ F(x, a1, a2, a3) + Kd @ M(x, b1, b2, b3)

    gammadot = lambda x, a1dot, a2dot, a3dot, b1dot, b2dot, b3dot: Ka @ Fdot(x, a1dot, a2dot, a3dot) + Kb @ Mdot(x, b1dot, b2dot, b3dot)
    kappadot = lambda x, a1dot, a2dot, a3dot, b1dot, b2dot, b3dot: Kb.T @ Fdot(x, a1dot, a2dot, a3dot) + Kd @ Mdot(x, b1dot, b2dot, b3dot)

    Delta = np.eye(3) # Delta = 3x3 Identity Matrix
    xbar_tilde = np.array([[0, -xbar3, xbar2], [xbar3, 0, 0], [-xbar2, 0, 0]])
    k_tilde = np.array([[0, -k3, k2], [k3, 0, -k1], [-k2, k1, 0]])
    e1_tilde = np.array([[0.0, 0.0, 0.0], [0.0, 0.0, -1.0], [0.0, 1.0, 0.0]])

    # L and P calculated using:
    #                                    |L| = |mu*delta      -mu*xbar_tilde| |F|
    #                                    |P|   |mu*xbar_tilde        I      | |M|    

    L = lambda x, c1, c2, c3, d1, d2, d3: mu * Delta @ V(x, c1, c2, c3) - mu * xbar_tilde @ Omega(x, d1, d2, d3)
    P = lambda x, c1, c2, c3, d1, d2, d3: mu * xbar_tilde @ V(x, c1, c2, c3) + Inertia @ Omega(x, d1, d2, d3)

    Ldot = lambda x, c1dot, c2dot, c3dot, d1dot, d2dot, d3dot: mu * Delta @ Vdot(x, c1dot, c2dot, c3dot) - mu * xbar_tilde @ Omegadot(x, d1dot, d2dot, d3dot)
    Pdot = lambda x, c1dot, c2dot, c3dot, d1dot, d2dot, d3dot: mu * xbar_tilde @ Vdot(x, c1dot, c2dot, c3dot) + Inertia @ Omegadot(x, d1dot, d2dot, d3dot)


    # Tilde matrices = Antisymmetric 3x3 Matrices in the form:
    #               | 0    -Mat3  Mat2 |
    #  Mat_tilde =  | Mat3   0   -Mat1 |
    #               |-Mat2  Mat1    0  |

    kappa_tilde = lambda x, a1, a2, a3, b1, b2, b3: np.array([[0, -kappa(x, a1, a2, a3, b1, b2, b3)[2], kappa(x, a1, a2, a3, b1, b2, b3)[1]],
                                                           [kappa(x, a1, a2, a3, b1, b2, b3)[2], 0, -kappa(x, a1, a2, a3, b1, b2, b3)[0]],
                                                           [-kappa(x, a1, a2, a3, b1, b2, b3)[1], kappa(x, a1, a2, a3, b1, b2, b3)[0], 0]])

    gamma_tilde = lambda x, a1, a2, a3, b1, b2, b3: np.array([[0, -gamma(x, a1, a2, a3, b1, b2, b3)[2], gamma(x, a1, a2, a3, b1, b2, b3)[1]],
                                                           [gamma(x, a1, a2, a3, b1, b2, b3)[2], 0, -gamma(x, a1, a2, a3, b1, b2, b3)[0]],
                                                           [-gamma(x, a1, a2, a3, b1, b2, b3)[1], gamma(x, a1, a2, a3, b1, b2, b3)[0], 0]])

    V_tilde = lambda x, c1, c2, c3: np.array([[0, -V3(x, c3), V2(x, c2)], [V3(x, c3), 0, -V1(x, c1)], [-V2(x, c2), V1(x, c1), 0]])
    Omega_tilde = lambda x, d1, d2, d3: np.array([[0, -Omega3(x, d3), Omega2(x, d2)], [Omega3(x, d3), 0, -Omega1(x, d1)], [-Omega2(x, d2), Omega1(x, d1), 0]])


    # Calculating Residuals using Governing Equations = 0
    RES1 = lambda x, a1, a2, a3, b1, b2, b3, c1, c2, c3, d1, d2, d3, c1dot, c2dot, c3dot, d1dot, d2dot, d3dot: dF(x, a1, a2, a3) + ((kappa_tilde(x, a1, a2, a3, b1, b2, b3) + k_tilde) @ F(x, a1, a2, a3)) + fbar - Ldot(x, c1dot, c2dot, c3dot, d1dot, d2dot, d3dot) - (Omega_tilde(x, d1, d2, d3) @ L(x, c1, c2, c3, d1, d2, d3))
    RES2 = lambda x, a1, a2, a3, b1, b2, b3, d1, d2, d3, c1dot, c2dot, c3dot, d1dot, d2dot, d3dot: dM(x, b1, b2, b3) + ((kappa_tilde(x, a1, a2, a3, b1, b2, b3) + k_tilde) @ M(x, b1, b2, b3)) + ((e1_tilde + gamma_tilde(x, a1, a2, a3, b1, b2, b3)) @ F(x, a1, a2, a3)) + mbar - Pdot(x, c1dot, c2dot, c3dot, d1dot, d2dot, d3dot) - (Omega_tilde(x, d1, d2, d3) @ P(x, c1, c2, c3, d1, d2, d3)) - (V_tilde(x, c1, c2, c3) @ L(x, c1, c2, c3, d1, d2, d3))
    RES3 = lambda x, a1, a2, a3, b1, b2, b3, c1, c2, c3, d1, d2, d3, a1dot, a2dot, a3dot, b1dot, b2dot, b3dot: dV(x, c1, c2, c3) + (kappa_tilde(x, a1, a2, a3, b1, b2, b3) + k_tilde) @ V(x, c1, c2, c3) + (e1_tilde + gamma_tilde(x, a1, a2, a3, b1, b2, b3)) @ Omega(x, d1, d2, d3) - gammadot(x, a1dot, a2dot, a3dot, b1dot, b2dot, b3dot)
    RES4 = lambda x, a1, a2, a3, b1, b2, b3, d1, d2, d3, a1dot, a2dot, a3dot, b1dot, b2dot, b3dot: dOmega(x, d1, d2, d3) + (kappa_tilde(x, a1, a2, a3, b1, b2, b3) + k_tilde) @ Omega(x, d1, d2, d3) - kappadot(x, a1dot, a2dot, a3dot, b1dot, b2dot, b3dot)
    RES5 = lambda x, a1, a2, a3, b1, b2, b3, m1, m2, m3: dg(x, m1, m2, m3) + (kappa_tilde(x, a1, a2, a3, b1, b2, b3) + k_tilde) @ g(x, m1, m2, m3)
    RES6 = lambda x, d1, d2, d3, m1, m2, m3, m1dot, m2dot, m3dot: gdot(x, m1dot, m2dot, m3dot) + Omega_tilde(x, d1, d2, d3) @ g(x, m1, m2, m3)

    # Store Calculated Residuals in res Array
    for i in range(n):
        res[i] = RES1(x[i], a1, a2, a3, b1, b2, b3, c1, c2, c3, d1, d2, d3, c1dot, c2dot, c3dot, d1dot, d2dot, d3dot)[0]
        res[n + i] = RES1(x[i], a1, a2, a3, b1, b2, b3, c1, c2, c3, d1, d2, d3, c1dot, c2dot, c3dot, d1dot, d2dot, d3dot)[1]
        res[2*n + i] = RES1(x[i], a1, a2, a3, b1, b2, b3, c1, c2, c3, d1, d2, d3, c1dot, c2dot, c3dot, d1dot, d2dot, d3dot)[2]

        res[3*n + i] = RES2(x[i], a1, a2, a3, b1, b2, b3, d1, d2, d3, c1dot, c2dot, c3dot, d1dot, d2dot, d3dot)[0]
        res[4*n + i] = RES2(x[i], a1, a2, a3, b1, b2, b3, d1, d2, d3, c1dot, c2dot, c3dot, d1dot, d2dot, d3dot)[1]
        res[5*n + i] = RES2(x[i], a1, a2, a3, b1, b2, b3, d1, d2, d3, c1dot, c2dot, c3dot, d1dot, d2dot, d3dot)[2]

        res[6*n + i] = RES3(x[i], a1, a2, a3, b1, b2, b3, c1, c2, c3, d1, d2, d3, a1dot, a2dot, a3dot, b1dot, b2dot, b3dot)[0]
        res[7*n + i] = RES3(x[i], a1, a2, a3, b1, b2, b3, c1, c2, c3, d1, d2, d3, a1dot, a2dot, a3dot, b1dot, b2dot, b3dot)[1]
        res[8*n + i] = RES3(x[i], a1, a2, a3, b1, b2, b3, c1, c2, c3, d1, d2, d3, a1dot, a2dot, a3dot, b1dot, b2dot, b3dot)[2]

        res[9*n + i] = RES4(x[i], a1, a2, a3, b1, b2, b3, d1, d2, d3, a1dot, a2dot, a3dot, b1dot, b2dot, b3dot)[0]
        res[10*n + i] = RES4(x[i], a1, a2, a3, b1, b2, b3, d1, d2, d3, a1dot, a2dot, a3dot, b1dot, b2dot, b3dot)[1]
        res[11*n + i] = RES4(x[i], a1, a2, a3, b1, b2, b3, d1, d2, d3, a1dot, a2dot, a3dot, b1dot, b2dot, b3dot)[2]

        res[12*n + i] = RES5(x[i], a1, a2, a3, b1, b2, b3, m1, m2, m3)[0]
        res[13*n + i] = RES5(x[i], a1, a2, a3, b1, b2, b3, m1, m2, m3)[1]
        res[14*n + i] = RES5(x[i], a1, a2, a3, b1, b2, b3, m1, m2, m3)[2]

    # Boundary Conditions
    if BC == 1:  # Clamped-Free
        # F = 0 @ x = L
        res[15*n] = F1(l, a1) + ftip[0] + ftip_g[0]*g1(l,m1)
        res[15*n+1] = F2(l, a2) + ftip[1] + ftip_g[1]*g2(l,m2)
        res[15*n+2] = F3(l, a3) + ftip[2] + ftip_g[2]*g3(l,m3)

        # M = 0 @ x = L
        res[15*n+3] = M1(l, b1) + mtip[0]
        res[15*n+4] = M2(l, b2) + mtip[1]
        res[15*n+5] = M3(l, b3) + mtip[2]

        # V = 0 @ x = 0
        res[15*n+6] = V1(0, c1)
        res[15*n+7] = V2(0, c2)
        res[15*n+8] = V3(0, c3)

        # Omega = 0 @ x = 0
        res[15*n+9] = Omega1(0, d1) + Omega_ref[0]
        res[15*n+10] = Omega2(0, d2) + Omega_ref[1]
        res[15*n+11] = Omega3(0, d3) + Omega_ref[2]

        res[15*n+12] = g1(0, m1)
        res[15*n+13] = g2(0, m2)
        res[15*n+14] = g3(0, m3) + 1
    
    # -----------------------------
    # Extracting Displacements
    # -----------------------------
    nsections = 15
    dx = l / nsections
    Δ = np.eye(3)
    r_arr = np.zeros((3, nsections+1))
    u_arr = np.zeros((3, nsections+1))
    R_arr = np.zeros((3, nsections+1))
    
    # Initialise rotation matrices along the beam
    Chat_bi = np.zeros((3, 3, nsections+1))
    Chat_Bi = np.zeros((3, 3, nsections+1))
    Chat_bi[:, :, 0] = Δ
    Chat_Bi[:, :, 0] = Δ
    e1 = np.array([1.0, 0.0, 0.0])
    
    for i_section in range(nsections):
        x_temp1 = i_section * dx
        κ_tilde1 = kappa_tilde(x_temp1, a1, a2, a3, b1, b2, b3)
        γ1 = gamma(x_temp1, a1, a2, a3, b1, b2, b3)
        
        x_temp2 = (i_section + 1) * dx
        κ_tilde2 = kappa_tilde(x_temp2, a1, a2, a3, b1, b2, b3)
        γ2 = gamma(x_temp2, a1, a2, a3, b1, b2, b3)
        
        γ_bar = 0.5 * (γ1 + γ2)
        κ_bar_tilde = 0.5 * (κ_tilde1 + κ_tilde2)
        k_bar_tilde = 0.5 * (k_tilde + k_tilde)  # k_tilde is constant
        
        factor1 = np.linalg.inv(Δ/dx + 0.5 * k_bar_tilde)
        factor2 = (Δ/dx - 0.5 * k_bar_tilde)
        Chat_bi[:, :, i_section+1] = factor1 @ factor2 @ Chat_bi[:, :, i_section]
        Cbar_bi = 0.5 * (Chat_bi[:, :, i_section+1] + Chat_bi[:, :, i_section])
        Cbar_ib = Cbar_bi.T
        
        r_arr[:, i_section+1] = r_arr[:, i_section] + dx * (Cbar_ib @ e1)
        
        factor3 = np.linalg.inv(Δ/dx + 0.5 * (κ_bar_tilde + k_bar_tilde))
        factor4 = (Δ/dx - 0.5 * (κ_bar_tilde + k_bar_tilde))
        Chat_Bi[:, :, i_section+1] = factor3 @ factor4 @ Chat_Bi[:, :, i_section]
        Cbar_Bi = 0.5 * (Chat_Bi[:, :, i_section+1] + Chat_Bi[:, :, i_section])
        Cbar_iB = Cbar_Bi.T
        
        u_arr[:, i_section+1] = u_arr[:, i_section] + r_arr[:, i_section] - r_arr[:, i_section+1] \
                                 + dx * (Cbar_iB @ (γ_bar + e1))
        R_arr[:, i_section+1] = u_arr[:, i_section+1] + r_arr[:, i_section+1]
    
    # -----------------------------
    # Return the residual and displacement arrays
    # -----------------------------
    return res, u_arr, R_arr, r_arr
