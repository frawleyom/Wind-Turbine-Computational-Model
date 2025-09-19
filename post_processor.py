import numpy as np

from beam_parameters import *
from chebyshev import *


def Sol(x, q, n, nsteps):
    result = post_process(x, q, n, nsteps, l)  # Compute once
    return {
        "F1": result[0], "F2": result[1], "F3": result[2],
        "M1": result[3], "M2": result[4], "M3": result[5],
        "V1": result[6], "V2": result[7], "V3": result[8],
        "Omega1": result[9], "Omega2": result[10], "Omega3": result[11],
        "g1": result[12], "g2": result[13], "g3": result[14]
    }


def post_process(x, coefficients, n, nsteps, l):
    """Uses the Calculated Chebyshev coefficients to obtain physical values."""
    F1 = np.zeros(nsteps + 1)
    F2 = np.zeros(nsteps + 1)
    F3 = np.zeros(nsteps + 1)
    M1 = np.zeros(nsteps + 1)
    M2 = np.zeros(nsteps + 1)
    M3 = np.zeros(nsteps + 1)
    V1 = np.zeros(nsteps + 1)
    V2 = np.zeros(nsteps + 1)
    V3 = np.zeros(nsteps + 1)
    Omega1 = np.zeros(nsteps + 1)
    Omega2 = np.zeros(nsteps + 1)
    Omega3 = np.zeros(nsteps + 1)
    g1 = np.zeros(nsteps + 1)
    g2 = np.zeros(nsteps + 1)
    g3 = np.zeros(nsteps + 1)

    Chebpoly = np.ones(n+1)
    
    for i in range(n + 1):
        Chebpoly[i] = chebyshev_t(i, l, x)


    for i in range(nsteps + 1):
        a1 = coefficients[i, 0:n+1]
        a2 = coefficients[i, 1*(n+1):2*(n+1)]
        a3 = coefficients[i, 2*(n+1):3*(n+1)]
        b1 = coefficients[i, 3*(n+1):4*(n+1)]
        b2 = coefficients[i, 4*(n+1):5*(n+1)]
        b3 = coefficients[i, 5*(n+1):6*(n+1)]
        c1 = coefficients[i, 6*(n+1):7*(n+1)]
        c2 = coefficients[i, 7*(n+1):8*(n+1)]
        c3 = coefficients[i, 8*(n+1):9*(n+1)]
        d1 = coefficients[i, 9*(n+1):10*(n+1)]
        d2 = coefficients[i, 10*(n+1):11*(n+1)]
        d3 = coefficients[i, 11*(n+1):12*(n+1)]
        m1 = coefficients[i, 12*(n+1):13*(n+1)]
        m2 = coefficients[i, 13*(n+1):14*(n+1)]
        m3 = coefficients[i, 14*(n+1):15*(n+1)]

        F1_step = 0
        F2_step = 0
        F3_step = 0
        M1_step = 0
        M2_step = 0
        M3_step = 0
        V1_step = 0
        V2_step = 0
        V3_step = 0
        Omega1_step = 0
        Omega2_step = 0
        Omega3_step = 0
        g1_step = 0
        g2_step = 0
        g3_step = 0

        for j in range(n + 1):
            F1_step += a1[j]*Chebpoly[j]
            F2_step += a2[j]*Chebpoly[j]
            F3_step += a3[j]*Chebpoly[j]
            M1_step += b1[j]*Chebpoly[j]
            M2_step += b2[j]*Chebpoly[j]
            M3_step += b3[j]*Chebpoly[j]
            V1_step += c1[j]*Chebpoly[j]
            V2_step += c2[j]*Chebpoly[j]
            V3_step += c3[j]*Chebpoly[j]
            Omega1_step += d1[j]*Chebpoly[j]
            Omega2_step += d2[j]*Chebpoly[j]
            Omega3_step += d3[j]*Chebpoly[j]
            g1_step += m1[j]*Chebpoly[j]
            g2_step += m2[j]*Chebpoly[j]
            g3_step += m3[j]*Chebpoly[j]

        F1[i] = F1_step
        F2[i] = -F2_step
        F3[i] = -F3_step
        M1[i] = M1_step
        M2[i] = -M2_step
        M3[i] = M3_step
        V1[i] = V1_step
        V2[i] = V2_step
        V3[i] = V3_step
        Omega1[i] = Omega1_step
        Omega2[i] = Omega2_step
        Omega3[i] = Omega3_step
        g1[i] = g1_step
        g2[i] = g2_step
        g3[i] = g3_step

    return F1, F2, F3, M1, M2, M3, V1, V2, V3, Omega1, Omega2, Omega3, g1, g2, g3
