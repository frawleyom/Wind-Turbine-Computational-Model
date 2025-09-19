import numpy as np

#
# #
def initialize_q_parameters(n, nsteps):    
    q0 = np.zeros(15*(n+1))
    qdot0 = np.zeros(15*(n+1))
    q0[0] = 0
    q0[11 * (n + 1):12 * (n + 1)] = 0.0
    q = np.zeros((nsteps + 1, len(q0)))
    qdot = np.zeros((nsteps + 1, len(q0)))
    q[0, :] = q0

    return q0, qdot0, q, qdot


#
# #
def initialize_t_parameters(t0, tend, dt):    
    nsteps = int((tend - t0) / dt)
    t = np.linspace(t0, tend, nsteps + 1)
    return nsteps, t
