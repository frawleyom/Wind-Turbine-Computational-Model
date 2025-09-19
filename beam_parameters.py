# Defining Parameters
from scipy.signal import chirp
import numpy as np

l = 1.0 # Length of Beam
lam = 1.0  # Lambda

k = np.array([0.0, 0.0, 0.0]) # Twist & Curvature Vector
A = np.array([[1768173.009, 576737.274, 0.0], [576737.274, 579373.238, 0.0], [0.0, 0.0, 243228.650]]) # Stiffness Matrix A
B = np.array([[796.523, -1437.350, 0.0], [339.418, -697.861, 0.0], [0.0, 0.0, -9.796]]) # Stiffness Matrix B
D = np.array([[4.341, -2.128, 0.0], [-2.128, 4.889, 0.0], [0.0, 0.0, 9.424]]) # Stiffness Matrix D

xbar = np.array([0.0, 0.0, 0.0]) # Distributed Load Vector

mu = 0.096 # Mass per Unit  - assuming laminate density of approx 1600 kg/m3

Delta = np.eye(3) # Delta = 3x3 Identity Matrix

i1 = 10**-4 
i2 = 2.9*10**-7
i3 = 8*10**-7
Inertia = np.array([[i2+i3, 0.0, 0.0], [0.0, i2, 0.0], [0.0, 0.0, i3]])

BC = 1  # Clamped-Free BC

fbar = np.array([0.0, 0.0, 0.0]) # Distributed Force Vector

mbar = np.array([0.0, 0.0, 0.0]) # Distributed Applied Moment Vector

rotational_velocity = 0.0
Omega_ref = np.array([0.0, 0.0, rotational_velocity]) # Constant Angular Velocity

ftip_g = np.array([0.0, 0.0, 0.0]) # Tip Load Vector

# Defining Tip Load (Time Dependant)
#def ftip(t):
    #return np.array([0.0, 0.0, (50*np.sin(20*t))])
    #return np.array([0.0, 0.0, 100 + 20*np.sin(2.1*t)])
    #return np.array([0.0, 0.0, (-(10**4)*(np.cos(Omega_ref[2]*t)-1))])

def ftip(t):
    """
    Returns the tip load vector at time t.
    
    The chirp signal sweeps linearly from f0 to f1 over a duration T.
    You can adjust T, f0, and f1 as needed.
    """
    # Duration of the chirp (e.g., total simulation duration, or a chosen value)
    T = 3  # seconds (adjust as needed)
    f0 = 0.5  # starting frequency in Hz
    f1 = 50.0  # ending frequency in Hz
    
    # Generate a chirp signal and add an offset
    load = 100 + 20 * chirp(t, f0=f0, f1=f1, t1=T, method='linear')
    return np.array([0.0, 0.0, load])

# Defining Tip Moment
mtip = np.array([0.0, 0.0, 0.0])



def get_beam_parameters_formatted_string():
    return (  
        f"Parameters=\n"  
        + f"\tBeamLength (l) : {l} (m)\n" 
        + f"\tMassPerUnitLength (mu) : {mu} (kg.m-1)\n"
        + f"\tMomentOfInertia (i1) : {i1:.2e} (kg.m)\n"
        + f"\tMomentOfInertia (i2) : {i2:.2e} (kg.m)\n"
        + f"\tMomentOfInertia (i3) : {i3:.2e} (kg.m)\n"
        + f"\tRotationalVelocity (omega_ref) :  {rotational_velocity} (rad.s-1)\n" )
