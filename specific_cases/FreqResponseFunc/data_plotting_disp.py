

import numpy as np
import matplotlib.pyplot as plt
from scipy.signal import chirp
from data import select_run_id, load_results_for_run
from utilities import clear_terminal

# Clear terminal
clear_terminal()

db_filename = "__MODELLING.db"

# Prompt the user to select a simulation run.
run_id = select_run_id(db_filename)
if run_id is not None:
    # Load simulation results.
    # Expected output: time, F1, F2, F3, M1, M2, M3, displacement_U1, displacement_U2, displacement_U3
    results = load_results_for_run(db_filename, run_id)
    t, _, _, _, _, _, _, U1, U2, U3 = results

    # Convert to NumPy arrays and filter for t >= 0.
    t = np.array(t)
    U3 = np.array(U3)  # using U3 as the tip displacement for FRF analysis
    mask = t >= 0
    t = t[mask]
    U3 = U3[mask]

    # --- Define the chirp function using SciPy ---
    # Set chirp parameters
    T = t[-1] - t[0]      # total duration of the chirp (s)
    f0 = 0.5              # starting frequency in Hz
    f1 = 50.0              # ending frequency in Hz
    
    # Define chirp load, same as defined in the beam_paramter
    F_chirp = 100 + 20 * chirp(t, f0=f0, f1=f1, t1=T, method='linear')
    
    # --- Compute the Frequency Response Function (FRF) ---
    dt = t[1] - t[0]
    N = len(t)
    freq = np.fft.rfftfreq(N, d=dt)
    
    # Compute FFT of the displacement and the chirp load
    FFT_disp = np.fft.rfft(U3)
    FFT_force = np.fft.rfft(F_chirp)
    
    # Avoid division by zero by adding a small constant
    eps = 1e-12
    FFT_force[np.abs(FFT_force) < eps] = eps
    
    FRF = FFT_disp / FFT_force

    # --- Plot Time Histories ---
    plt.figure(figsize=(10, 6))
    plt.subplot(2, 1, 1)
    plt.plot(t, U3, label="Tip Displacement (U3)")
    plt.plot(t, F_chirp, label="Chirp Force", linestyle="--")
    plt.xlabel("Time (s)")
    plt.ylabel("Amplitude")
    plt.title("Time History: Tip Displacement and Chirp Force")
    plt.legend()
    plt.grid(True)

    # --- Plot FRF Magnitude ---
    plt.subplot(2, 1, 2)
    plt.plot(freq, np.abs(FRF), label="FRF Magnitude")
    plt.xlabel("Frequency (Hz)")
    plt.ylabel("Magnitude (m/N)")
    plt.title("Frequency Response Function (Magnitude)")
    plt.legend()
    plt.grid(True)
    
    plt.tight_layout()
    plt.show()

    # ---  Plot FRF Phase ---
    plt.figure(figsize=(10, 4))
    plt.plot(freq, np.angle(FRF, deg=True), label="FRF Phase")
    plt.xlabel("Frequency (Hz)")
    plt.ylabel("Phase (degrees)")
    plt.title("Frequency Response Function (Phase)")
    plt.legend()
    plt.grid(True)
    plt.show()

else:
    print("No run selected.")
