import numpy as np
import scipy.linalg as la
import time  
import logging
from scipy.optimize import fsolve
from itertools import product
import pandas as pd  

from beam_parameters import *
from runtime_parameters import initialize_q_parameters, initialize_t_parameters
from governing_equation import gov_eq
from post_processor import Sol
from chebyshev import *
from data import *
from utilities import clear_terminal

# Create a logger 
logging.basicConfig(filename='log_file', level=logging.INFO, format='%(asctime)s - %(message)s')

# ######################################  Define parameters - BEGIN
#
# Time parameters
t0 = 0       # Start time
tend = 3     # End Time
dt = 0.01    # Time Step
nsteps, t = initialize_t_parameters(t0, tend, dt)

# Parameter ranges for the simulation
n_values = [15]
alpha_m_values = [0.8]
alpha_f_values = [0.92]

# Number of beam sections for post-processing displacements
nsections = 15

# ######################################  Define parameters - END

clear_terminal()
print("WindTurbineModelling - BEGIN")
logging.info("WindTurbineModelling - BEGIN")
simulation_start_time = time.time()

# Generate all parameter combinations
parameter_combinations = list(product(n_values, alpha_m_values, alpha_f_values))
number_of_runs = len(parameter_combinations)
print(f"Number of runs: {number_of_runs}")

# Preallocate storage for post-processing across all time steps.
u_all_global = {}
R_all_global = {}
r_all_global = {}

run_number = 0 
for n, alpha_m, alpha_f in parameter_combinations:
    q0, qdot0, q, qdot = initialize_q_parameters(n, nsteps)

    # Calculate gamma based on the generalized alpha parameters
    gamma = 0.5 + alpha_f - alpha_m

    run_number += 1
    print(f"\nRun[{run_number} of {number_of_runs}] n={n}, alpha_m={alpha_m:.1f}, alpha_f={alpha_f:.1f}, gamma={gamma:.2f}, steps={nsteps}")
    run_start_time = time.time()
    
    # Print header for time stepping progress
    print()
    print(f"{'Step':<10}{'Duration (s)':<15}{'Max |qdot|':<15}{'Diff |qdot|':<15} {'ftip'}")
    print("=" * 105)

    # Preallocate arrays to store u, R, and r for this run
    u_all = np.zeros((nsteps+1, 3, nsections+1))
    R_all = np.zeros((nsteps+1, 3, nsections+1))
    r_all = np.zeros((nsteps+1, 3, nsections+1))
    
    for i in range(nsteps):
        logging.info(f"***** {i} of {nsteps} *****")
        step_start_time = time.time()
    
        qdot_old = qdot[i, :]
        q_old = q[i, :]
        t_old = t[i]
    
        def ftemp(qdot_new):
            qdot_temp = qdot_old + alpha_m * (qdot_new - qdot_old)
            q_temp = q_old + alpha_f * dt * ((1 - gamma) * qdot_old + gamma * qdot_new)
            t_temp = t_old + alpha_f * dt
    
            # Only res is used for fsolve; gov_eq returns (res, u, R, r)
            return gov_eq(q_temp, qdot_temp, t_temp, n, l, A, B, D, mu, xbar,
                          Inertia, k, fbar, mbar, ftip(t_temp), ftip_g,
                          mtip, BC, Omega_ref)[0]
    
        function_start_time = time.time()
        qdot_new, infodict, ier, msg = fsolve(ftemp, qdot_old, xtol=1e-06, full_output=True)
        function_end_time = time.time()
    
        function_duration_ms = (function_end_time - function_start_time) * 1000
        logging.info(f"[{i}] function duration: fsolve {function_duration_ms}")
    
        # Check convergence
        logging.info(f"[{i}] fsolve convergence status: {msg}")
        if ier != 1:
            logging.warning(f"fsolve did not converge. Iteration {i} with qdot_new: {qdot_new}")
            continue
    
        # Evaluate the residual and get the additional outputs (u, R, r)
        res, u, R, r = gov_eq(q_old + alpha_f * dt * ((1 - gamma) * qdot_old + gamma * qdot_new),
                                qdot_new, t_old + alpha_f * dt, n, l, A, B, D, mu, xbar,
                                Inertia, k, fbar, mbar, ftip(t_old + alpha_f * dt), ftip_g,
                                mtip, BC, Omega_ref)
    
        residual_norm = np.linalg.norm(res)
        logging.info(f"[{i}] Residual norm for qdot_new: {residual_norm:.10f}")
        diff = np.linalg.norm(qdot_new - qdot_old)
        logging.info(f"[{i}] qdot_new change from qdot_old: {diff:.6f}")
    
        # Update the state vector q
        q_new = q_old + dt * ((1 - gamma) * qdot_old + gamma * qdot_new)
        q[i + 1, :] = q_new
    
        # Record step duration and print progress information
        step_end_time = time.time()
        step_duration_s = (step_end_time - step_start_time)
        this_ftip = ftip(t_old + alpha_f * dt)
        print(f"{i:<10}{step_duration_s:<15.1f}{int(np.max(np.abs(qdot_new))):<15}{int(np.max(np.abs(diff))):<15} "
              f"[{this_ftip[0]:<15.5f} {this_ftip[1]:<15.5f} {this_ftip[2]:<15.5f}]")
    
        logging.info(f"[{i}] Step duration: {step_duration_s}")
        logging.info(f"[{i}] abs(qdot_new): {int(np.max(np.abs(qdot_new)))}")
        logging.info(f"[{i}] max(abs(diff): {int(np.max(np.abs(diff)))}")
        logging.info(f"[{i}] ftip: {this_ftip}")
    
        # Store post-processing outputs for this time step.
        u_all[i + 1, :, :] = u
        R_all[i + 1, :, :] = R
        r_all[i + 1, :, :] = r
    
    # End of time-stepping for current parameter combination.
    
    run_end_time = time.time()
    run_duration_minutes = (run_end_time - run_start_time) / 60
    print(f"Run duration (mins): {run_duration_minutes:<15.1f}")
    logging.info(f"Run duration (mins): {run_duration_minutes:<15.1f}")
    
    # -------------------------------
    # Extract forces and moments using the post_processor Sol function.
    F1_func = lambda x: Sol(x, q, n, nsteps)["F1"]
    F2_func = lambda x: Sol(x, q, n, nsteps)["F2"]
    F3_func = lambda x: Sol(x, q, n, nsteps)["F3"]
    M1_func = lambda x: Sol(x, q, n, nsteps)["M1"]
    M2_func = lambda x: Sol(x, q, n, nsteps)["M2"]
    M3_func = lambda x: Sol(x, q, n, nsteps)["M3"]

    x_values = np.linspace(0.0, l, n+1)
    
    F1_values = np.zeros((nsteps+1, len(x_values)))
    F2_values = np.zeros((nsteps+1, len(x_values)))
    F3_values = np.zeros((nsteps+1, len(x_values)))
    M1_values = np.zeros((nsteps+1, len(x_values)))
    M2_values = np.zeros((nsteps+1, len(x_values)))
    M3_values = np.zeros((nsteps+1, len(x_values)))
    
    for i in range(len(x_values)):
        F1_values[:, i] = F1_func(x_values[i])
        F2_values[:, i] = F2_func(x_values[i])
        F3_values[:, i] = F3_func(x_values[i])
        M1_values[:, i] = M1_func(x_values[i])
        M2_values[:, i] = M2_func(x_values[i])
        M3_values[:, i] = M3_func(x_values[i])
    
    # Extract beam tip displacements from u_all.
    tip_disp_x = u_all[:, 0, -1].reshape(-1, 1)  # reshape to 2D array with one column
    tip_disp_y = u_all[:, 1, -1].reshape(-1, 1)
    tip_disp_z = u_all[:, 2, -1].reshape(-1, 1)
    
    # Save all simulation results (forces, moments, and displacements) in the database.
    logging.info("Database - BEGIN") 
    db_filename = "__MODELLING.db"
    config_id = insert_config(db_filename, l, mu, i1, i2, i3, rotational_velocity, n, alpha_m, alpha_f, gamma, t0, tend, dt, nsteps)
    run_id = insert_run(db_filename, config_id, run_duration_minutes)
    save_simulation_results(db_filename, run_id, t, F1_values, F2_values, F3_values,
                            M1_values, M2_values, M3_values,
                            tip_disp_x, tip_disp_y, tip_disp_z)
    logging.info("Database - END") 

    # -------------------------------
    # Save the post-processed displacement data for this run in global dictionaries.
    run_key = f"run_{run_number}"
    u_all_global[run_key] = u_all
    R_all_global[run_key] = R_all
    r_all_global[run_key] = r_all

logging.info("*** WindTurbineModelling - END ***\n")
print("WindTurbineModelling - END")


