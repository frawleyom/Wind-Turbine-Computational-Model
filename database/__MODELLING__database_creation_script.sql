CREATE TABLE simulation_config (
    config_id INTEGER PRIMARY KEY AUTOINCREMENT,
    beam_length REAL NOT NULL, 
    mass_per_unit_length REAL NOT NULL,
    moment_of_inertia_i1 REAL NOT NULL,
    moment_of_in_unit_length REAL NOT NULL,
    moment_of_inertia_i2 REAL NOT NULL,
    moment_of_inertia_i3 REAL NOT NULL,
    rotational_velocity REAL NOT NULL,
    chebyshev_polynomials INTEGER NOT NULL,
    alpha_m REAL NOT NULL,
    alpha_f REAL NOT NULL,
    gamma REAL NOT NULL,
    start_time REAL NOT NULL,
    end_time REAL NOT NULL,
    time_step REAL NOT NULL,
    num_steps INTEGER NOT NULL,
    created_at DATETIME DEFAULT CURRENT_TIMESTAMP
);

-- Table to store individual simulation runs
CREATE TABLE simulation_runs (
    run_id INTEGER PRIMARY KEY AUTOINCREMENT,
    config_id INTEGER NOT NULL,
    timestamp DATETIME DEFAULT CURRENT_TIMESTAMP,
    FOREIGN KEY (config_id) REFERENCES simulation_config(config_id)
);

-- Table to store simulation results linked to a specific run,
-- now with additional columns for displacements.
CREATE TABLE simulation_results (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    run_id INTEGER NOT NULL,
    time REAL NOT NULL,
    axial_force_F1 REAL NOT NULL,
    shear_force_F2 REAL NOT NULL,
    shear_force_F3 REAL NOT NULL,
    torque_moment_M1 REAL NOT NULL,
    bending_moment_M2 REAL NOT NULL,
    bending_moment_M3 REAL NOT NULL,
    displacement_U1 REAL NOT NULL,
    displacement_U2 REAL NOT NULL,
    displacement_U3 REAL NOT NULL,
    FOREIGN KEY (run_id) REFERENCES simulation_runs(run_id)
);




Available Simulation Runs:
==========================================================================================================================================================================
Index Run ID   Beam Length  Mass/Length  I1         I2         I3         RotVel     Cheby    α_m    α_f    γ      t0       tend     dt       Steps    Timestamp
==================================================================================================================================
0     3        1.00         0.20         1.00e-04   1.00e-06   1.00e-04   70.00      6        0.80   0.80   0.50   -0.20    1.00     0.0100   120      2025-02-04 20:43:41
==========================================================================================================================================================================