import sqlite3
import numpy as np
import matplotlib.pyplot as plt

def insert_config(db_filename, l, mu, i1, i2, i3, rotational_velocity, n, alpha_m, alpha_f, gamma, t0, tend, dt, nsteps):
    conn = sqlite3.connect(db_filename)
    cursor = conn.cursor()

    # Check if this configuration already exists
    cursor.execute("""
        SELECT config_id FROM simulation_config WHERE 
            beam_length = ? AND mass_per_unit_length = ? AND 
            moment_of_inertia_i1 = ? AND moment_of_inertia_i2 = ? AND moment_of_inertia_i3 = ? AND 
            rotational_velocity = ? AND chebyshev_polynomials = ? AND 
            alpha_m = ? AND alpha_f = ? AND gamma = ? AND 
            start_time = ? AND end_time = ? AND time_step = ? AND num_steps = ?
    """, (l, mu, i1, i2, i3, rotational_velocity, n, alpha_m, alpha_f, gamma, t0, tend, dt, nsteps))

    existing_config = cursor.fetchone()

    if existing_config:
        config_id = existing_config[0]  # Return the existing config_id
        conn.close()
        return config_id

    # Insert new configuration if not found
    cursor.execute("""
        INSERT INTO simulation_config (
            beam_length, mass_per_unit_length, moment_of_inertia_i1, moment_of_inertia_i2, moment_of_inertia_i3,
            rotational_velocity, chebyshev_polynomials, alpha_m, alpha_f, gamma, start_time, end_time, time_step, num_steps
        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
    """, (l, mu, i1, i2, i3, rotational_velocity, n, alpha_m, alpha_f, gamma, t0, tend, dt, nsteps))

    conn.commit()
    config_id = cursor.lastrowid  # Get the newly inserted config ID
    conn.close()

    return config_id


def get_config(db_filename, config_id):    
    conn = sqlite3.connect(db_filename)
    cursor = conn.cursor()

    cursor.execute("""
        SELECT * FROM simulation_config WHERE config_id = ?
    """, (config_id,))

    config = cursor.fetchone()
    conn.close()

    return config  # Returns a tuple with all parameter values


def insert_run(db_filename, config_id, duration):
    conn = sqlite3.connect(db_filename)
    cursor = conn.cursor()

    cursor.execute("""
        INSERT INTO simulation_runs (config_id, run_duration_minutes)
        VALUES (?,?)
    """, (config_id, duration))

    conn.commit()
    run_id = cursor.lastrowid  # Get the newly inserted run ID
    conn.close()

    return run_id


def save_simulation_results(db_filename, run_id, t_values, F1_values, F2_values, F3_values,
                            M1_values, M2_values, M3_values, U1_values, U2_values, U3_values):
    """
    Saves forces, moments, and displacements together into the simulation_results table.
    This function assumes the input arrays are 2D (rows: time steps) and extracts the first column
    from each force, moment, or displacement field.
    """
    conn = sqlite3.connect(db_filename)
    cursor = conn.cursor()

    # Combine data row by row (using the first column of each 2D array)
    data = zip(t_values,
               F1_values[:, 0], F2_values[:, 0], F3_values[:, 0],
               M1_values[:, 0], M2_values[:, 0], M3_values[:, 0],
               U1_values[:, 0], U2_values[:, 0], U3_values[:, 0])

    for row in data:
        cursor.execute("""
            INSERT INTO simulation_results (
                run_id, time, axial_force_F1, shear_force_F2, shear_force_F3,
                torque_moment_M1, bending_moment_M2, bending_moment_M3,
                displacement_U1, displacement_U2, displacement_U3
            ) 
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        """, (run_id, *row))

    conn.commit()
    conn.close()


def load_results_for_run(db_name, run_id):
    conn = sqlite3.connect(db_name)
    cursor = conn.cursor()

    # Fetch simulation data for the given run_id, including displacements.
    cursor.execute("""
        SELECT time, axial_force_F1, shear_force_F2, shear_force_F3,
               torque_moment_M1, bending_moment_M2, bending_moment_M3,
               displacement_U1, displacement_U2, displacement_U3
        FROM simulation_results
        WHERE run_id = ?
        ORDER BY time ASC
    """, (run_id,))
    
    rows = cursor.fetchall()
    conn.close()

    # If no data found, return empty arrays for all quantities.
    if not rows:
        return tuple(np.array([]) for _ in range(10))

    # Convert list of tuples into a NumPy array.
    data = np.array(rows, dtype=np.float64)
    t_values = data[:, 0]  # Time
    F1_values = data[:, 1]
    F2_values = data[:, 2]
    F3_values = data[:, 3]
    M1_values = data[:, 4]
    M2_values = data[:, 5]
    M3_values = data[:, 6]
    U1_values = data[:, 7]
    U2_values = data[:, 8]
    U3_values = data[:, 9]

    return t_values, F1_values, F2_values, F3_values, M1_values, M2_values, M3_values, U1_values, U2_values, U3_values


def plot_run(db_filename, run_id):
    """
    Plots simulation results from the database file and overlays experimental data.
    Also plots the displacement data in a separate figure.
    
    Parameters:
      - db_filename: str, path to the simulation database file.
      - run_id: identifier for the simulation run.
      - exp_df: pandas DataFrame containing the experimental data.
      - exp_data: dict mapping keys (e.g., 'F1', 'M1') to tuples of (time_column, value_column)
        in the experimental DataFrame.
    """
    # Load simulation results including displacements.
    results = load_results_for_run(db_filename, run_id)
    (t_db, F1_db, F2_db, F3_db,
     M1_db, M2_db, M3_db,
     U1_db, U2_db, U3_db) = results

    # Ensure arrays are numpy arrays and filter for t >= 0.
    t_db = np.array(t_db)
    F1_db = np.array(F1_db)
    F2_db = np.array(F2_db)
    F3_db = np.array(F3_db)
    M1_db = np.array(M1_db)
    M2_db = np.array(M2_db)
    M3_db = np.array(M3_db)
    U1_db = np.array(U1_db)
    U2_db = np.array(U2_db)
    U3_db = np.array(U3_db)

    mask = t_db >= 0
    t_db, F1_db, F2_db, F3_db = t_db[mask], F1_db[mask], F2_db[mask], F3_db[mask]
    M1_db, M2_db, M3_db = M1_db[mask], M2_db[mask], M3_db[mask]
    U1_db, U2_db, U3_db = U1_db[mask], U2_db[mask], U3_db[mask]

    # Plot forces and moments (6 subplots).
    plt.figure(figsize=(12, 8))

    plt.subplot(2, 3, 1)
    plt.plot(t_db, F1_db, label="Simulated F1", linewidth=2)
    plt.xlabel("Time")
    plt.ylabel("F1")
    plt.legend()

    plt.subplot(2, 3, 2)
    plt.plot(t_db, F2_db, label="Simulated F2", linewidth=2)
    plt.xlabel("Time")
    plt.ylabel("F2")
    plt.legend()

    plt.subplot(2, 3, 3)
    plt.plot(t_db, F3_db, label="Simulated F3", linewidth=2)
    plt.xlabel("Time")
    plt.ylabel("F3")
    plt.legend()

    plt.subplot(2, 3, 4)
    plt.plot(t_db, M1_db, label="Simulated M1", linewidth=2)
    plt.xlabel("Time")
    plt.ylabel("M1")
    plt.legend()

    plt.subplot(2, 3, 5)
    plt.plot(t_db, M2_db, label="Simulated M2", linewidth=2)
    plt.xlabel("Time")
    plt.ylabel("M2")
    plt.legend()

    plt.subplot(2, 3, 6)
    plt.plot(t_db, M3_db, label="Simulated M3", linewidth=2)
    plt.xlabel("Time")
    plt.ylabel("M3")
    plt.legend()

    plt.tight_layout()
    plt.show()

    # Plot displacements in a separate figure.
    plt.figure(figsize=(10, 4))
    plt.subplot(1, 3, 1)
    plt.plot(t_db, U1_db, label="Displacement U1", linewidth=2)
    plt.xlabel("Time")
    plt.ylabel("U1")
    plt.legend()

    plt.subplot(1, 3, 2)
    plt.plot(t_db, U2_db, label="Displacement U2", linewidth=2)
    plt.xlabel("Time")
    plt.ylabel("U2")
    plt.legend()

    plt.subplot(1, 3, 3)
    plt.plot(t_db, U3_db, label="Displacement U3", linewidth=2)
    plt.xlabel("Time")
    plt.ylabel("U3")
    plt.legend()

    plt.tight_layout()
    plt.show()


def select_run_id(db_filename):
    """
    Fetch available simulation runs along with their full configurations and allow the user to select a run_id.

    Parameters:
      db_filename (str): Path to the SQLite database.

    Returns:
      int: The selected run_id, or None if no valid selection was made.
    """
    conn = sqlite3.connect(db_filename)
    cursor = conn.cursor()

    cursor.execute("""
        SELECT sr.run_id, sr.timestamp, sc.config_id, 
               sc.beam_length, sc.mass_per_unit_length, 
               sc.moment_of_inertia_i1, sc.moment_of_inertia_i2, sc.moment_of_inertia_i3, 
               sc.rotational_velocity, sc.chebyshev_polynomials, 
               sc.alpha_m, sc.alpha_f, sc.gamma, 
               sc.start_time, sc.end_time, sc.time_step, sc.num_steps
        FROM simulation_runs sr
        JOIN simulation_config sc ON sr.config_id = sc.config_id
        ORDER BY sr.timestamp DESC
    """)
    
    runs = cursor.fetchall()
    conn.close()

    if not runs:
        print("No simulation runs found in the database.")
        return None

    # Display available runs.
    print("\nAvailable Simulation Runs:")
    print("=" * 170)
    print(f"{'Index':<5} {'Run ID':<8} {'Beam Length':<12} {'Mass/Length':<12} {'I1':<10} {'I2':<10} {'I3':<10} "
          f"{'RotVel':<10} {'Cheby':<8} {'α_m':<6} {'α_f':<6} {'γ':<6} {'t0':<8} {'tend':<8} {'dt':<8} {'Steps':<8} {'Timestamp'}")
    print("=" * 170)

    for index, row in enumerate(runs):
        (run_id, timestamp, config_id, beam_length, mass_per_unit_length, i1, i2, i3, rot_vel, cheby, 
         alpha_m, alpha_f, gamma, t0, tend, dt, nsteps) = row[:17]
        print(f"{index:<5} {run_id:<8} {beam_length:<12.2f} {mass_per_unit_length:<12.2f} {i1:<10.2e} {i2:<10.2e} {i3:<10.2e} "
              f"{rot_vel:<10.2f} {cheby:<8} {alpha_m:<6.2f} {alpha_f:<6.2f} {gamma:<6.2f} {t0:<8.2f} {tend:<8.2f} {dt:<8.4f} {nsteps:<8} {timestamp}")
    print("=" * 170)

    # Prompt user to select a run.
    while True:
        try:
            choice = input("\nEnter the index of the run to select (or 'q' to cancel): ").strip()
            if choice.lower() == 'q':
                return None

            choice = int(choice)
            if 0 <= choice < len(runs):
                return runs[choice][0]  # Return the selected run_id

            print("Invalid selection. Please enter a valid index.")

        except ValueError:
            print("Invalid input. Please enter a number.")

