# Development of a Computational Tool for Dynamic Structural Analysis of Wind Turbine Blades

This repository contains the source code developed for my Master's thesis:  
**"Development of a Computational Tool for Dynamic Structural Analysis of Wind Turbine Blades"**.  

The code implements:
- **Generalised-α method** for time integration  
- **Chebyshev collocation** for spatial discretisation  
- **GEBT-based governing equations** for 1D beam structural modelling  
- Post-processing scripts for data analysis and plotting  

---

## 📂 Repository Structure

```
thesis_code/
│── main.py                   # Entry point to run simulations
│── governing_equation.py      # Governing equations of motion
│── chebyshev.py               # Chebyshev collocation method
│── beam_parameters.py         # Beam material & geometric properties
│── runtime_parameters.py      # Runtime parameters (time step, load settings, etc.)
│── data.py                    # Data handling utilities
│── data_plotter.py            # Post-processing: plotting and visualization
│── post_processor.py           # Post-processing routines
│── utilities.py               # Helper functions
│
├── specific_cases/            # Example input files for case studies
│   └── FreqResponseFunc       # For modelling frequency response for vibration analysis
│   └── NREL_5MW_RWT           # Structural analysis of NREL 5MW Reference Wind Turbine Blades
│
├── database/                  # SQL database for results data management
│   └── __MODELLING_database_creation_script.sql
│   └── __MODELLING.db
│
├── README.md                  # Project documentation
└── requirements.txt           # Python dependencies
```

---

## ▶️ Usage

Run the main simulation:

```bash
python main.py
```

- **Inputs**:  
  Simulation parameters are defined in:
  - `beam_parameters.py` → material & geometric properties  
  - `runtime_parameters.py` → runtime setup (time step, load frequency, etc.)  
  - `specific_cases/` → optional case-specific inputs  

- **Outputs**:  
  Simulation results (time histories, modal responses, etc.) are written to output files and can be plotted with:
  ```bash
  python data_plotter.py
  ```

---

## 📊 Example Workflow

1. Define beam and runtime parameters in `beam_parameters.py` and `runtime_parameters.py`.  
2. (Optional) Add a case file in `specific_cases/`.  
3. Run `main.py` to compute the nonlinear response.  
4. Use `post_processor.py` or `data_plotter.py` to visualise results.  

---

## 🧰 Dependencies

All dependencies are listed in `requirements.txt`. Typical packages include:

- `numpy`  
- `scipy`  
- `matplotlib`  
- `sympy`  
- `pandas`

---

## 📖 License

This code is provided as part of academic research.  
Feel free to use and adapt with proper attribution.  

---

## ✍️ Author

Oran Frawley  
MEng in Mechanical Engineering  
University of Galway, 2025  
