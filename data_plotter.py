
from data import select_run_id, plot_run
import pandas as pd

from utilities import clear_terminal

db_filename = "__MODELLING.db"

clear_terminal()





run_id = select_run_id(db_filename)
if run_id != None:
    plot_run(db_filename, run_id)

