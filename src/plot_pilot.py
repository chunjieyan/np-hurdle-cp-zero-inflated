"""Standalone plotter (run with base anaconda python that has matplotlib)."""
import os
import pandas as pd
import sys
sys.path.insert(0, os.path.dirname(__file__))
from run_pilot import make_pilot_figure, OUT_DIR

df_overall = pd.read_csv(os.path.join(OUT_DIR, "pilot_overall.csv"))
df_strat = pd.read_csv(os.path.join(OUT_DIR, "pilot_stratified.csv"))
make_pilot_figure(df_strat, df_overall, os.path.join(OUT_DIR, "fig1_pilot_collapse.png"))
