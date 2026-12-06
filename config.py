#!/usr/bin/env python3
"""
config.py
central configuration file for the wave height prediction project
"""

#data collection settings
BUOY_IDS = [
    '51001',
    '46026',
    '42020',
    '44025',
    '46001',
    '41010',
    '46050'
]

YEARS = ['2022', '2023', '2024']

#directory structure
RAW_DIR = "data/raw"
RAW_CSV_DIR = "data/raw_csv"
CLEAN_DIR = "data/cleaned"
IMPUTED_DIR = "data/imputed"
PROCESSED_DIR = "data/processed"
MODELS_DIR = "models"
RESULTS_DIR = "results"

#data file names
COMBINED_NAME = "cleaned_combined_all_stations.csv"
IMPUTED_FILE = "imputed_combined_all_stations.csv"
MISSING_CODES = ["MM", "99.00", "99.0", "999.0", "9999.0", "999", "9999"]

#column standardization mapping
RENAME_MAP = {
    "#YY": "year", "YY": "year", "YYYY": "year", "yy": "year",
    "MM": "month",
    "DD": "day", 
    "hh": "hour", "HH": "hour", "Hr": "hour",
    "mm": "minute",
    
    #wind measurements
    "WDIR": "wind_dir_deg",
    "WSPD": "wind_speed_mps",
    "GST": "gust_speed_mps",
    
    #wave measurements
    "WVHT": "wave_height_m",
    "DPD": "dom_wave_period_s",
    "APD": "avg_wave_period_s",
    "MWD": "wave_dir_deg",
    
    #atmospheric measurements
    "PRES": "pressure_hpa",
    "ATMP": "air_temp_c",
    "WTMP": "water_temp_c",
    "DEWP": "dewpoint_c",
    
    #other measurements
    "VIS": "visibility_nm",
    "TIDE": "tide_ft",
    "station": "station_id"
}

#feature engineering settings
WAVE_COL = "wave_height_m"
TARGET_HORIZON_H = 1
PROCESSED_FILE = "analysis_ready.csv"
ROLL_WINDOWS_H = [3, 6, 12, 24]
LAG_HOURS = [1, 3, 6, 12, 24]
EXTREME_PCTL = 0.99

#model training settings
TARGET_COL = f"{WAVE_COL}_t_plus_{TARGET_HORIZON_H}h"
TRAIN_YEARS = [2022, 2023]
TEST_YEAR = 2024
CV_FOLDS = 3
RANDOM_STATE = 42

#analysis settings
FIGURE_DPI = 300
FIGURE_FORMAT = 'png'

#computational Settings
N_JOBS = -1
MAX_SAMPLES_ANALYSIS = 50000

print("configuration loaded successfully")
print(f"configured for {len(BUOY_IDS)} stations, {len(YEARS)} years")