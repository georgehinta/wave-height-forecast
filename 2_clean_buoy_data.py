#!/usr/bin/env python3

"""
2_clean_buoy_data.py
clean and standardize NDBC stdmet CSV files
"""

import os
import re
import pandas as pd
from glob import glob
from typing import List, Optional

#default config
RAW_CSV_DIR = "data/raw_csv"
CLEAN_DIR = "data/cleaned"
COMBINED_NAME = "cleaned_combined_all_stations.csv"

#standard missing value codes for NOAA data
MISSING_CODES = ["MM", "99.00", "99.0", "999.0", "9999.0"]

#column standardization mapping
RENAME_MAP = {
    "#YY": "year", "YY": "year", "YYYY": "year", "yy": "year",
    "MM": "month",
    "DD": "day",
    "hh": "hour", "HH": "hour", "Hr": "hour",
    "mm": "minute",

    "WDIR": "wind_dir_deg",
    "WSPD": "wind_speed_mps",
    "GST": "gust_speed_mps",
    "WVHT": "wave_height_m",
    "DPD": "dom_wave_period_s",
    "APD": "avg_wave_period_s",
    "MWD": "wave_dir_deg",

    "PRES": "pressure_hpa",
    "ATMP": "air_temp_c",
    "WTMP": "water_temp_c",
    "DEWP": "dewpoint_c",
    "VIS": "visibility_nm",
    "TIDE": "tide_ft",
    "station": "station_id"
}

#load config if available
try:
    import config
    RAW_CSV_DIR = getattr(config, "RAW_CSV_DIR", RAW_CSV_DIR)
    CLEAN_DIR = getattr(config, "CLEAN_DIR", CLEAN_DIR)
    COMBINED_NAME = getattr(config, "COMBINED_NAME", COMBINED_NAME)
    MISSING_CODES = getattr(config, "MISSING_CODES", MISSING_CODES)
    RENAME_MAP = getattr(config, "RENAME_MAP", RENAME_MAP)
except ImportError:
    pass


def extract_year_from_filename(filename: str) -> Optional[int]:
    """
    extract 4-digit year from filename pattern like 'buoy_YYYY.csv'.
    
    args:
        filename: input filename
        
    returns:
        int or None: extracted year if found
    """

    match = re.search(r"_(\d{4})\.csv$", filename)
    return int(match.group(1)) if match else None


def build_datetime_index(df: pd.DataFrame, filename: str) -> pd.DataFrame:
    """
    construct datetime index from time components
    
    args:
        df: input dataframe
        filename: source filename for error reporting
        
    returns:
        pd.DataFrame: dataframe with datetime index
    """

    #add minute column if missing
    if "minute" not in df.columns:
        df["minute"] = 0

    time_columns = ["year", "month", "day", "hour", "minute"]
    missing_cols = [col for col in time_columns if col not in df.columns]
    
    if missing_cols:
        print(f"warning: {filename} missing time columns {missing_cols}")
        return df

    #convert to numeric, handles  any conversion errors
    for col in time_columns:
        df[col] = pd.to_numeric(df[col], errors="coerce").astype("Int64")

    #build the timestamp
    df["timestamp"] = pd.to_datetime(
        {
            "year": df["year"],
            "month": df["month"],
            "day": df["day"],
            "hour": df["hour"],
            "minute": df["minute"]
        },
        errors="coerce"
    )

    #remove time component columns and set index
    df = df.drop(columns=time_columns)
    df = df.set_index("timestamp").sort_index()
    
    return df


def apply_quality_filters(df: pd.DataFrame) -> pd.DataFrame:
    """
    apply basic quality control filters for physically reasonable values
    
    args:
        df: input dataframe
        
    returns:
        pd.DataFrame: filtered dataframe
    """

    # wave height bounds
    if "wave_height_m" in df.columns:
        df.loc[(df["wave_height_m"] < 0) | (df["wave_height_m"] > 30), "wave_height_m"] = pd.NA

    #wind speed bounds
    if "wind_speed_mps" in df.columns:
        df.loc[(df["wind_speed_mps"] < 0) | (df["wind_speed_mps"] > 75), "wind_speed_mps"] = pd.NA

    #temperature bounds
    if "water_temp_c" in df.columns:
        df.loc[(df["water_temp_c"] < -5) | (df["water_temp_c"] > 35), "water_temp_c"] = pd.NA

    if "air_temp_c" in df.columns:
        df.loc[(df["air_temp_c"] < -50) | (df["air_temp_c"] > 50), "air_temp_c"] = pd.NA

    return df


def clean_single_file(file_path: str) -> Optional[pd.DataFrame]:
    """
    clean a single CSV file
    
    args:
        file_path: path to input CSV file
        
    returns:
        pd.DataFrame or None: cleaned dataframe if successful
    """

    filename = os.path.basename(file_path)
    print(f"processing: {filename}")

    try:
        df = pd.read_csv(file_path, na_values=MISSING_CODES)
    except Exception as e:
        print(f"error reading {filename}: {e}")
        return None

    #standardize column names
    df.rename(columns=RENAME_MAP, inplace=True)

    #handle missing year columns
    if "year" not in df.columns:
        year = extract_year_from_filename(filename)
        if year is not None:
            df["year"] = year
        else:
            print(f"warning: no year found for {filename}")
            return None

    #asd station id if missing
    if "station_id" not in df.columns:
        station_parts = filename.split("_")
        if station_parts[0].isdigit():
            df["station_id"] = station_parts[0]

    #build datetime index
    df = build_datetime_index(df, filename)

    #apply quality filters
    df = apply_quality_filters(df)

    #remove completely empty rows
    df.dropna(how="all", inplace=True)

    return df


def main():
    #main data cleaning pipeline


    os.makedirs(CLEAN_DIR, exist_ok=True)
    
    input_files = sorted(glob(os.path.join(RAW_CSV_DIR, "*.csv")))
    print(f"found {len(input_files)} CSV files in {RAW_CSV_DIR}")

    if not input_files:
        print(f"no CSV files found in {RAW_CSV_DIR}")
        print("run script 1 with --csv flag to generate CSV files first")
        return

    cleaned_dataframes: List[pd.DataFrame] = []
    successful_files = 0

    for file_path in input_files:

        df = clean_single_file(file_path)
        
        if df is None or df.empty:
            continue

        #save individual cleaned file
        output_filename = f"cleaned_{os.path.basename(file_path)}"
        output_path = os.path.join(CLEAN_DIR, output_filename)
        df.to_csv(output_path)
        
        print(f"saved: {output_filename} ({len(df)} rows)")
        
        cleaned_dataframes.append(df)
        successful_files += 1

    #combining all the cleaned data
    if cleaned_dataframes:

        print(f"\ncombining {len(cleaned_dataframes)} cleaned datasets...")
        combined_df = pd.concat(cleaned_dataframes, ignore_index=False)
        combined_df = combined_df.sort_index()
        
        combined_path = os.path.join(CLEAN_DIR, COMBINED_NAME)
        combined_df.to_csv(combined_path)
        
        print(f"combined dataset saved: {combined_path}")
        print(f"total rows: {len(combined_df)}")
        print(f"date range: {combined_df.index.min()} to {combined_df.index.max()}")
        
        if "station_id" in combined_df.columns:
            stations = combined_df["station_id"].unique()
            print(f"stations: {len(stations)} ({', '.join(map(str, stations))})")
            
    else:
        print("no valid data found after cleaning")

    print(f"\ncleaning summary: {successful_files}/{len(input_files)} files processed successfully")


if __name__ == "__main__":
    main()