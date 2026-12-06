#!/usr/bin/env python3

"""
1_download_buoy_data.py
download NOAA NDBC stdmet files for specified buoys and years
"""

import os
import gzip
import time
import argparse
import requests
import pandas as pd
from typing import List

#default config
DEFAULT_BUOYS = ['51001', '46026', '42020', '44025', '46001', '41010', '46050']
DEFAULT_YEARS = ['2022', '2023', '2024']

RAW_DIR = "data/raw"
RAW_CSV_DIR = "data/raw_csv"
URL_TEMPLATE = "https://www.ndbc.noaa.gov/data/historical/stdmet/{buoy}h{year}.txt.gz"
MAX_RETRIES = 3

#load config if available
try:
    import config
    BUOY_IDS = getattr(config, "BUOY_IDS", DEFAULT_BUOYS)
    YEARS = getattr(config, "YEARS", DEFAULT_YEARS)
    RAW_DIR = getattr(config, "RAW_DIR", RAW_DIR)
    RAW_CSV_DIR = getattr(config, "RAW_CSV_DIR", RAW_CSV_DIR)
except ImportError:
    BUOY_IDS, YEARS = DEFAULT_BUOYS, DEFAULT_YEARS


def download_file(url: str, output_path: str) -> bool:
    """
    download file from url to output_path with retry logic
    
    args:
        url: Source URL
        output_path: Local file path to save
        
    returns:
        bool: True if successful, False otherwise
    """

    if os.path.exists(output_path):
        print(f"skipping existing file: {os.path.basename(output_path)}")
        return True

    for attempt in range(1, MAX_RETRIES + 1):
        try:
            response = requests.get(url, timeout=30)
            response.raise_for_status()
            
            with open(output_path, "wb") as f:
                f.write(response.content)
            
            print(f"downloaded: {os.path.basename(output_path)}")
            return True
            
        except Exception as e:
            print(f"attempt {attempt}/{MAX_RETRIES} failed for {url}: {e}")
            if attempt < MAX_RETRIES:
                time.sleep(2 * attempt)

    print(f"failed to download: {url}")
    return False


def extract_to_csv(gz_path: str, csv_path: str) -> bool:
    """
    extract NOAA stdmet .txt.gz file and convert to CSV
    
    args:
        gz_path: path to compressed file
        csv_path: path for output CSV
        
    returns:
        bool: True if successful, False otherwise
    """

    if os.path.exists(csv_path):
        print(f"skipping existing CSV: {os.path.basename(csv_path)}")
        return True

    try:
        with gzip.open(gz_path, 'rt', encoding="utf-8", errors="ignore") as f:
            #NOAA format: skip second row (units) and handle missing values
            df = pd.read_csv(
                f, 
                delim_whitespace=True, 
                skiprows=[1], 
                na_values=["MM", "99.00", "999.0", "9999.0"]
            )
        
        df.to_csv(csv_path, index=False)
        print(f"extracted CSV: {os.path.basename(csv_path)} ({len(df)} rows)")
        return True
        
    except Exception as e:
        print(f"CSV extraction failed for {gz_path}: {e}")
        return False


def main(buoys: List[str], years: List[str], extract_csv: bool):
    """
    main download pipeline
    
    args:
        buoys: list of buoy station IDs
        years: list of years to download
        extract_csv: whether to extract CSV files
    """
    #
    #creating directories
    os.makedirs(RAW_DIR, exist_ok=True)
    if extract_csv:
        os.makedirs(RAW_CSV_DIR, exist_ok=True)

    total_files = len(buoys) * len(years)
    successful_downloads = 0
    
    print(f"starting download of {total_files} files...")
    
    for buoy in buoys:
        for year in years:
            url = URL_TEMPLATE.format(buoy=buoy, year=year)
            gz_filename = f"{buoy}h{year}.txt.gz"
            gz_path = os.path.join(RAW_DIR, gz_filename)

            if download_file(url, gz_path):
                successful_downloads += 1
                
                if extract_csv:
                    csv_filename = f"{buoy}_{year}.csv"
                    csv_path = os.path.join(RAW_CSV_DIR, csv_filename)
                    extract_to_csv(gz_path, csv_path)

    print(f"\ndownload summary: {successful_downloads}/{total_files} files successful")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="download NOAA NDBC stdmet data for wave height analysis"
    )
    parser.add_argument(
        "--buoys", 
        nargs="+", 
        default=BUOY_IDS, 
        help="buoy station IDs to download"
    )
    parser.add_argument(
        "--years", 
        nargs="+", 
        default=YEARS, 
        help="years to download"
    )
    parser.add_argument(
        "--csv", 
        action="store_true", 
        help="extract CSV files from compressed data"
    )
    
    args = parser.parse_args()
    main(args.buoys, args.years, args.csv)