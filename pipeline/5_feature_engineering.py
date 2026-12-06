#!/usr/bin/env python3

"""
5_feature_engineering.py
generate features for wave height prediction modeling
"""

import os
import numpy as np
import pandas as pd

#default config
IMPUTED_DIR = "data/imputed"
IMPUTED_FILE = "imputed_combined_all_stations.csv"
PROCESSED_DIR = "data/processed"
PROCESSED_FILE = "analysis_ready.csv"

WAVE_COL = "wave_height_m"
TARGET_HORIZON_H = 1
ROLL_WINDOWS_H = [3, 6, 12, 24]
LAG_HOURS = [1, 3, 6, 12, 24]
EXTREME_PERCENTILE = 0.99

#load config if available
try:
    import config
    IMPUTED_DIR = getattr(config, "IMPUTED_DIR", IMPUTED_DIR)
    IMPUTED_FILE = getattr(config, "IMPUTED_FILE", IMPUTED_FILE)
    PROCESSED_DIR = getattr(config, "PROCESSED_DIR", PROCESSED_DIR)
    PROCESSED_FILE = getattr(config, "PROCESSED_FILE", PROCESSED_FILE)
    WAVE_COL = getattr(config, "WAVE_COL", WAVE_COL)
    TARGET_HORIZON_H = getattr(config, "TARGET_HORIZON_H", TARGET_HORIZON_H)
    ROLL_WINDOWS_H = getattr(config, "ROLL_WINDOWS_H", ROLL_WINDOWS_H)
    LAG_HOURS = getattr(config, "LAG_HOURS", LAG_HOURS)
    EXTREME_PERCENTILE = getattr(config, "EXTREME_PCTL", EXTREME_PERCENTILE)
except ImportError:
    pass


def create_temporal_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    create time based features from datetime index.
    
    args:
        df: input dataframe with datetime index
        
    returns:
        pd.DataFrame: temporal features
    """

    timestamp = df.index
    features = pd.DataFrame(index=df.index)
    
    #basic time components
    features["hour"] = timestamp.hour
    features["day_of_year"] = timestamp.dayofyear
    features["month"] = timestamp.month
    
    #cyclical encoding for temporal patterns
    features["sin_hour"] = np.sin(2 * np.pi * features["hour"] / 24)
    features["cos_hour"] = np.cos(2 * np.pi * features["hour"] / 24)
    features["sin_day_of_year"] = np.sin(2 * np.pi * features["day_of_year"] / 365.25)
    features["cos_day_of_year"] = np.cos(2 * np.pi * features["day_of_year"] / 365.25)
    
    return features


def create_rolling_features_single_station(series: pd.Series, windows: list) -> dict:
    """
    create rolling window features for a single time series
    
    args:
        series: input time series
        windows: list of window sizes, in hours
        
    returns:
        dict: dictionary of rolling features
    """

    features = {}
    
    for window in windows:
        prefix = f"{series.name}_roll_{window}h"
        
        features[f"{prefix}_mean"] = series.rolling(window, min_periods=1).mean()
        features[f"{prefix}_std"] = series.rolling(window, min_periods=1).std()
        features[f"{prefix}_max"] = series.rolling(window, min_periods=1).max()
        features[f"{prefix}_min"] = series.rolling(window, min_periods=1).min()
    
    return features


def create_rolling_features(df: pd.DataFrame, columns: list, windows: list) -> pd.DataFrame:
    """
    create rolling window features for multiple stations
    
    args:
        df: input dataframe
        columns: column names to create features for
        windows: window sizes in hours
        
    returns:
        pd.DataFrame: rolling features for all stations
    """

    feature_dfs = []
    
    for station_id, station_data in df.groupby("station_id"):
        station_features = {}
        
        for column in columns:
            if column in station_data.columns:
                series = station_data[column]
                rolling_features = create_rolling_features_single_station(series, windows)
                station_features.update(rolling_features)
        
        station_df = pd.DataFrame(station_features, index=station_data.index)
        feature_dfs.append(station_df)
    
    return pd.concat(feature_dfs).sort_index()


def create_lag_features(df: pd.DataFrame, columns: list, lags: list) -> pd.DataFrame:
    """
    create lagged features for multiple stations
    
    args:
        df: input dataframe
        columns: column names to create lags for
        lags: lag periods in hours
        
    returns:
        pd.DataFrame: lagged features for all stations
    """

    feature_dfs = []
    
    for station_id, station_data in df.groupby("station_id"):
        station_features = {}
        
        for column in columns:
            if column in station_data.columns:
                series = station_data[column]
                for lag in lags:
                    station_features[f"{column}_lag_{lag}h"] = series.shift(lag)
        
        station_df = pd.DataFrame(station_features, index=station_data.index)
        feature_dfs.append(station_df)
    
    return pd.concat(feature_dfs).sort_index()


def create_change_features(df: pd.DataFrame, column: str, horizons: list) -> pd.DataFrame:
    """
    create rate-of-change features for multiple stations
    
    args:
        df: input dataframe
        column: column name to compute changes for
        horizons: time horizons for change calculation
        
    returns:
        pd.DataFrame: change features for all stations
    """
    feature_dfs = []
    
    for station_id, station_data in df.groupby("station_id"):
        station_features = {}
        
        if column in station_data.columns:
            series = station_data[column]
            
            for horizon in horizons:
                station_features[f"{column}_diff_{horizon}h"] = series - series.shift(horizon)
                station_features[f"{column}_pct_change_{horizon}h"] = series.pct_change(periods=horizon)
        
        station_df = pd.DataFrame(station_features, index=station_data.index)
        feature_dfs.append(station_df)
    
    return pd.concat(feature_dfs).sort_index()


def create_extreme_flag(df: pd.DataFrame, column: str, percentile: float) -> tuple:
    """
    create binary flag for extreme events
    
    args:
        df: input dataframe
        column: column to flag extremes for
        percentile: percentile threshold (0-1)
        
    returns:
        tuple: (extreme_flag_series, threshold_value)
    """

    threshold = df[column].quantile(percentile)
    extreme_flag = (df[column] >= threshold).astype(int)
    extreme_flag.name = f"{column}_extreme_flag"
    
    return extreme_flag, threshold


def create_target_variable(df: pd.DataFrame, column: str, horizon: int) -> pd.Series:
    """
    create target variable by shifting column backward
    
    args:
        df: input dataframe
        column: column to create target from
        horizon: prediction horizon in hours
        
    returns:
        pd.Series: target variable
    """

    target_series = df.groupby("station_id", group_keys=False)[column].shift(-horizon)
    target_series.name = f"{column}_t_plus_{horizon}h"
    
    return target_series


def main():
    ###main feature engineering pipeline

    os.makedirs(PROCESSED_DIR, exist_ok=True)
    
    #load imputed data
    input_path = os.path.join(IMPUTED_DIR, IMPUTED_FILE)
    if not os.path.exists(input_path):
        raise FileNotFoundError(f"imputed data not found: {input_path}. run script 3_impute_missing_data.py first")
    
    print(f"loading imputed data from {input_path}")
    df = pd.read_csv(input_path, parse_dates=["timestamp"], index_col="timestamp")
    
    if "station_id" not in df.columns:
        raise ValueError("station_id column required for feature engineering")
    
    print(f"input data: {len(df)} rows, {len(df.columns)} columns")
    print(f"date range: {df.index.min()} to {df.index.max()}")
    print(f"stations: {df['station_id'].nunique()}")

    #remove duplicates and sort
    df = df[~df.index.duplicated()].sort_index()

    #identify numeric columns for feature creation
    numeric_columns = [col for col in df.columns if pd.api.types.is_numeric_dtype(df[col])]
    feature_columns = sorted(set([WAVE_COL] + numeric_columns))
    
    print(f"\ncreating features for {len(feature_columns)} numeric columns")

    #create feature sets
    print("creating temporal features...")
    temporal_features = create_temporal_features(df)

    print("creating rolling window features...")
    rolling_features = create_rolling_features(df, feature_columns, ROLL_WINDOWS_H)

    print("creating lag features...")
    lag_features = create_lag_features(df, feature_columns, LAG_HOURS)

    print("creating rate-of-change features...")
    change_horizons = [1, 3, 6, 12, 24]
    change_features = create_change_features(df, WAVE_COL, change_horizons)

    print("creating extreme event flag...")
    extreme_flag, threshold = create_extreme_flag(df, WAVE_COL, EXTREME_PERCENTILE)
    print(f"extreme threshold ({EXTREME_PERCENTILE*100:.1f}th percentile): {threshold:.3f} m")

    print("creating target variable...")
    target_variable = create_target_variable(df, WAVE_COL, TARGET_HORIZON_H)

    #combining all features
    print("combining all features...")
    feature_sets = [
        df,
        temporal_features.reindex(df.index),
        rolling_features.reindex(df.index),
        lag_features.reindex(df.index),
        change_features.reindex(df.index),
        extreme_flag.reindex(df.index),
        target_variable.reindex(df.index)
    ]
    
    final_features = pd.concat(feature_sets, axis=1)

    #remove rows with missing target values
    essential_columns = [WAVE_COL, target_variable.name]
    final_features = final_features.dropna(subset=essential_columns)

    #save processed dataset
    output_path = os.path.join(PROCESSED_DIR, PROCESSED_FILE)
    final_features.to_csv(output_path)
    
    print(f"\nfeature engineering complete!")
    print(f"output saved: {output_path}")
    print(f"final dataset: {len(final_features)} rows, {len(final_features.columns)} columns")
    print(f"target variable: {target_variable.name}")
    
    #summary statistics
    if len(final_features) > 0:
        print(f"date range: {final_features.index.min()} to {final_features.index.max()}")
        if "station_id" in final_features.columns:
            print(f"stations: {final_features['station_id'].nunique()}")


if __name__ == "__main__":
    main()