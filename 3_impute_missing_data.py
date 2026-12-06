#!/usr/bin/env python3

"""
3_impute_missing_data.py
handle missing values in cleaned buoy data using appropriate imputation strategies
"""

import os
import numpy as np
import pandas as pd
from sklearn.impute import KNNImputer
from sklearn.preprocessing import StandardScaler
import warnings
warnings.filterwarnings('ignore')

#config
CLEAN_DIR = "data/cleaned"
CLEAN_FILE = "cleaned_combined_all_stations.csv"
IMPUTED_DIR = "data/imputed"
IMPUTED_FILE = "imputed_combined_all_stations.csv"

#imputation strategies for different variable types
IMPUTATION_STRATEGIES = {

    #critical variables
    'wave_height_m': 'interpolate_forward_fill',
    'wind_speed_mps': 'interpolate_forward_fill', 
    'wind_dir_deg': 'circular_interpolate',
    
    #environmental variables
    'pressure_hpa': 'interpolate_forward_fill',
    'air_temp_c': 'interpolate_seasonal',
    'water_temp_c': 'interpolate_seasonal',
    'dewpoint_c': 'interpolate_forward_fill',
    
    #wave characteristics
    'dom_wave_period_s': 'interpolate_forward_fill',
    'avg_wave_period_s': 'interpolate_forward_fill',
    'wave_dir_deg': 'circular_interpolate',
    'gust_speed_mps': 'interpolate_forward_fill',
    
    #variables that are mostly missing
    'visibility_nm': 'drop_if_mostly_missing',
    'tide_ft': 'drop_if_mostly_missing'
}

#load configuration if available
try:
    import config
    CLEAN_DIR = getattr(config, "CLEAN_DIR", CLEAN_DIR)
    CLEAN_FILE = getattr(config, "CLEAN_FILE", CLEAN_FILE)
    IMPUTED_DIR = getattr(config, "IMPUTED_DIR", IMPUTED_DIR)
except ImportError:
    pass


def analyze_missing_patterns(df):
    ###analyze missing data patterns before imputation

    print("MISSING DATA ANALYSIS")
    print("=" * 50)
    
    missing_summary = pd.DataFrame({
        'column': df.columns,
        'missing_count': df.isnull().sum(),
        'missing_percent': (df.isnull().sum() / len(df) * 100).round(2),
        'data_type': df.dtypes
    })
    
    missing_summary = missing_summary[missing_summary['missing_count'] > 0].sort_values('missing_percent', ascending=False)
    
    print("\ncolumns with missing data:")
    print(missing_summary.to_string(index=False))
    
    ##station-wise missing data analysis
    if 'station_id' in df.columns:
        print("\nmissing data by station:")
        station_missing = df.groupby('station_id').apply(
            lambda x: (x.isnull().sum() / len(x) * 100).round(1)
        )
        
        key_vars = ['wave_height_m', 'wind_speed_mps', 'pressure_hpa', 'air_temp_c']
        available_vars = [var for var in key_vars if var in station_missing.columns]
        
        if available_vars:
            print(station_missing[available_vars])
    
    return missing_summary


def interpolate_forward_fill(series, **kwargs):
    ###linear interpolation with forward fill for remaining gaps
    return series.interpolate(method='time').ffill().bfill()


def interpolate_seasonal(series, **kwargs):
    ###seasonal interpolation for temperature variables

    #adding seasonal component
    df_temp = pd.DataFrame({'value': series})
    df_temp['month'] = series.index.month
    
    #calculating monthly means for current series
    monthly_means = df_temp.groupby('month')['value'].mean()
    
    #seasonal means for missing values, then interpolate
    result = series.copy()
    
    #first try linear interpolation
    result = result.interpolate(method='time')
    
    #for remaining gaps we use seasonal means
    missing_mask = result.isnull()
    if missing_mask.any():
        for month in range(1, 13):
            month_mask = (result.index.month == month) & missing_mask
            if month_mask.any() and month in monthly_means.index:
                result[month_mask] = monthly_means[month]
    
    #final forward and backward fill
    return result.ffill().bfill()


def circular_interpolate(series, **kwargs):
    ###handle circular variables (wind/wave direction)

    #convert to radians for circular interpolation
    radians = np.deg2rad(series)
    sin_component = np.sin(radians)
    cos_component = np.cos(radians)
    
    #interpolate sin and cos components
    sin_interp = pd.Series(sin_component, index=series.index).interpolate(method='time')
    cos_interp = pd.Series(cos_component, index=series.index).interpolate(method='time')
    
    #convert back to degrees
    result_radians = np.arctan2(sin_interp, cos_interp)
    result_degrees = np.rad2deg(result_radians)
    
    #ensure positive degrees
    result_degrees = (result_degrees + 360) % 360
    
    #forward fill remaining gaps
    return pd.Series(result_degrees, index=series.index).ffill().bfill()


def knn_imputation(df, columns, n_neighbors=5):
    ###use KNN imputation for specified columns

    # select numeric columns for KNN
    numeric_cols = df.select_dtypes(include=[np.number]).columns
    available_cols = [col for col in columns if col in numeric_cols]
    
    if not available_cols:
        return df
    
    print(f"applying KNN imputation to: {', '.join(available_cols)}")
    
    #prepare data for KNN imputation
    knn_data = df[available_cols].copy()
    
    #standardize before KNN
    scaler = StandardScaler()
    knn_data_scaled = pd.DataFrame(
        scaler.fit_transform(knn_data),
        columns=knn_data.columns,
        index=knn_data.index
    )
    
    #apply KNN imputation
    imputer = KNNImputer(n_neighbors=n_neighbors)
    knn_imputed = imputer.fit_transform(knn_data_scaled)
    
    #transform back to original scale
    knn_result = scaler.inverse_transform(knn_imputed)
    knn_df = pd.DataFrame(knn_result, columns=available_cols, index=knn_data.index)
    
    #update original dataframe
    result_df = df.copy()
    for col in available_cols:
        result_df[col] = knn_df[col]
    
    return result_df


def drop_if_mostly_missing(series, threshold=0.8, **kwargs):
    ###drop column if more than threshold fraction is missing

    missing_fraction = series.isnull().sum() / len(series)
    if missing_fraction > threshold:
        print(f"  dropping {series.name} - {missing_fraction*100:.1f}% missing")
        return pd.Series(index=series.index, dtype=float)  #return empty series
    else:
        #if not mostly missing, use simple mean imputation
        return series.fillna(series.mean())


def interpolate_mean(series, **kwargs):
    ###simple mean imputation with interpolation
    return series.fillna(series.mean())


def impute_station_data(station_data, station_id):
    ###impute missing data for a single station
    print(f"processing station {station_id}...")
    
    imputed_data = station_data.copy()
    imputation_log = {}
    columns_to_drop = []
    
    for column in station_data.columns:
        if column in ['station_id']:
            continue
            
        if station_data[column].isnull().any():
            missing_count = station_data[column].isnull().sum()
            missing_percent = (missing_count / len(station_data)) * 100
            
            #choosinbg imputation strategy
            strategy = IMPUTATION_STRATEGIES.get(column, 'interpolate_forward_fill')
            
            if strategy == 'interpolate_forward_fill':
                imputed_data[column] = interpolate_forward_fill(station_data[column])
            elif strategy == 'interpolate_seasonal':
                imputed_data[column] = interpolate_seasonal(
                    station_data[column], 
                    station_data=station_data,
                    station_id=station_id
                )
            elif strategy == 'circular_interpolate':
                imputed_data[column] = circular_interpolate(station_data[column])
            elif strategy == 'interpolate_mean':
                imputed_data[column] = interpolate_mean(station_data[column])
            elif strategy == 'drop_if_mostly_missing':
                result = drop_if_mostly_missing(station_data[column])
                if result.isnull().all():  # coolumn was dropped
                    columns_to_drop.append(column)
                else:
                    imputed_data[column] = result
            
            imputation_log[column] = {
                'strategy': strategy,
                'missing_before': missing_count,
                'missing_percent': missing_percent
            }
    
    #drop columns that were marked for dropping
    if columns_to_drop:
        imputed_data = imputed_data.drop(columns=columns_to_drop)
        print(f"  dropped columns: {', '.join(columns_to_drop)}")
    
    return imputed_data, imputation_log


def apply_quality_constraints(df):
    ###applying reasonable bounds after imputation
    constraints = {
        'wave_height_m': (0, 15),
        'wind_speed_mps': (0, 50),
        'wind_dir_deg': (0, 360),
        'pressure_hpa': (950, 1050),
        'air_temp_c': (-20, 45),
        'water_temp_c': (-2, 35),
        'visibility_nm': (0, 50),
    }
    
    constrained_df = df.copy()
    
    for column, (min_val, max_val) in constraints.items():
        if column in constrained_df.columns:
            #count violations before correction
            violations = ((constrained_df[column] < min_val) | 
                         (constrained_df[column] > max_val)).sum()
            
            if violations > 0:
                print(f"constraining {violations} values in {column} to [{min_val}, {max_val}]")
                constrained_df[column] = constrained_df[column].clip(min_val, max_val)
    
    return constrained_df


def main():
    ###main imputation pipeline
    os.makedirs(IMPUTED_DIR, exist_ok=True)
    
    #load cleaned data
    input_path = os.path.join(CLEAN_DIR, CLEAN_FILE)
    if not os.path.exists(input_path):
        raise FileNotFoundError(f"cleaned data not found: {input_path}")
    
    print(f"loading cleaned data from {input_path}")
    df = pd.read_csv(input_path, parse_dates=["timestamp"], index_col="timestamp")
    
    print(f"input data: {len(df)} rows, {len(df.columns)} columns")
    
    #analyze missing patterns
    missing_summary = analyze_missing_patterns(df)
    
    #process each station separately for temporal imputation
    if 'station_id' in df.columns:
        print(f"\nprocessing {df['station_id'].nunique()} stations individually...")
        
        imputed_stations = []
        all_imputation_logs = {}
        
        for station_id in df['station_id'].unique():
            station_data = df[df['station_id'] == station_id].copy()
            imputed_station, log = impute_station_data(station_data, station_id)
            
            imputed_stations.append(imputed_station)
            all_imputation_logs[station_id] = log
        
        #combine all stations
        df_imputed = pd.concat(imputed_stations).sort_index()
        
    else:
        #process as single dataset
        print("\nprocessing as single dataset...")
        df_imputed, imputation_log = impute_station_data(df, "combined")
        all_imputation_logs = {"combined": imputation_log}
    
    #applying quality constraints
    print("\napplying quality constraints...")
    df_final = apply_quality_constraints(df_imputed)
    
    #final missing data check
    print("\nfinal missing data summary:")
    final_missing = df_final.isnull().sum()
    remaining_missing = final_missing[final_missing > 0]
    
    if len(remaining_missing) > 0:
        print("columns still with missing data:")
        for col, count in remaining_missing.items():
            percent = (count / len(df_final)) * 100
            print(f"  {col}: {count} ({percent:.2f}%)")
    else:
        print("no missing data remaining")
    
    #save imputed data
    output_path = os.path.join(IMPUTED_DIR, IMPUTED_FILE)
    df_final.to_csv(output_path)
    
    print(f"\nimputation complete")
    print(f"output saved: {output_path}")
    print(f"final dataset: {len(df_final)} rows, {len(df_final.columns)} columns")
    
    #save imputation log
    log_path = os.path.join(IMPUTED_DIR, "imputation_log.txt")
    with open(log_path, 'w') as f:
        f.write("MISSING DATA IMPUTATION LOG\n")
        f.write("=" * 50 + "\n\n")
        
        f.write("IMPUTATION STRATEGIES USED:\n")
        for col, strategy in IMPUTATION_STRATEGIES.items():
            if col in df.columns:
                f.write(f"  {col}: {strategy}\n")
        f.write("\n")
        
        f.write("STATION-WISE IMPUTATION SUMMARY:\n")
        for station_id, log in all_imputation_logs.items():
            f.write(f"\nstation {station_id}:\n")
            for col, details in log.items():
                f.write(f"  {col}: {details['missing_before']} values "
                       f"({details['missing_percent']:.1f}%) - {details['strategy']}\n")
    
    print(f"imputation log saved: {log_path}")


if __name__ == "__main__":
    main()