#!/usr/bin/env python3

"""
6_train_model_simple.py
simple and fast training using linear techniques since data set is quite large
optimized to avoid feature explosion from polynomial features
"""

import os
import pickle
import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
import warnings
warnings.filterwarnings('ignore')

#configuration
PROCESSED_DIR = "data/processed"
PROCESSED_FILE = "analysis_ready.csv"
MODELS_DIR = "models"
WAVE_COL = "wave_height_m"
TARGET_COL = "wave_height_m_t_plus_1h"
TRAIN_YEARS = [2022, 2023]
TEST_YEAR = 2024

try:
    import config
    PROCESSED_DIR = getattr(config, "PROCESSED_DIR", PROCESSED_DIR)
    PROCESSED_FILE = getattr(config, "PROCESSED_FILE", PROCESSED_FILE)
    MODELS_DIR = getattr(config, "MODELS_DIR", MODELS_DIR)
    WAVE_COL = getattr(config, "WAVE_COL", WAVE_COL)
    TARGET_COL = getattr(config, "TARGET_COL", TARGET_COL)
    TRAIN_YEARS = getattr(config, "TRAIN_YEARS", TRAIN_YEARS)
    TEST_YEAR = getattr(config, "TEST_YEAR", TEST_YEAR)
except ImportError:
    pass


def load_and_split_data():
    ###load processed data and split by year for temporal validation

    data_path = os.path.join(PROCESSED_DIR, PROCESSED_FILE)
    if not os.path.exists(data_path):
        raise FileNotFoundError(f"processed data not found: {data_path}")
    
    df = pd.read_csv(data_path, parse_dates=["timestamp"], index_col="timestamp")
    df['year'] = df.index.year
    
    train_data = df[df['year'].isin(TRAIN_YEARS)].copy()
    test_data = df[df['year'] == TEST_YEAR].copy()
    
    print(f"training data: {len(train_data)} rows ({min(TRAIN_YEARS)}-{max(TRAIN_YEARS)})")
    print(f"test data: {len(test_data)} rows ({TEST_YEAR})")
    
    return train_data, test_data


def prepare_features(df, target_col):
    ###prerepare feature matrix and target vector

    exclude_cols = ['station_id', 'year'] + [col for col in df.columns if col.startswith(WAVE_COL + '_t_plus_')]
    feature_cols = [col for col in df.columns if col not in exclude_cols]
    
    X = df[feature_cols].copy()
    y = df[target_col].copy()
    
    valid_idx = ~y.isna()
    X = X[valid_idx]
    y = y[valid_idx]
    X = X.fillna(X.median())
    
    print(f"features prepared: {X.shape[1]} columns, {len(X)} valid samples")
    return X, y, feature_cols


def create_polynomial_features_subset(X, feature_cols):
    ###create polynomial features for most important variables

    #select key oceanographic variables for polynomial features
    key_vars = [col for col in feature_cols if any(var in col.lower() for var in 
                ['wave_height', 'wind_speed', 'pressure', 'temp'])]
    
    if not key_vars:
        return X, []
    
    #limit to top 10 most important variables to avoid explosion
    key_vars = key_vars[:10]
    print(f"creating polynomial features for: {len(key_vars)} key variables")
    
    X_subset = X[key_vars]
    
    #manual polynomial features
    poly_features = []
    poly_names = []
    
    #squared terms
    for i, col in enumerate(key_vars):
        poly_features.append((X_subset.iloc[:, i] ** 2).values)
        poly_names.append(f"{col}_squared")
    
    #interaction terms, limited to avoid explosion
    for i in range(min(5, len(key_vars))):  #only first 5 variables
        for j in range(i+1, min(5, len(key_vars))):
            poly_features.append((X_subset.iloc[:, i] * X_subset.iloc[:, j]).values)
            poly_names.append(f"{key_vars[i]}_x_{key_vars[j]}")
    
    #combine original and polynomial features
    X_poly = np.column_stack([X.values] + poly_features)
    all_feature_names = list(feature_cols) + poly_names
    
    print(f"total features after polynomial expansion: {X_poly.shape[1]}")
    
    return X_poly, all_feature_names


def evaluate_model(y_true, y_pred, model_name):
    ##calculate evaluation metrics

    mse = mean_squared_error(y_true, y_pred)
    rmse = np.sqrt(mse)
    mae = mean_absolute_error(y_true, y_pred)
    r2 = r2_score(y_true, y_pred)
    
    print(f"{model_name.upper()} performance:")
    print(f"  RMSE: {rmse:.4f}")
    print(f"  MAE:  {mae:.4f}")
    print(f"  R²:   {r2:.4f}")
    
    return {'rmse': rmse, 'mae': mae, 'r2': r2, 'mse': mse}


def train_simple_models(X_train, y_train, X_val, y_val, feature_cols):
    ##train simple but effective linear models

    results = {}
    trained_models = {}
    
    print("SIMPLE LINEAR MODELS")
    print("fast training with core techniques")
    print("=" * 50)
    
    #model 1: linear regression
    print(f"\ntraining: basic linear regression")
    print(f"features: {X_train.shape[1]} original features")
    
    model1 = LinearRegression()
    model1.fit(X_train, y_train)
    y_pred1 = model1.predict(X_val)
    results['linear_regression'] = evaluate_model(y_val, y_pred1, 'linear_regression')
    trained_models['linear_regression'] = model1
    
    #model 2: linear Regression with selected polynomial features
    print(f"\ntraining: linear regression with polynomial features")
    X_train_poly, all_features = create_polynomial_features_subset(
        pd.DataFrame(X_train, columns=feature_cols), feature_cols
    )
    X_val_poly, _ = create_polynomial_features_subset(
        pd.DataFrame(X_val, columns=feature_cols), feature_cols
    )
    
    model2 = LinearRegression()
    model2.fit(X_train_poly, y_train)
    y_pred2 = model2.predict(X_val_poly)
    results['polynomial_features'] = evaluate_model(y_val, y_pred2, 'polynomial_features')
    trained_models['polynomial_features'] = model2
    
    return results, trained_models


def save_models(trained_models, scaler, feature_cols):
    ###save trained models and preprocessing objects

    os.makedirs(MODELS_DIR, exist_ok=True)
    
    for name, model in trained_models.items():
        model_path = os.path.join(MODELS_DIR, f"{name}_model.pkl")
        with open(model_path, 'wb') as f:
            pickle.dump(model, f)
        print(f"saved {name} model")
    
    scaler_path = os.path.join(MODELS_DIR, "scaler.pkl")
    with open(scaler_path, 'wb') as f:
        pickle.dump(scaler, f)
    
    features_path = os.path.join(MODELS_DIR, "feature_columns.pkl")
    with open(features_path, 'wb') as f:
        pickle.dump(feature_cols, f)
    
    print("saved preprocessing objects")


def main():
    ##main simple training pipeline

    print("=" * 50)
    
    #load and prepare data
    train_data, test_data = load_and_split_data()
    
    print("\npreparing features...")
    X_train_full, y_train_full, feature_cols = prepare_features(train_data, TARGET_COL)
    
    #split training data for validation
    split_idx = int(0.8 * len(X_train_full))
    X_train = X_train_full.iloc[:split_idx]
    X_val = X_train_full.iloc[split_idx:]
    y_train = y_train_full.iloc[:split_idx]
    y_val = y_train_full.iloc[split_idx:]
    
    #scale features
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_val_scaled = scaler.transform(X_val)
    
    print(f"\ndataset sizes:")
    print(f"training set: {X_train_scaled.shape}")
    print(f"validation set: {X_val_scaled.shape}")
    
    #train models
    results, trained_models = train_simple_models(X_train_scaled, y_train, X_val_scaled, y_val, feature_cols)
    
    #compare results
    print(f"\n{'='*50}")
    print("MODEL COMPARISON")
    print(f"{'='*50}")
    
    for model_name, metrics in results.items():
        print(f"{model_name}: R² = {metrics['r2']:.4f}, RMSE = {metrics['rmse']:.4f}")
    
    #find best model
    best_model_name = min(results.keys(), key=lambda x: results[x]['rmse'])
    best_metrics = results[best_model_name]
    
    print(f"\n{'='*50}")
    print(f"BEST MODEL: {best_model_name.upper()}")
    print(f"RMSE: {best_metrics['rmse']:.4f}")
    print(f"R²: {best_metrics['r2']:.4f}")
    print(f"{'='*50}")
    
    #save everything
    save_models(trained_models, scaler, feature_cols)
    
    #save results
    results_df = pd.DataFrame(results).T
    results_path = os.path.join(MODELS_DIR, "model_comparison.csv")
    results_df.to_csv(results_path)
    print(f"\nmodel comparison saved to {results_path}")
    

    print(f"models: {list(results.keys())}")
    print(f"ready for evaluation script")


if __name__ == "__main__":
    main()