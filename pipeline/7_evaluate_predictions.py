#!/usr/bin/env python3
"""
7_evaluate_predictions_simple.py
simple evaluation script that handles models with different feature requirements
"""

import os
import pickle
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
from datetime import datetime
import warnings
warnings.filterwarnings('ignore')

#configuration
PROCESSED_DIR = "data/processed"
PROCESSED_FILE = "analysis_ready.csv"
MODELS_DIR = "models"
RESULTS_DIR = "results"
WAVE_COL = "wave_height_m"
TARGET_COL = "wave_height_m_t_plus_1h"
TEST_YEAR = 2024

try:
    import config
    PROCESSED_DIR = getattr(config, "PROCESSED_DIR", PROCESSED_DIR)
    PROCESSED_FILE = getattr(config, "PROCESSED_FILE", PROCESSED_FILE)
    MODELS_DIR = getattr(config, "MODELS_DIR", MODELS_DIR)
    RESULTS_DIR = getattr(config, "RESULTS_DIR", RESULTS_DIR)
    WAVE_COL = getattr(config, "WAVE_COL", WAVE_COL)
    TARGET_COL = getattr(config, "TARGET_COL", TARGET_COL)
    TEST_YEAR = getattr(config, "TEST_YEAR", TEST_YEAR)
except ImportError:
    pass


def load_test_data():
    ###load and prepare test data

    data_path = os.path.join(PROCESSED_DIR, PROCESSED_FILE)
    if not os.path.exists(data_path):
        raise FileNotFoundError(f"processed data not found: {data_path}")
    
    df = pd.read_csv(data_path, parse_dates=["timestamp"], index_col="timestamp")
    df['year'] = df.index.year
    
    test_data = df[df['year'] == TEST_YEAR].copy()
    print(f"test data loaded: {len(test_data)} rows for {TEST_YEAR}")
    
    return test_data


def load_compatible_models():
    ###load only models that use the standard feature set

    #load feature columns
    features_path = os.path.join(MODELS_DIR, "feature_columns.pkl")
    with open(features_path, 'rb') as f:
        feature_cols = pickle.load(f)
    
    #load scaler
    scaler_path = os.path.join(MODELS_DIR, "scaler.pkl")
    with open(scaler_path, 'rb') as f:
        scaler = pickle.load(f)
    
    #load models, skipping ones with different feature requirements
    models = {}
    model_files = [f for f in os.listdir(MODELS_DIR) if f.endswith('_model.pkl')]
    
    print("loading compatible models...")
    for model_file in model_files:
        model_name = model_file.replace('_model.pkl', '')
        model_path = os.path.join(MODELS_DIR, model_file)
        
        try:
            with open(model_path, 'rb') as f:
                model = pickle.load(f)
            
            #skip polynomial models that have different feature requirements
            if 'polynomial' in model_name:
                print(f"skipping {model_name} (different feature requirements)")
                continue
            
            models[model_name] = model
            print(f"loaded {model_name} model")
            
        except Exception as e:
            print(f"failed to load {model_name}: {e}")
            continue
    
    return models, scaler, feature_cols


def prepare_test_features(test_data, feature_cols, target_col):
    ###prepare test features

    X_test = test_data[feature_cols].copy()
    y_test = test_data[target_col].copy()
    
    #rfemove rows with missing target
    valid_idx = ~y_test.isna()
    X_test = X_test[valid_idx]
    y_test = y_test[valid_idx]
    
    #handle missing values
    X_test = X_test.fillna(X_test.median())
    
    #keep timestamps and stations
    test_timestamps = test_data.index[valid_idx]
    test_stations = test_data.loc[valid_idx, 'station_id'] if 'station_id' in test_data.columns else None
    
    print(f"test features prepared: {X_test.shape[1]} columns, {len(X_test)} valid samples")
    
    return X_test, y_test, test_timestamps, test_stations


def evaluate_models(models, scaler, X_test, y_test):
    ###evaluate all compatible models

    results = {}
    predictions = {}
    
    #scale test features
    X_test_scaled = scaler.transform(X_test)
    
    print(f"\n{'='*60}")
    print(f"EVALUATING MODELS ON {TEST_YEAR} DATA")
    print(f"{'='*60}")
    
    for name, model in models.items():
        try:
            y_pred = model.predict(X_test_scaled)
            
            #calculate metrics
            mse = mean_squared_error(y_test, y_pred)
            rmse = np.sqrt(mse)
            mae = mean_absolute_error(y_test, y_pred)
            r2 = r2_score(y_test, y_pred)
            mape = np.mean(np.abs((y_test - y_pred) / y_test)) * 100
            
            results[name] = {
                'rmse': rmse,
                'mae': mae, 
                'r2': r2,
                'mse': mse,
                'mape': mape
            }
            
            predictions[name] = y_pred
            
            print(f"\n{name.upper()}:")
            print(f"  RMSE: {rmse:.4f} m")
            print(f"  MAE:  {mae:.4f} m")
            print(f"  R²:   {r2:.4f}")
            print(f"  MAPE: {mape:.2f}%")
            
        except Exception as e:
            print(f"\nerror evaluating {name}: {e}")
            continue
    
    if not results:
        raise ValueError("no models could be evaluated")
    
    #find best model
    best_model_name = min(results.keys(), key=lambda x: results[x]['rmse'])
    print(f"\n{'='*60}")
    print(f"BEST MODEL: {best_model_name.upper()}")
    print(f"RMSE: {results[best_model_name]['rmse']:.4f} m")
    print(f"{'='*60}")
    
    return results, predictions, best_model_name


def create_visualizations(y_test, predictions, test_timestamps, results, best_model_name):
    ###create performance visualizations

    os.makedirs(RESULTS_DIR, exist_ok=True)
    
    plt.style.use('default')
    
    #model comparison
    fig, axes = plt.subplots(2, 2, figsize=(15, 12))
    fig.suptitle(f'model performance comparison on {TEST_YEAR} data', fontsize=16)
    
    metrics = ['rmse', 'mae', 'r2', 'mape']
    metric_names = ['RMSE (m)', 'MAE (m)', 'R²', 'MAPE (%)']
    
    for i, (metric, name) in enumerate(zip(metrics, metric_names)):
        ax = axes[i//2, i%2]
        values = [results[model][metric] for model in results.keys()]
        bars = ax.bar(results.keys(), values)
        ax.set_title(name)
        ax.set_ylabel(name)
        
        #highlight best model
        best_idx = list(results.keys()).index(best_model_name)
        bars[best_idx].set_color('red')
        bars[best_idx].set_alpha(0.8)
        
        plt.setp(ax.get_xticklabels(), rotation=45)
    
    plt.tight_layout()
    plt.savefig(os.path.join(RESULTS_DIR, 'model_comparison.png'), dpi=300, bbox_inches='tight')
    plt.close()
    
    #time series comparison
    fig, ax = plt.subplots(figsize=(16, 8))
    
    y_test_series = pd.Series(y_test.values, index=test_timestamps)
    y_pred_series = pd.Series(predictions[best_model_name], index=test_timestamps)
    
    #plot subset for clarity
    subset_size = min(1000, len(y_test_series))
    subset_idx = y_test_series.index[:subset_size]
    
    ax.plot(subset_idx, y_test_series[subset_idx], label='Actual', alpha=0.7, linewidth=1)
    ax.plot(subset_idx, y_pred_series[subset_idx], label=f'Predicted ({best_model_name})', alpha=0.7, linewidth=1)
    
    ax.set_title(f'Wave Height Prediction vs Actual - {best_model_name.upper()}')
    ax.set_xlabel('Timestamp')
    ax.set_ylabel('Wave Height (m)')
    ax.legend()
    ax.grid(True, alpha=0.3)
    
    plt.xticks(rotation=45)
    plt.tight_layout()
    plt.savefig(os.path.join(RESULTS_DIR, 'time_series_comparison.png'), dpi=300, bbox_inches='tight')
    plt.close()
    
    #scatter Plot
    fig, ax = plt.subplots(figsize=(10, 10))
    
    ax.scatter(y_test, predictions[best_model_name], alpha=0.5, s=1)
    
    min_val = min(y_test.min(), predictions[best_model_name].min())
    max_val = max(y_test.max(), predictions[best_model_name].max())
    ax.plot([min_val, max_val], [min_val, max_val], 'r--', label='Perfect Prediction')
    
    ax.set_xlabel('Actual Wave Height (m)')
    ax.set_ylabel('Predicted Wave Height (m)')
    ax.set_title(f'Predicted vs Actual - {best_model_name.upper()}\nR² = {results[best_model_name]["r2"]:.4f}')
    ax.legend()
    ax.grid(True, alpha=0.3)
    ax.set_aspect('equal', adjustable='box')
    
    plt.tight_layout()
    plt.savefig(os.path.join(RESULTS_DIR, 'scatter_plot.png'), dpi=300, bbox_inches='tight')
    plt.close()
    
    print(f"visualizations saved to {RESULTS_DIR}/")


def create_summary_report(results, best_model_name):
    ###create evaluation summary report

    report_path = os.path.join(RESULTS_DIR, 'evaluation_report.txt')
    
    with open(report_path, 'w') as f:
        f.write("="*80 + "\n")
        f.write(f"WAVE HEIGHT PREDICTION EVALUATION REPORT\n")
        f.write(f"generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
        f.write("="*80 + "\n\n")
        
        f.write(f"TEST PERIOD: {TEST_YEAR}\n")
        f.write(f"MODELS EVALUATED: {len(results)}\n\n")
        
        f.write("MODEL PERFORMANCE:\n")
        f.write("-" * 50 + "\n")
        
        #sort by R2
        sorted_models = sorted(results.items(), key=lambda x: x[1]['r2'], reverse=True)
        
        for model_name, metrics in sorted_models:
            marker = " *** BEST ***" if model_name == best_model_name else ""
            f.write(f"{model_name.upper()}{marker}:\n")
            f.write(f"  RMSE: {metrics['rmse']:.4f} m\n")
            f.write(f"  MAE:  {metrics['mae']:.4f} m\n")
            f.write(f"  R²:   {metrics['r2']:.4f}\n")
            f.write(f"  MAPE: {metrics['mape']:.2f}%\n\n")
        
        best_metrics = results[best_model_name]
        f.write("KEY RESULTS:\n")
        f.write("-" * 20 + "\n")
        f.write(f"- best model: {best_model_name.upper()}\n")
        f.write(f"- prediction accuracy: R² = {best_metrics['r2']:.4f}\n")
        f.write(f"- average error: {best_metrics['mae']:.4f} meters\n")

    
    print(f"summary report: {report_path}")


def main():
    ###main evaluation pipeline
    print("SIMPLE MODEL EVALUATION")
    print("evaluating compatible models on 2024 test data")
    print("=" * 60)
    
    #load data
    test_data = load_test_data()
    
    #load compatible models
    models, scaler, feature_cols = load_compatible_models()
    
    if not models:
        print("no compatible models found")
        return
    
    #prepare features
    X_test, y_test, test_timestamps, test_stations = prepare_test_features(test_data, feature_cols, TARGET_COL)
    
    #evaluate models
    results, predictions, best_model_name = evaluate_models(models, scaler, X_test, y_test)
    
    #create visualizations
    print("\ncreating visualizations...")
    create_visualizations(y_test, predictions, test_timestamps, results, best_model_name)
    
    #save detailed results
    print("saving detailed results...")
    results_df = pd.DataFrame({
        'timestamp': test_timestamps,
        'actual': y_test.values,
        'station_id': test_stations.values if test_stations is not None else 'unknown'
    })
    
    for model_name, preds in predictions.items():
        results_df[f'pred_{model_name}'] = preds
        results_df[f'error_{model_name}'] = y_test.values - preds
    
    detailed_path = os.path.join(RESULTS_DIR, 'detailed_results.csv')
    results_df.to_csv(detailed_path, index=False)
    
    # create summary
    create_summary_report(results, best_model_name)
    
    print(f"\n{'='*60}")
    print("EVALUATION COMPLETE!")
    print(f"best model: {best_model_name.upper()}")
    print(f"R²: {results[best_model_name]['r2']:.4f}")
    print(f"RMSE: {results[best_model_name]['rmse']:.4f} m")
    print(f"Results: {RESULTS_DIR}/")
    print(f"{'='*60}")


if __name__ == "__main__":
    main()