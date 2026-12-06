#!/usr/bin/env python3
"""
8_advanced_analysis_fixed.py
advanced statistical analysis
"""

import os
import pickle
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.inspection import permutation_importance
from sklearn.model_selection import cross_val_score, TimeSeriesSplit
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
from scipy import stats
import warnings
warnings.filterwarnings('ignore')

#configuration
PROCESSED_DIR = "data/processed"
PROCESSED_FILE = "analysis_ready.csv"
MODELS_DIR = "models"
RESULTS_DIR = "results"
ADVANCED_DIR = "results/advanced"
WAVE_COL = "wave_height_m"
TARGET_COL = "wave_height_m_t_plus_1h"

def load_data_and_models():
    ###load processed data and best model
    
    #load data
    data_path = os.path.join(PROCESSED_DIR, PROCESSED_FILE)
    df = pd.read_csv(data_path, parse_dates=["timestamp"], index_col="timestamp")
    df['year'] = df.index.year
    df['month'] = df.index.month
    df['season'] = df['month'].map({12: 'Winter', 1: 'Winter', 2: 'Winter',
                                   3: 'Spring', 4: 'Spring', 5: 'Spring',
                                   6: 'Summer', 7: 'Summer', 8: 'Summer',
                                   9: 'Fall', 10: 'Fall', 11: 'Fall'})
    
    #load model comparison to find best model
    comparison_path = os.path.join(MODELS_DIR, "model_comparison.csv")
    comparison = pd.read_csv(comparison_path, index_col=0)
    best_model_name = comparison['rmse'].idxmin()
    
    #load best model and preprocessing
    model_path = os.path.join(MODELS_DIR, f"{best_model_name}_model.pkl")
    with open(model_path, 'rb') as f:
        best_model = pickle.load(f)
    
    with open(os.path.join(MODELS_DIR, "scaler.pkl"), 'rb') as f:
        scaler = pickle.load(f)
    
    with open(os.path.join(MODELS_DIR, "feature_columns.pkl"), 'rb') as f:
        feature_cols = pickle.load(f)
    
    return df, best_model, scaler, feature_cols, best_model_name


def analyze_seasonal_patterns(df):
    ###annalyze seasonal patterns using statistical methods
    os.makedirs(ADVANCED_DIR, exist_ok=True)
    
    fig, axes = plt.subplots(2, 2, figsize=(15, 12))
    fig.suptitle('Seasonal Wave Height Patterns', fontsize=16)
    
    #monthly averages with statistical analysis
    monthly_stats = df.groupby('month')[WAVE_COL].agg(['mean', 'std', 'count'])
    monthly_stats['se'] = monthly_stats['std'] / np.sqrt(monthly_stats['count'])
    
    axes[0,0].bar(monthly_stats.index, monthly_stats['mean'], 
                  yerr=monthly_stats['se'], alpha=0.7, capsize=5)
    axes[0,0].set_title('Average Wave Height by Month (±SE)')
    axes[0,0].set_xlabel('Month')
    axes[0,0].set_ylabel('Wave Height (m)')
    axes[0,0].set_xticks(range(1, 13))
    
    #seasonal comparison with statistical testing
    seasons = ['Winter', 'Spring', 'Summer', 'Fall']
    seasonal_data = [df[df['season'] == season][WAVE_COL].dropna() for season in seasons]
    
    #perform ANOVA test
    f_stat, p_value = stats.f_oneway(*seasonal_data)
    
    sns.boxplot(data=df, x='season', y=WAVE_COL, ax=axes[0,1], order=seasons)
    axes[0,1].set_title(f'Wave Height by Season\nANOVA: F={f_stat:.2f}, p={p_value:.4f}')
    axes[0,1].set_ylabel('Wave Height (m)')
    
    #hourly patterns
    hourly_stats = df.groupby(df.index.hour)[WAVE_COL].mean()
    axes[1,0].plot(hourly_stats.index, hourly_stats.values, marker='o')
    axes[1,0].set_title('Average Wave Height by Hour of Day')
    axes[1,0].set_xlabel('Hour')
    axes[1,0].set_ylabel('Wave Height (m)')
    axes[1,0].set_xticks(range(0, 24, 4))
    axes[1,0].grid(True, alpha=0.3)
    
    #year over year comparison
    yearly_stats = df.groupby('year')[WAVE_COL].agg(['mean', 'std', 'count'])
    yearly_stats['se'] = yearly_stats['std'] / np.sqrt(yearly_stats['count'])
    
    x_pos = range(len(yearly_stats))
    axes[1,1].bar(x_pos, yearly_stats['mean'], yerr=yearly_stats['se'], 
                  alpha=0.7, capsize=5)
    axes[1,1].set_title('Average Wave Height by Year (±SE)')
    axes[1,1].set_xlabel('Year')
    axes[1,1].set_ylabel('Wave Height (m)')
    axes[1,1].set_xticks(x_pos)
    axes[1,1].set_xticklabels(yearly_stats.index)
    
    plt.tight_layout()
    plt.savefig(os.path.join(ADVANCED_DIR, 'seasonal_patterns.png'), dpi=300, bbox_inches='tight')
    plt.close()
    
    return monthly_stats, yearly_stats, p_value


def analyze_extreme_events(df):
    ###analyze extreme wave height events

    extreme_threshold = df[WAVE_COL].quantile(0.95)
    extreme_events = df[df[WAVE_COL] > extreme_threshold].copy()
    
    print(f"extreme event threshold (95th percentile): {extreme_threshold:.2f} m")
    print(f"number of extreme events: {len(extreme_events)}")
    print(f"percentage of extreme events: {len(extreme_events)/len(df)*100:.2f}%")
    
    #temmporal distribution of extreme events
    fig, axes = plt.subplots(2, 2, figsize=(15, 12))
    fig.suptitle(f'Extreme Wave Events Analysis (>{extreme_threshold:.2f}m)', fontsize=16)
    
    #monthly distribution
    monthly_extremes = extreme_events.groupby('month').size()
    expected_monthly = len(extreme_events) / 12
    
    chi2_stat, chi2_p = stats.chisquare(monthly_extremes.values)
    
    axes[0,0].bar(monthly_extremes.index, monthly_extremes.values, alpha=0.7)
    axes[0,0].axhline(y=expected_monthly, color='red', linestyle='--', 
                      label=f'Expected (uniform): {expected_monthly:.1f}')
    axes[0,0].set_title(f'Extreme Events by Month\nχ²={chi2_stat:.2f}, p={chi2_p:.4f}')
    axes[0,0].set_xlabel('Month')
    axes[0,0].set_ylabel('Number of Events')
    axes[0,0].set_xticks(range(1, 13))
    axes[0,0].legend()
    
    #seasonal distribution
    seasonal_extremes = extreme_events.groupby('season').size()
    axes[0,1].bar(seasonal_extremes.index, seasonal_extremes.values, alpha=0.7)
    axes[0,1].set_title('Extreme Events by Season')
    axes[0,1].set_ylabel('Number of Events')
    
    #hourly distribution
    hourly_extremes = extreme_events.groupby(extreme_events.index.hour).size()
    axes[1,0].bar(hourly_extremes.index, hourly_extremes.values, alpha=0.7)
    axes[1,0].set_title('Extreme Events by Hour')
    axes[1,0].set_xlabel('Hour of Day')
    axes[1,0].set_ylabel('Number of Events')
    
    #time series of extreme events
    extreme_events_daily = extreme_events.resample('D').size()
    axes[1,1].plot(extreme_events_daily.index, extreme_events_daily.values, alpha=0.7)
    axes[1,1].set_title('Daily Count of Extreme Events')
    axes[1,1].set_xlabel('Date')
    axes[1,1].set_ylabel('Events per Day')
    axes[1,1].tick_params(axis='x', rotation=45)
    
    plt.tight_layout()
    plt.savefig(os.path.join(ADVANCED_DIR, 'extreme_events.png'), dpi=300, bbox_inches='tight')
    plt.close()
    
    return extreme_events, extreme_threshold, chi2_p


def cross_validation_analysis(df, model, scaler, feature_cols, model_name):
    ###perform cross-validation analysis

    print("performing cross-validation analysis...")
    
    #prepare data
    train_data = df[df['year'].isin([2022, 2023])].copy()
    exclude_cols = ['station_id', 'year', 'month', 'season'] + [col for col in train_data.columns if col.startswith(WAVE_COL + '_t_plus_')]
    
    X = train_data[feature_cols].copy()
    y = train_data[TARGET_COL].copy()
    
    valid_idx = ~y.isna()
    X = X[valid_idx]
    y = y[valid_idx]
    X = X.fillna(X.median())
    
    #scale features
    X_scaled = scaler.transform(X)
    
    #time series cross-validation
    tscv = TimeSeriesSplit(n_splits=5)
    
    #callculate cross-validation scores
    cv_scores = cross_val_score(model, X_scaled, y, cv=tscv, scoring='neg_mean_squared_error')
    cv_rmse = np.sqrt(-cv_scores)
    
    print(f"cross-validation RMSE scores: {cv_rmse}")
    print(f"mean CV RMSE: {cv_rmse.mean():.4f} ± {cv_rmse.std():.4f}")
    
    #plot cross-validation results
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 6))
    
    #CV scores
    ax1.boxplot(cv_rmse)
    ax1.set_title(f'cross-validation RMSE scores\n{model_name.upper()}')
    ax1.set_ylabel('RMSE (m)')
    ax1.grid(True, alpha=0.3)
    
    #simple learning curve (using subset for speed)
    train_sizes = np.linspace(0.1, 1.0, 10)
    train_rmse = []
    val_rmse = []
    
    #smaller subset for learning curve
    subset_size = min(10000, len(X_scaled))
    X_subset = X_scaled[:subset_size]
    y_subset = y.iloc[:subset_size]
    
    for size in train_sizes:
        n_samples = int(size * len(X_subset))
        if n_samples < 100: #minimum samples
            continue
            
        X_train_subset = X_subset[:n_samples]
        y_train_subset = y_subset.iloc[:n_samples]
        
        #fit model on subset
        model.fit(X_train_subset, y_train_subset)
        
        #training score
        y_pred_train = model.predict(X_train_subset)
        train_rmse.append(np.sqrt(mean_squared_error(y_train_subset, y_pred_train)))
        
        #cvalidation score on remaining data
        if n_samples < len(X_subset):
            val_size = min(1000, len(X_subset) - n_samples)
            X_val = X_subset[n_samples:n_samples + val_size]
            y_val = y_subset.iloc[n_samples:n_samples + val_size]
            y_pred_val = model.predict(X_val)
            val_rmse.append(np.sqrt(mean_squared_error(y_val, y_pred_val)))
        else:
            val_rmse.append(train_rmse[-1])
    
    #plot learning curve
    if len(train_rmse) > 1:
        ax2.plot(train_sizes[:len(train_rmse)], train_rmse, 'o-', label='Training RMSE')
        ax2.plot(train_sizes[:len(val_rmse)], val_rmse, 'o-', label='Validation RMSE')
        ax2.set_xlabel('Training Set Size (fraction)')
        ax2.set_ylabel('RMSE (m)')
        ax2.set_title('Learning Curve')
        ax2.legend()
        ax2.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig(os.path.join(ADVANCED_DIR, 'cross_validation.png'), dpi=300, bbox_inches='tight')
    plt.close()
    
    return cv_rmse


def analyze_feature_importance(df, model, scaler, feature_cols, model_name):
   ###annalyze feature importance using permutation importance
    print("analyzing feature importance...")
    
    #prepare test data for feature importance
    test_data = df[df['year'] == 2024].copy()
    
    X_test = test_data[feature_cols].copy()
    y_test = test_data[TARGET_COL].copy()
    
    valid_idx = ~y_test.isna()
    X_test = X_test[valid_idx]
    y_test = y_test[valid_idx]
    X_test = X_test.fillna(X_test.median())
    
    # scale features
    X_test_scaled = scaler.transform(X_test)
    
    #smple subset for computational efficiency
    sample_size = min(1000, len(X_test_scaled))
    sample_idx = np.random.choice(len(X_test_scaled), sample_size, replace=False)
    
    #calculate permutation importance
    perm_importance = permutation_importance(
        model, X_test_scaled[sample_idx], y_test.iloc[sample_idx], 
        n_repeats=10, random_state=42, n_jobs=-1, scoring='neg_mean_squared_error'
    )
    
    #create feature importance dataframe
    importance_df = pd.DataFrame({
        'feature': feature_cols,
        'importance_mean': perm_importance.importances_mean,
        'importance_std': perm_importance.importances_std
    }).sort_values('importance_mean', ascending=False)
    
    #plot feature importance
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 8))
    
    #top 15 features
    top_features = importance_df.head(15)
    y_pos = range(len(top_features))
    ax1.barh(y_pos, top_features['importance_mean'], 
             xerr=top_features['importance_std'], alpha=0.7)
    ax1.set_yticks(y_pos)
    ax1.set_yticklabels(top_features['feature'])
    ax1.set_xlabel('Permutation Importance')
    ax1.set_title(f'Top 15 Feature Importance - {model_name.upper()}')
    ax1.invert_yaxis()
    
    #feature importance by category
    categories = {
        'current': [f for f in feature_cols if not any(x in f for x in ['roll', 'lag', 'diff', 'pctchg', 'sin', 'cos'])],
        'rolling': [f for f in feature_cols if 'roll' in f],
        'lag': [f for f in feature_cols if 'lag' in f],
        'temporal': [f for f in feature_cols if any(x in f for x in ['sin', 'cos', 'hour', 'dayof'])],
        'change': [f for f in feature_cols if any(x in f for x in ['diff', 'pctchg'])]
    }
    
    category_importance = {}
    for cat, features in categories.items():
        cat_features = [f for f in features if f in feature_cols]
        if cat_features:
            cat_importance = importance_df[importance_df['feature'].isin(cat_features)]['importance_mean'].sum()
            category_importance[cat] = cat_importance
    
    ax2.bar(category_importance.keys(), category_importance.values(), alpha=0.7)
    ax2.set_title('Feature Importance by Category')
    ax2.set_ylabel('Total Importance')
    ax2.tick_params(axis='x', rotation=45)
    
    plt.tight_layout()
    plt.savefig(os.path.join(ADVANCED_DIR, 'feature_importance.png'), dpi=300, bbox_inches='tight')
    plt.close()
    
    #save feature importance to CSV
    importance_df.to_csv(os.path.join(ADVANCED_DIR, 'feature_importance.csv'), index=False)
    
    return importance_df


def main():
    ###main advanced analysis pipeline

    print("loading data and models...")
    df, best_model, scaler, feature_cols, best_model_name = load_data_and_models()
    
    print("analyzing seasonal patterns...")
    monthly_stats, yearly_stats, seasonal_p = analyze_seasonal_patterns(df)
    
    print("analyzing extreme events...")
    extreme_events, extreme_threshold, extreme_p = analyze_extreme_events(df)
    
    print("performing cross-validation analysis...")
    cv_scores = cross_validation_analysis(df, best_model, scaler, feature_cols, best_model_name)
    
    print("analyzing feature importance...")
    importance_df = analyze_feature_importance(df, best_model, scaler, feature_cols, best_model_name)
    
    #create comprehensive report
    report_path = os.path.join(ADVANCED_DIR, 'advanced_analysis_report.txt')
    with open(report_path, 'w') as f:
        f.write("ADVANCED STATISTICAL ANALYSIS REPORT\n")
        f.write("="*50 + "\n\n")
        
        f.write("SEASONAL ANALYSIS:\n")
        f.write(f"- seasonal differences significant: p = {seasonal_p:.4f}\n")
        f.write(f"- highest waves month: {monthly_stats['mean'].idxmax()}\n")
        f.write(f"- lowest waves month: {monthly_stats['mean'].idxmin()}\n")
        f.write(f"- most variable month: {monthly_stats['std'].idxmax()}\n\n")
        
        f.write("EXTREME EVENTS:\n")
        f.write(f"- threshold (95th percentile): {extreme_threshold:.2f} m\n")
        f.write(f"- total extreme events: {len(extreme_events)}\n")
        f.write(f"- tonthly distribution significance: p = {extreme_p:.4f}\n\n")
        
        f.write("CROSS-VALIDATION:\n")
        f.write(f"- mean CV RMSE: {cv_scores.mean():.4f} ± {cv_scores.std():.4f}\n")
        f.write(f"- CV coefficient of variation: {cv_scores.std()/cv_scores.mean():.3f}\n\n")
        
        f.write("TOP 5 MOST IMPORTANT FEATURES:\n")
        for i, (_, row) in enumerate(importance_df.head(5).iterrows()):
            f.write(f"{i+1}. {row['feature']}: {row['importance_mean']:.4f}\n")
    
    print(f"\nadvanced analysis complete, results saved to {ADVANCED_DIR}/")


if __name__ == "__main__":
    main()