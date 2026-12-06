#!/usr/bin/env python3

"""
4_exploratory_analysis.py
comprehensive exploratory data analysis and hypothesis testing
"""

import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from scipy import stats
from scipy.stats import pearsonr
import statsmodels.api as sm
from statsmodels.stats.diagnostic import het_breuschpagan
from statsmodels.stats.stattools import durbin_watson
import warnings
warnings.filterwarnings('ignore')

#configuration
IMPUTED_DIR = "data/imputed"
IMPUTED_FILE = "imputed_combined_all_stations.csv"
RESULTS_DIR = "results"
EDA_DIR = "results/exploratory"
WAVE_COL = "wave_height_m"

try:
    import config
    IMPUTED_DIR = getattr(config, "IMPUTED_DIR", IMPUTED_DIR)
    IMPUTED_FILE = getattr(config, "IMPUTED_FILE", IMPUTED_FILE)
    RESULTS_DIR = getattr(config, "RESULTS_DIR", RESULTS_DIR)
    WAVE_COL = getattr(config, "WAVE_COL", WAVE_COL)
except ImportError:
    pass


def load_and_prepare_data():
    ###load imputed data and prepare for analysis

    data_path = os.path.join(IMPUTED_DIR, IMPUTED_FILE)
    if not os.path.exists(data_path):
        raise FileNotFoundError(f"imputed data not found: {data_path}. run script 3_impute_missing_data.py first")
    
    df = pd.read_csv(data_path, parse_dates=["timestamp"], index_col="timestamp")
    
    #add derived columns for analysis
    df['year'] = df.index.year
    df['month'] = df.index.month
    df['hour'] = df.index.hour
    df['season'] = df['month'].map({
        12: 'Winter', 1: 'Winter', 2: 'Winter',
        3: 'Spring', 4: 'Spring', 5: 'Spring',
        6: 'Summer', 7: 'Summer', 8: 'Summer',
        9: 'Fall', 10: 'Fall', 11: 'Fall'
    })
    
    print(f"loaded data: {len(df)} observations")
    print(f"date range: {df.index.min()} to {df.index.max()}")
    print(f"variables: {len(df.columns)}")
    
    if 'station_id' in df.columns:
        print(f"stations: {df['station_id'].nunique()} ({', '.join(map(str, df['station_id'].unique()))})")
    
    return df


def basic_descriptive_analysis(df):
    ###generate comprehensive descriptive statistics

    os.makedirs(EDA_DIR, exist_ok=True)
    
    print("\n" + "="*60)
    print("DESCRIPTIVE STATISTICS ANALYSIS")
    print("="*60)
    
    #focus on key oceanographic variables
    key_vars = [col for col in [WAVE_COL, 'wind_speed_mps', 'wind_dir_deg', 
                                'pressure_hpa', 'water_temp_c', 'air_temp_c'] 
                if col in df.columns]
    
    desc_stats = df[key_vars].describe()
    print("\ndescriptive statistics:")
    print(desc_stats.round(3))
    
    #testing for normality
    normality_results = {}
    for var in key_vars:
        data = df[var].dropna()
        if len(data) > 50:  #minimum sample size for meaningful test
            statistic, p_value = stats.shapiro(data.sample(min(5000, len(data))))
            normality_results[var] = {'statistic': statistic, 'p_value': p_value}
    
    print("\nnormality tests:")
    for var, result in normality_results.items():
        normal = "yes" if result['p_value'] > 0.05 else "no"
        print(f"  {var}: W={result['statistic']:.4f}, p={result['p_value']:.4f}, normal: {normal}")
    
    #creating distribution plots
    fig, axes = plt.subplots(2, 3, figsize=(18, 12))
    axes = axes.flatten()
    
    for i, var in enumerate(key_vars):
        if i < len(axes):
            data = df[var].dropna()
            axes[i].hist(data, bins=50, alpha=0.7, density=True)
            axes[i].set_title(f'{var} distribution')
            axes[i].set_xlabel(var)
            axes[i].set_ylabel('density')
            axes[i].grid(True, alpha=0.3)
    
    #remove empty subplots
    for i in range(len(key_vars), len(axes)):
        fig.delaxes(axes[i])
    
    plt.tight_layout()
    plt.savefig(os.path.join(EDA_DIR, 'variable_distributions.png'), dpi=300, bbox_inches='tight')
    plt.close()
    
    return desc_stats, normality_results


def correlation_analysis(df):
    ###analyze correlations between variables

    print("\n" + "="*60)
    print("CORRELATION ANALYSIS")
    print("="*60)
    
    #seelcting numeric variables for correlation analysis
    numeric_vars = df.select_dtypes(include=[np.number]).columns

    #removing derived time variables for cleaner analysis
    exclude_vars = ['year', 'month', 'hour']
    numeric_vars = [col for col in numeric_vars if col not in exclude_vars]
    
    if len(numeric_vars) < 2:
        print("insufficient numeric variables for correlation analysis")
        return None
    
    #calculate correlation matrices
    pearson_corr = df[numeric_vars].corr(method='pearson')
    spearman_corr = df[numeric_vars].corr(method='spearman')
    
    #focus on wave height correlations
    if WAVE_COL in numeric_vars:
        wave_correlations = pearson_corr[WAVE_COL].abs().sort_values(ascending=False)
        print(f"\nstrongest correlations with {WAVE_COL}:")
        for var, corr in wave_correlations.head(10).items():
            if var != WAVE_COL:
                print(f"  {var}: {corr:.3f}")
    
    #statistical significance testing for key correlations
    if WAVE_COL in numeric_vars and 'wind_speed_mps' in numeric_vars:

        #both columns together to handle missing values properly
        wind_wave_data = df[[WAVE_COL, 'wind_speed_mps']].dropna()
        
        if len(wind_wave_data) > 10:
            r, p = pearsonr(wind_wave_data[WAVE_COL], wind_wave_data['wind_speed_mps'])
            print(f"\nwave height vs wind speed: r={r:.3f}, p={p:.4f}")
            significant = "significant" if p < 0.05 else "not significant"
            print(f"correlation is {significant} at α=0.05")
    
    #create correlation heatmap
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(20, 8))
    
    #selecting subset of variables for readable heatmap
    display_vars = numeric_vars[:15] if len(numeric_vars) > 15 else numeric_vars
    
    sns.heatmap(pearson_corr.loc[display_vars, display_vars], 
                annot=True, cmap='coolwarm', center=0, 
                square=True, ax=ax1, fmt='.2f')
    ax1.set_title('Pearson Correlation Matrix')
    
    sns.heatmap(spearman_corr.loc[display_vars, display_vars], 
                annot=True, cmap='coolwarm', center=0, 
                square=True, ax=ax2, fmt='.2f')
    ax2.set_title('Spearman Correlation Matrix')
    
    plt.tight_layout()
    plt.savefig(os.path.join(EDA_DIR, 'correlation_analysis.png'), dpi=300, bbox_inches='tight')
    plt.close()
    
    return pearson_corr, spearman_corr


def temporal_pattern_analysis(df):
    ###analyze temporal patterns and seasonality

    print("\n" + "="*60)
    print("TEMPORAL PATTERN ANALYSIS")
    print("="*60)
    
    if WAVE_COL not in df.columns:
        print(f"wave height column {WAVE_COL} not found")
        return None
    
    #monthly patterns
    monthly_stats = df.groupby('month')[WAVE_COL].agg(['mean', 'std', 'count'])
    monthly_stats['se'] = monthly_stats['std'] / np.sqrt(monthly_stats['count'])
    
    # test for seasonal differences
    seasonal_groups = [df[df['season'] == season][WAVE_COL].dropna() 
                      for season in ['Winter', 'Spring', 'Summer', 'Fall']]
    
    #remove empty groups
    seasonal_groups = [group for group in seasonal_groups if len(group) > 0]
    
    if len(seasonal_groups) >= 2:
        f_stat, p_value = stats.f_oneway(*seasonal_groups)
        print(f"seasonal differences (ANOVA): F={f_stat:.3f}, p={p_value:.4f}")
        significant = "significant" if p_value < 0.05 else "not significant"
        print(f"seasonal effect is {significant} at α=0.05")
    
    #hourly patterns
    hourly_stats = df.groupby('hour')[WAVE_COL].agg(['mean', 'std'])
    
    #create temporal plots
    fig, axes = plt.subplots(2, 2, figsize=(16, 12))
    
    #monthly patterns
    axes[0,0].bar(monthly_stats.index, monthly_stats['mean'], 
                  yerr=monthly_stats['se'], capsize=5, alpha=0.7)
    axes[0,0].set_title('Average Wave Height by Month (±SE)')
    axes[0,0].set_xlabel('Month')
    axes[0,0].set_ylabel('Wave Height (m)')
    axes[0,0].set_xticks(range(1, 13))
    
    #seasonal boxplot
    if len(seasonal_groups) > 1:
        sns.boxplot(data=df, x='season', y=WAVE_COL, ax=axes[0,1])
        axes[0,1].set_title(f'Seasonal Wave Height Distribution\nANOVA p={p_value:.4f}')
    
    #hourly patterns
    axes[1,0].plot(hourly_stats.index, hourly_stats['mean'], marker='o')
    axes[1,0].fill_between(hourly_stats.index, 
                           hourly_stats['mean'] - hourly_stats['std'],
                           hourly_stats['mean'] + hourly_stats['std'], 
                           alpha=0.3)
    axes[1,0].set_title('Average Wave Height by Hour (±SD)')
    axes[1,0].set_xlabel('Hour of Day')
    axes[1,0].set_ylabel('Wave Height (m)')
    axes[1,0].grid(True, alpha=0.3)
    
    #time series plot
    if len(df) > 0:
        #sample data for plotting if too large
        plot_data = df.resample('D')[WAVE_COL].mean() if len(df) > 10000 else df[WAVE_COL]
        axes[1,1].plot(plot_data.index, plot_data.values, alpha=0.7, linewidth=0.5)
        axes[1,1].set_title('Wave Height Time Series')
        axes[1,1].set_xlabel('Date')
        axes[1,1].set_ylabel('Wave Height (m)')
        axes[1,1].tick_params(axis='x', rotation=45)
    
    plt.tight_layout()
    plt.savefig(os.path.join(EDA_DIR, 'temporal_patterns.png'), dpi=300, bbox_inches='tight')
    plt.close()
    
    return monthly_stats, hourly_stats


def geographic_analysis(df):
    ###analyze differences between stations

    if 'station_id' not in df.columns:
        print("\nno station information available for geographic analysis")
        return None
    
    print("\n" + "="*60)
    print("GEOGRAPHIC ANALYSIS")
    print("="*60)
    
    stations = df['station_id'].unique()
    if len(stations) < 2:
        print("only one station available, skipping geographic analysis")
        return None
    
    print(f"analyzing {len(stations)} stations: {', '.join(map(str, stations))}")
    
    #station statistics
    station_stats = df.groupby('station_id')[WAVE_COL].agg(['mean', 'std', 'count', 'max'])
    station_stats['cv'] = station_stats['std'] / station_stats['mean']  #variation coefficietn
    print("\nstation characteristics:")
    print(station_stats.round(3))
    
    # test for differences between stations
    station_groups = [df[df['station_id'] == station][WAVE_COL].dropna() 
                     for station in stations]
    station_groups = [group for group in station_groups if len(group) > 10]
    
    if len(station_groups) >= 2:
        f_stat, p_value = stats.f_oneway(*station_groups)
        print(f"\nstation differences (ANOVA): F={f_stat:.3f}, p={p_value:.4f}")
        significant = "significant" if p_value < 0.05 else "not significant"
        print(f"inter-station differences are {significant} at α=0.05")
    
    #create station comparison plots
    fig, axes = plt.subplots(2, 2, figsize=(16, 12))
    
    #station boxplot
    sns.boxplot(data=df, x='station_id', y=WAVE_COL, ax=axes[0,0])
    axes[0,0].set_title('Wave Height Distribution by Station')
    axes[0,0].tick_params(axis='x', rotation=45)
    
    #station statistics bar plot
    axes[0,1].bar(station_stats.index, station_stats['mean'], 
                  yerr=station_stats['std'], capsize=5, alpha=0.7)
    axes[0,1].set_title('Mean Wave Height by Station (±SD)')
    axes[0,1].set_ylabel('Wave Height (m)')
    axes[0,1].tick_params(axis='x', rotation=45)
    
    #coefficient of variation
    axes[1,0].bar(station_stats.index, station_stats['cv'], alpha=0.7)
    axes[1,0].set_title('Wave Height Variability by Station (CV)')
    axes[1,0].set_ylabel('Coefficient of Variation')
    axes[1,0].tick_params(axis='x', rotation=45)
    
    #max wave heights
    axes[1,1].bar(station_stats.index, station_stats['max'], alpha=0.7)
    axes[1,1].set_title('Maximum Wave Height by Station')
    axes[1,1].set_ylabel('Max Wave Height (m)')
    axes[1,1].tick_params(axis='x', rotation=45)
    
    plt.tight_layout()
    plt.savefig(os.path.join(EDA_DIR, 'geographic_analysis.png'), dpi=300, bbox_inches='tight')
    plt.close()
    
    return station_stats


def hypothesis_testing(df):
    ###conduct formal hypothesis tests for oceanographic relationships

    print("\n" + "="*60)
    print("HYPOTHESIS TESTING")
    print("="*60)
    
    results = {}
    
    #hypothesis 1: wind speed affects wave height
    if 'wind_speed_mps' in df.columns and WAVE_COL in df.columns:
        print("\nhypothesis 1: wind speed positively correlates with wave height")
        
        # Prepare data
        wind_wave_data = df[['wind_speed_mps', WAVE_COL]].dropna()
        
        if len(wind_wave_data) > 30:
            X = wind_wave_data['wind_speed_mps']
            y = wind_wave_data[WAVE_COL]
            
            # Linear regression
            X_with_const = sm.add_constant(X)
            model = sm.OLS(y, X_with_const).fit()
            
            print(f"  regression coefficient: {model.params[1]:.4f}")
            print(f"  p-value: {model.pvalues[1]:.4f}")
            print(f"  r-squared: {model.rsquared:.4f}")
            
            #test assumptions
            residuals = model.resid
            bp_result = het_breuschpagan(residuals, X_with_const)
            bp_pvalue = bp_result[1]  #extract p-value from result tuple
            dw_stat = durbin_watson(residuals)
            
            print(f"  homoscedasticity (Breusch-Pagan p-value): {bp_pvalue:.4f}")
            print(f"  autocorrelation (Durbin-Watson): {dw_stat:.4f}")
            
            results['wind_wave_regression'] = {
                'coefficient': model.params[1],
                'p_value': model.pvalues[1],
                'r_squared': model.rsquared,
                'significant': model.pvalues[1] < 0.05
            }
    
    #hypothesis 2: atmospheric pressure affects wave conditions
    if 'pressure_hpa' in df.columns and WAVE_COL in df.columns:
        print("\nhypothesis 2: lower atmospheric pressure associated with higher waves")
        
        pressure_wave_data = df[['pressure_hpa', WAVE_COL]].dropna()
        
        if len(pressure_wave_data) > 30:
            r, p = pearsonr(pressure_wave_data['pressure_hpa'], 
                           pressure_wave_data[WAVE_COL])
            
            print(f"  correlation coefficient: {r:.4f}")
            print(f"  p-value: {p:.4f}")
            
            # test if correlation is significantly negative
            significant_negative = (p < 0.05) and (r < 0)
            print(f"  significantly negative correlation: {significant_negative}")
            
            results['pressure_wave_correlation'] = {
                'correlation': r,
                'p_value': p,
                'significant_negative': significant_negative
            }
    
    #hypothesis 3: temperature differences affect wave patterns
    if 'water_temp_c' in df.columns and 'air_temp_c' in df.columns and WAVE_COL in df.columns:
        print("\nhypothesis 3: temperature differences affect wave patterns")
        
        temp_data = df[['water_temp_c', 'air_temp_c', WAVE_COL]].dropna()
        
        if len(temp_data) > 30:
            temp_data['temp_diff'] = temp_data['air_temp_c'] - temp_data['water_temp_c']
            
            r, p = pearsonr(temp_data['temp_diff'], temp_data[WAVE_COL])
            
            print(f"  temperature difference vs wave height correlation: {r:.4f}")
            print(f"  p-value: {p:.4f}")
            
            results['temp_diff_correlation'] = {
                'correlation': r,
                'p_value': p,
                'significant': p < 0.05
            }
    
    return results


def generate_comprehensive_report(df, desc_stats, correlations, temporal_stats, 
                                geographic_stats, hypothesis_results):

    report_path = os.path.join(EDA_DIR, 'exploratory_analysis_report.txt')
    
    with open(report_path, 'w') as f:
        f.write("COMPREHENSIVE EXPLORATORY DATA ANALYSIS REPORT\n")
        f.write("="*70 + "\n\n")
        
        f.write("DATASET OVERVIEW:\n")
        f.write("-" * 20 + "\n")
        f.write(f"total observations: {len(df):,}\n")
        f.write(f"variables: {len(df.columns)}\n")
        f.write(f"date range: {df.index.min()} to {df.index.max()}\n")
        if 'station_id' in df.columns:
            f.write(f"stations: {df['station_id'].nunique()}\n")
        f.write(f"missing data: {df.isnull().sum().sum():,} values\n\n")
        
        f.write("KEY FINDINGS:\n")
        f.write("-" * 15 + "\n")
        
        ##wave height summary
        if WAVE_COL in df.columns:
            wave_data = df[WAVE_COL].dropna()
            f.write(f"wave Height Statistics:\n")
            f.write(f"  mean: {wave_data.mean():.2f} m\n")
            f.write(f"  median: {wave_data.median():.2f} m\n")
            f.write(f"  standard deviation: {wave_data.std():.2f} m\n")
            f.write(f"  maximum: {wave_data.max():.2f} m\n")
            f.write(f"  95th percentile: {wave_data.quantile(0.95):.2f} m\n\n")
        
        #temporal patterns
        if temporal_stats:
            monthly_stats = temporal_stats[0]
            highest_month = monthly_stats['mean'].idxmax()
            lowest_month = monthly_stats['mean'].idxmin()
            f.write(f"temporal Patterns:\n")
            f.write(f"  highest waves typically in month: {highest_month}\n")
            f.write(f"  lowest waves typically in month: {lowest_month}\n")
            f.write(f"  seasonal variation significant: See ANOVA results\n\n")
        
        #geographic patterns
        if geographic_stats is not None:
            highest_station = geographic_stats['mean'].idxmax()
            most_variable = geographic_stats['cv'].idxmax()
            f.write(f"geographic Patterns:\n")
            f.write(f"  highest average waves: station {highest_station}\n")
            f.write(f"  most variable conditions: station {most_variable}\n\n")
        
        #hypothesis test results
        if hypothesis_results:
            f.write("HYPOTHESIS TEST RESULTS:\n")
            f.write("-" * 25 + "\n")
            
            if 'wind_wave_regression' in hypothesis_results:
                result = hypothesis_results['wind_wave_regression']
                f.write(f"wind-wave relationship:\n")
                f.write(f"  coefficient: {result['coefficient']:.4f}\n")
                f.write(f"  p-value: {result['p_value']:.4f}\n")
                f.write(f"  significant: {result['significant']}\n\n")
            
            if 'pressure_wave_correlation' in hypothesis_results:
                result = hypothesis_results['pressure_wave_correlation']
                f.write(f"pressure-Wave Relationship:\n")
                f.write(f"  correlation: {result['correlation']:.4f}\n")
                f.write(f"  p-value: {result['p_value']:.4f}\n")
                f.write(f"  significantly negative: {result['significant_negative']}\n\n")
    
    print(f"\ncomprehensive report saved to: {report_path}")


def main():
    ###main exploratory analysis pipeline

    print("COMPREHENSIVE EXPLORATORY DATA ANALYSIS")
    
    #load data
    df = load_and_prepare_data()
    
    #descriptive analysis
    desc_stats, normality_results = basic_descriptive_analysis(df)
    
    #correlation analysis
    correlations = correlation_analysis(df)
    
    #temporal analysis
    temporal_stats = temporal_pattern_analysis(df)
    
    #geographic analysis
    geographic_stats = geographic_analysis(df)
    
    #hypothesis testing
    hypothesis_results = hypothesis_testing(df)
    
    #generate comprehensive report
    generate_comprehensive_report(df, desc_stats, correlations, temporal_stats, 
                                geographic_stats, hypothesis_results)
    
    print(f"\nexploratory analysis complete!")
    print(f"results saved to: {EDA_DIR}/")
    print("\nfiles generated:")
    print("- variable_distributions.png")
    print("- correlation_analysis.png") 
    print("- temporal_patterns.png")
    print("- geographic_analysis.png")
    print("- exploratory_analysis_report.txt")


if __name__ == "__main__":
    main()