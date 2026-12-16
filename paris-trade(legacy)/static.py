"""
Pairs Trading Statistical Analysis Library for SAS PROC PYTHON
Non-interactive version with callable functions
"""

import pandas as pd
import numpy as np
import yfinance as yf
from datetime import datetime
import matplotlib
matplotlib.use('Agg')  # Non-interactive backend
import matplotlib.pyplot as plt
from statsmodels.tsa.stattools import adfuller, kpss, coint
from statsmodels.tsa.vector_ar.vecm import coint_johansen
from arch import arch_model
from scipy import stats
from scipy.stats import norm
import warnings
warnings.filterwarnings('ignore')


class KalmanFilter:
    """Kalman Filter for dynamic hedge ratio estimation"""
    
    def __init__(self, transition_matrices, observation_matrices, 
                 initial_state_mean, initial_state_covariance,
                 transition_covariance, observation_covariance):
        self.transition_matrices = transition_matrices
        self.observation_matrices = observation_matrices
        self.transition_covariance = transition_covariance
        self.observation_covariance = observation_covariance
        self.state_mean = initial_state_mean
        self.state_covariance = initial_state_covariance
        
    def filter(self, observations):
        n = len(observations)
        state_means = np.zeros((n, len(self.state_mean)))
        state_covariances = np.zeros((n, len(self.state_mean), len(self.state_mean)))
        
        for t in range(n):
            # Predict
            state_mean_pred = self.transition_matrices @ self.state_mean
            state_cov_pred = (self.transition_matrices @ self.state_covariance @ 
                             self.transition_matrices.T + self.transition_covariance)
            
            # Update
            residual = observations[t] - self.observation_matrices @ state_mean_pred
            residual_cov = (self.observation_matrices @ state_cov_pred @ 
                           self.observation_matrices.T + self.observation_covariance)
            
            kalman_gain = state_cov_pred @ self.observation_matrices.T @ np.linalg.inv(residual_cov)
            
            self.state_mean = state_mean_pred + kalman_gain @ residual
            self.state_covariance = state_cov_pred - kalman_gain @ self.observation_matrices @ state_cov_pred
            
            state_means[t] = self.state_mean
            state_covariances[t] = self.state_covariance
            
        return state_means, state_covariances


def adf_test(series, threshold=0.05):
    """Augmented Dickey-Fuller test for stationarity"""
    if isinstance(series, pd.DataFrame):
        series = series.iloc[:, 0]
    series_clean = series.dropna()
    
    if hasattr(series_clean, 'values'):
        series_clean = series_clean.values.flatten()
    
    result = adfuller(series_clean)
    return {
        'test_name': 'ADF',
        'statistic': result[0],
        'p_value': result[1],
        'critical_values': result[4],
        'passed': result[1] < threshold
    }


def kpss_test(series, threshold=0.05):
    """KPSS test for stationarity"""
    if isinstance(series, pd.DataFrame):
        series = series.iloc[:, 0]
    series_clean = series.dropna()
    
    if hasattr(series_clean, 'values'):
        series_clean = series_clean.values.flatten()
    
    result = kpss(series_clean, regression='c')
    return {
        'test_name': 'KPSS',
        'statistic': result[0],
        'p_value': result[1],
        'critical_values': result[3],
        'passed': result[1] > threshold
    }


def engle_granger_test(y, x, threshold=0.05):
    """Engle-Granger cointegration test"""
    if isinstance(y, pd.DataFrame):
        y = y.iloc[:, 0]
    if isinstance(x, pd.DataFrame):
        x = x.iloc[:, 0]
    
    result = coint(y, x)
    return {
        'test_name': 'Engle-Granger',
        'statistic': result[0],
        'p_value': result[1],
        'critical_values': result[2],
        'passed': result[1] < threshold
    }


def johansen_test(data, threshold=0.05):
    """Johansen cointegration test"""
    result = coint_johansen(data, det_order=0, k_ar_diff=1)
    trace_stat = result.lr1[0]
    critical_value = result.cvt[0, 1]  # 5% critical value
    return {
        'test_name': 'Johansen',
        'trace_statistic': trace_stat,
        'critical_value': critical_value,
        'max_eig_statistic': result.lr2[0],
        'passed': trace_stat > critical_value
    }


def variance_ratio_test(series, lag=2, threshold=0.05):
    """Variance ratio test for random walk hypothesis"""
    if isinstance(series, pd.DataFrame):
        series = series.iloc[:, 0]
    
    series = series.dropna()
    
    if hasattr(series, 'values'):
        series = series.values.flatten()
    
    n = len(series)
    mu = np.mean(series)
    
    var_1 = np.var(series - mu, ddof=1)
    var_lag = np.var(series[lag:] - series[:-lag], ddof=1) / lag
    
    vr = var_lag / var_1
    
    # Asymptotic standard error
    se = np.sqrt(2 * (2 * lag - 1) * (lag - 1) / (3 * lag * n))
    z_stat = (vr - 1) / se
    p_value = 2 * (1 - norm.cdf(abs(z_stat)))
    
    return {
        'test_name': 'Variance Ratio',
        'variance_ratio': vr,
        'z_statistic': z_stat,
        'p_value': p_value,
        'passed': abs(vr - 1) < 0.5 and p_value < threshold
    }


def run_all_statistical_tests(y, x, thresholds=None):
    """Run all statistical tests on a pair"""
    if thresholds is None:
        thresholds = {
            'adf': 0.05,
            'kpss': 0.05,
            'engle_granger': 0.05,
            'johansen': 0.05,
            'variance_ratio': 0.05
        }
    
    results = {}
    
    # Ensure 1D series
    if isinstance(y, pd.DataFrame):
        y = y.iloc[:, 0]
    if isinstance(x, pd.DataFrame):
        x = x.iloc[:, 0]
    
    # Calculate spread
    spread = y - x
    if isinstance(spread, pd.DataFrame):
        spread = spread.iloc[:, 0]
    
    # Run tests
    results['adf'] = adf_test(spread, thresholds['adf'])
    results['kpss'] = kpss_test(spread, thresholds['kpss'])
    results['engle_granger'] = engle_granger_test(y, x, thresholds['engle_granger'])
    
    # Johansen test needs DataFrame
    data = pd.DataFrame({'y': y, 'x': x}).dropna()
    results['johansen'] = johansen_test(data, thresholds['johansen'])
    results['variance_ratio'] = variance_ratio_test(spread, threshold=thresholds['variance_ratio'])
    
    return results


def apply_kalman_filter(y, x):
    """Apply Kalman filter for dynamic hedge ratio estimation"""
    # Clean data
    y_clean = y.dropna()
    x_clean = x.dropna()
    common_idx = y_clean.index.intersection(x_clean.index)
    y_clean = y_clean.loc[common_idx]
    x_clean = x_clean.loc[common_idx]
    
    # Create observations matrix
    observations = np.column_stack([y_clean.values, x_clean.values])
    
    # Initialize Kalman Filter
    delta = 1e-5
    transition_matrices = np.eye(2)
    observation_matrices = np.array([[1, 0], [0, 1]])
    initial_state_mean = np.array([0, 1])
    initial_state_covariance = np.eye(2)
    transition_covariance = delta * np.eye(2)
    observation_covariance = np.eye(2)
    
    kf = KalmanFilter(
        transition_matrices, observation_matrices,
        initial_state_mean, initial_state_covariance,
        transition_covariance, observation_covariance
    )
    
    state_means, _ = kf.filter(observations)
    
    # Calculate spread and z-score
    hedge_ratios = state_means[:, 1]
    spread = y_clean.values - hedge_ratios * x_clean.values
    
    # Rolling z-score (30-period window)
    z_scores = np.zeros_like(spread)
    window = 30
    for i in range(len(spread)):
        start_idx = max(0, i - window + 1)
        window_spread = spread[start_idx:i+1]
        z_scores[i] = (spread[i] - np.mean(window_spread)) / np.std(window_spread)
    
    return (
        pd.Series(spread, index=common_idx, name='spread'),
        pd.Series(z_scores, index=common_idx, name='z_score'),
        pd.Series(hedge_ratios, index=common_idx, name='hedge_ratio')
    )


def fit_copula(u, v):
    """Fit Gaussian copula and calculate tail probabilities"""
    from scipy.stats import kendalltau
    
    tau = kendalltau(u, v)[0]
    rho = np.sin(tau * np.pi / 2)
    
    # Transform to uniform
    u_rank = stats.rankdata(u) / (len(u) + 1)
    v_rank = stats.rankdata(v) / (len(v) + 1)
    
    # Tail probabilities
    threshold = 0.05
    lower_tail = np.mean((u_rank < threshold) & (v_rank < threshold))
    upper_tail = np.mean((u_rank > 1 - threshold) & (v_rank > 1 - threshold))
    
    return {
        'correlation': rho,
        'lower_tail_prob': lower_tail,
        'upper_tail_prob': upper_tail
    }


def fit_garch_model(returns, n_simulations=1000, n_periods=30):
    """Fit GARCH(1,1) model and simulate future paths"""
    try:
        # Clean data
        if isinstance(returns, pd.DataFrame):
            returns = returns.iloc[:, 0].values
        elif isinstance(returns, pd.Series):
            returns = returns.values
        
        returns = np.array(returns).flatten()
        returns = returns[np.isfinite(returns)]
        
        if len(returns) < 50:
            return None, {'error': f'Insufficient data: {len(returns)} points'}
        
        if np.std(returns) < 1e-10:
            return None, {'error': 'Zero variance in returns'}
        
        # Scale if needed
        if np.abs(returns).mean() < 0.01:
            returns = returns * 100
        
        # Fit GARCH(1,1)
        model = arch_model(returns, vol='Garch', p=1, q=1, mean='Zero', rescale=True)
        fitted = model.fit(disp='off', show_warning=False)
        
        # Get conditional volatility
        cond_vol = fitted.conditional_volatility
        last_vol = cond_vol.iloc[-1] if isinstance(cond_vol, pd.Series) else cond_vol[-1]
        
        # Manual simulation using fitted parameters
        alpha = fitted.params.get('alpha[1]', 0.1)
        beta = fitted.params.get('beta[1]', 0.85)
        omega = fitted.params.get('omega', 0.01)
        
        simulated_returns = np.zeros((n_periods, n_simulations))
        h = np.ones(n_simulations) * last_vol ** 2
        
        for t in range(n_periods):
            z = np.random.standard_normal(n_simulations)
            simulated_returns[t, :] = np.sqrt(h) * z
            h = omega + alpha * simulated_returns[t, :] ** 2 + beta * h
        
        # Calculate VaR
        final_returns = simulated_returns[-1, :]
        var_95 = np.percentile(final_returns, 5)
        var_99 = np.percentile(final_returns, 1)
        
        return simulated_returns, {
            'var_95': var_95,
            'var_99': var_99,
            'volatility': last_vol,
            'alpha': alpha,
            'beta': beta,
            'omega': omega
        }
        
    except Exception as e:
        return None, {'error': str(e)}


def download_data(tickers, start_date, end_date):
    """Download data from Yahoo Finance"""
    data = {}
    for ticker in tickers:
        try:
            df = yf.download(ticker, start=start_date, end=end_date, progress=False)
            if not df.empty:
                if 'Adj Close' in df.columns:
                    price_col = 'Adj Close'
                elif 'Close' in df.columns:
                    price_col = 'Close'
                else:
                    continue
                
                series = df[price_col]
                if isinstance(series, pd.DataFrame):
                    series = series.iloc[:, 0]
                
                # Calculate percentage change
                change = series.pct_change().dropna()
                data[f"{ticker}_PC"] = change
                
        except Exception as e:
            print(f"Warning: Could not load {ticker}: {str(e)}")
    
    return data


def load_csv_data(filepath, date_col=None):
    """Load data from CSV file"""
    try:
        df = pd.read_csv(filepath)
        
        # Identify date column
        if date_col is None:
            for col in df.columns:
                if 'date' in col.lower() or 'time' in col.lower():
                    date_col = col
                    break
        
        if date_col is None:
            date_col = df.columns[0]
        
        # Parse dates
        df[date_col] = pd.to_datetime(df[date_col], errors='coerce')
        df = df.dropna(subset=[date_col])
        df.set_index(date_col, inplace=True)
        df = df.sort_index()
        
        result = {}
        for col in df.columns:
            if df[col].dtype in [np.float64, np.float32, np.int64, np.int32]:
                change = df[col].pct_change().dropna()
                result[f"{col}_PC"] = change
        
        return result
    except Exception as e:
        print(f"Error loading CSV: {str(e)}")
        return {}


def create_test_summary_plot(test_results, pair_name, output_path):
    """Create bar chart of test results"""
    fig, ax = plt.subplots(figsize=(10, 6))
    
    tests = ['adf', 'kpss', 'engle_granger', 'johansen', 'variance_ratio']
    test_labels = ['ADF', 'KPSS', 'Engle-Granger', 'Johansen', 'Variance Ratio']
    
    passed = [1 if test_results[t]['passed'] else 0 for t in tests]
    colors = ['green' if p else 'red' for p in passed]
    
    ax.bar(test_labels, passed, color=colors, alpha=0.6)
    ax.set_ylim([0, 1.2])
    ax.set_ylabel('Pass (1) / Fail (0)')
    ax.set_title(f'Statistical Test Results: {pair_name}')
    ax.grid(True, alpha=0.3)
    
    # Add p-values as text
    for i, test in enumerate(tests):
        if 'p_value' in test_results[test]:
            ax.text(i, 0.5, f"p={test_results[test]['p_value']:.4f}", 
                   ha='center', va='center', fontsize=9, fontweight='bold')
    
    plt.tight_layout()
    plt.savefig(output_path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"Saved test summary to {output_path}")


def create_time_series_plot(data1, data2, label1, label2, output_path):
    """Create time series comparison plot"""
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(12, 8))
    
    # Cumulative returns
    cum1 = (1 + data1).cumprod()
    cum2 = (1 + data2).cumprod()
    
    ax1.plot(cum1.index, cum1.values, label=label1, linewidth=2)
    ax1.plot(cum2.index, cum2.values, label=label2, linewidth=2)
    ax1.set_ylabel('Cumulative Return')
    ax1.set_title('Cumulative Returns')
    ax1.legend()
    ax1.grid(True, alpha=0.3)
    
    # Daily returns
    ax2.plot(data1.index, data1.values, label=label1, alpha=0.7)
    ax2.plot(data2.index, data2.values, label=label2, alpha=0.7)
    ax2.set_xlabel('Date')
    ax2.set_ylabel('Daily Return')
    ax2.set_title('Daily Returns')
    ax2.legend()
    ax2.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig(output_path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"Saved time series plot to {output_path}")


def create_spread_zscore_plot(spread, z_score, output_path):
    """Create spread and z-score plots"""
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(12, 8))
    
    # Spread
    ax1.plot(spread.index, spread.values, linewidth=1.5, color='navy')
    ax1.axhline(y=spread.mean(), color='red', linestyle='--', label='Mean')
    ax1.fill_between(spread.index, 
                     spread.mean() - 2*spread.std(),
                     spread.mean() + 2*spread.std(),
                     alpha=0.2, color='gray', label='±2σ')
    ax1.set_ylabel('Spread Value')
    ax1.set_title('Kalman-Filtered Spread')
    ax1.legend()
    ax1.grid(True, alpha=0.3)
    
    # Z-score
    ax2.plot(z_score.index, z_score.values, linewidth=1.5, color='darkblue')
    ax2.axhline(y=2, color='red', linestyle='--', label='Entry/Exit')
    ax2.axhline(y=-2, color='red', linestyle='--')
    ax2.axhline(y=0, color='gray', linestyle=':', alpha=0.5)
    ax2.fill_between(z_score.index, 2, 10, alpha=0.2, color='red', label='Overbought')
    ax2.fill_between(z_score.index, -10, -2, alpha=0.2, color='green', label='Oversold')
    ax2.set_xlabel('Date')
    ax2.set_ylabel('Z-Score')
    ax2.set_title('Z-Score Trading Signals')
    ax2.set_ylim([-4, 4])
    ax2.legend()
    ax2.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig(output_path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"Saved spread/z-score plot to {output_path}")


def create_garch_simulation_plot(simulated_paths, last_date, freq='D', output_path=None):
    """Create GARCH simulation plot"""
    fig, ax = plt.subplots(figsize=(12, 6))
    
    n_periods = simulated_paths.shape[0]
    
    # Generate time axis
    if freq == 'D':
        future_dates = pd.date_range(start=last_date, periods=n_periods+1, freq='D')[1:]
    elif freq == 'W':
        future_dates = pd.date_range(start=last_date, periods=n_periods+1, freq='W')[1:]
    else:
        future_dates = range(1, n_periods + 1)
    
    # Plot subset of paths
    n_display = min(100, simulated_paths.shape[1])
    for i in range(n_display):
        ax.plot(future_dates, simulated_paths[:, i], 
               color='lightblue', alpha=0.3, linewidth=0.5)
    
    # Mean path
    mean_path = simulated_paths.mean(axis=1)
    ax.plot(future_dates, mean_path, color='red', linewidth=2.5, label='Mean Path')
    
    # Percentile bands
    percentile_5 = np.percentile(simulated_paths, 5, axis=1)
    percentile_95 = np.percentile(simulated_paths, 95, axis=1)
    
    ax.plot(future_dates, percentile_95, color='orange', 
           linewidth=2, linestyle='--', label='95th Percentile')
    ax.plot(future_dates, percentile_5, color='orange', 
           linewidth=2, linestyle='--', label='5th Percentile')
    
    ax.set_xlabel('Period')
    ax.set_ylabel('Spread Value')
    ax.set_title(f'GARCH Simulated Spread Paths (Next {n_periods} periods)')
    ax.legend()
    ax.grid(True, alpha=0.3)
    
    if output_path:
        plt.tight_layout()
        plt.savefig(output_path, dpi=150, bbox_inches='tight')
        plt.close()
        print(f"Saved GARCH simulation to {output_path}")
    else:
        return fig


def analyze_pair(data1, data2, label1, label2, output_dir='.', thresholds=None):
    """
    Complete pairs analysis with all tests and visualizations
    
    Parameters:
    -----------
    data1, data2 : pd.Series
        Time series data for the two assets
    label1, label2 : str
        Labels for the assets
    output_dir : str
        Directory to save output files
    thresholds : dict
        Dictionary of test thresholds
    
    Returns:
    --------
    dict : Analysis results
    """
    import os
    os.makedirs(output_dir, exist_ok=True)
    
    pair_name = f"{label1}_vs_{label2}"
    
    # Align data
    common_idx = data1.index.intersection(data2.index)
    data1_aligned = data1.loc[common_idx].dropna()
    data2_aligned = data2.loc[common_idx].dropna()
    
    final_idx = data1_aligned.index.intersection(data2_aligned.index)
    data1_aligned = data1_aligned.loc[final_idx]
    data2_aligned = data2_aligned.loc[final_idx]
    
    if len(data1_aligned) < 30:
        print(f"Insufficient data for {pair_name}")
        return None
    
    print(f"\n{'='*60}")
    print(f"Analyzing: {pair_name}")
    print(f"Data points: {len(data1_aligned)}")
    print(f"{'='*60}\n")
    
    # Statistical tests
    print("Running statistical tests...")
    test_results = run_all_statistical_tests(data1_aligned, data2_aligned, thresholds)
    
    # Print results
    for test_name, results in test_results.items():
        print(f"\n{test_name.upper()} Test:")
        for key, value in results.items():
            if key != 'critical_values':
                print(f"  {key}: {value}")
    
    # Kalman filter
    print("\nApplying Kalman filter...")
    spread, z_score, hedge_ratios = apply_kalman_filter(data1_aligned, data2_aligned)
    
    print(f"\nKalman Filter Results:")
    print(f"  Current hedge ratio: {hedge_ratios.iloc[-1]:.4f}")
    print(f"  Current z-score: {z_score.iloc[-1]:.4f}")
    print(f"  Mean spread: {spread.mean():.4f}")
    print(f"  Spread std dev: {spread.std():.4f}")
    
    # Copula analysis
    print("\nFitting copula...")
    copula_results = fit_copula(data1_aligned.values, data2_aligned.values)
    print(f"  Correlation: {copula_results['correlation']:.4f}")
    print(f"  Lower tail prob (5%): {copula_results['lower_tail_prob']:.4f}")
    print(f"  Upper tail prob (5%): {copula_results['upper_tail_prob']:.4f}")
    
    # GARCH model
    print("\nFitting GARCH model...")
    simulated_paths, garch_results = fit_garch_model(spread, n_simulations=500, n_periods=30)
    
    if 'error' not in garch_results:
        print(f"  Current volatility: {garch_results['volatility']:.4f}")
        print(f"  VaR (95%): {garch_results['var_95']:.4f}")
        print(f"  VaR (99%): {garch_results['var_99']:.4f}")
    else:
        print(f"  GARCH Error: {garch_results['error']}")
    
    # Create visualizations
    print("\nGenerating plots...")
    
    create_test_summary_plot(
        test_results, 
        pair_name,
        f"{output_dir}/{pair_name}_tests.png"
    )
    
    create_time_series_plot(
        data1_aligned, data2_aligned,
        label1, label2,
        f"{output_dir}/{pair_name}_timeseries.png"
    )
    
    create_spread_zscore_plot(
        spread, z_score,
        f"{output_dir}/{pair_name}_spread_zscore.png"
    )
    
    if simulated_paths is not None:
        create_garch_simulation_plot(
            simulated_paths,
            spread.index[-1],
            freq='D',
            output_path=f"{output_dir}/{pair_name}_garch_sim.png"
        )
    
    print(f"\nAnalysis complete for {pair_name}")
    print(f"Plots saved to {output_dir}/")
    
    # Return results dictionary
    return {
        'pair_name': pair_name,
        'n_observations': len(data1_aligned),
        'test_results': test_results,
        'kalman_results': {
            'current_hedge_ratio': hedge_ratios.iloc[-1],
            'current_z_score': z_score.iloc[-1],
            'mean_spread': spread.mean(),
            'spread_std': spread.std()
        },
        'copula_results': copula_results,
        'garch_results': garch_results
    }


def analyze_multiple_pairs(data_dict, output_dir='.', thresholds=None):
    """
    Analyze all possible pairs from a dictionary of time series
    
    Parameters:
    -----------
    data_dict : dict
        Dictionary with asset names as keys and pd.Series as values
    output_dir : str
        Directory to save output files
    thresholds : dict
        Dictionary of test thresholds
    
    Returns:
    --------
    list : List of analysis results for each pair
    """
    results = []
    data_keys = list(data_dict.keys())
    
    for i in range(len(data_keys)):
        for j in range(i + 1, len(data_keys)):
            key1, key2 = data_keys[i], data_keys[j]
            
            result = analyze_pair(
                data_dict[key1],
                data_dict[key2],
                key1, key2,
                output_dir=output_dir,
                thresholds=thresholds
            )
            
            if result is not None:
                results.append(result)
    
    return results


# Example usage
if __name__ == "__main__":
    # Download data
    print("Downloading data from Yahoo Finance...")
    tickers = ['AAPL', 'MSFT', 'GOOG']
    data = download_data(tickers, start_date='2023-01-01', end_date='2024-10-01')
    
    # Analyze all pairs
    results = analyze_multiple_pairs(data, output_dir='./pairs_analysis_output')
    
    # Print summary
    print("\n" + "="*60)
    print("ANALYSIS SUMMARY")
    print("="*60)
    for result in results:
        print(f"\n{result['pair_name']}:")
        tests_passed = sum(1 for t in result['test_results'].values() if t['passed'])
        print(f"  Tests passed: {tests_passed}/5")
        print(f"  Current z-score: {result['kalman_results']['current_z_score']:.3f}")