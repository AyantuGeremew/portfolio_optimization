import yfinance as yf
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from statsmodels.tsa.stattools import adfuller
from sklearn.preprocessing import MinMaxScaler, StandardScaler
from typing import List
from scipy.stats import norm


# =========================================================================
# 1. Data Extraction
# =========================================================================
def fetch_ticker_data(ticker, start_date, end_date):
    """
    Downloads data for a single ticker and flattens the column structure.
    """
    print(f"Downloading {ticker}...")
    df = yf.download(ticker, start=start_date, end=end_date, auto_adjust=True)
    
    if df.empty:
        return None

    # --- FIX: Flatten MultiIndex Columns ---
    # If columns are like ('Close', 'TSLA'), we only want 'Close'
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = df.columns.get_level_values(0)
    
    # Now we can safely add the 'Ticker' column as a plain string
    df['Ticker'] = ticker
    
    # Reset index so 'Date' is a column, not an index
    df = df.reset_index()
    
    return df

def get_combined_data(tickers, start_date, end_date):
    """
    Loops through tickers, fetches data, and combines them into one DataFrame.
    """
    all_dfs = []
    
    for ticker in tickers:
        df = fetch_ticker_data(ticker, start_date, end_date)
        if df is not None:
            all_dfs.append(df)
            
    if not all_dfs:
        print("No data was retrieved.")
        return pd.DataFrame()

    # Combine all individual dataframes
    combined_df = pd.concat(all_dfs, axis=0, ignore_index=True)
    
    # Organize columns: Move Ticker and Date to the front
    cols = ['Ticker', 'Date'] + [c for c in combined_df.columns if c not in ['Ticker', 'Date']]
    return combined_df[cols]


# =========================================================================
# 2. Data Cleaning and Understanding
# =========================================================================
def inspect_data(df):
    """
    Step 1: Prints basic statistics, data types, and missing value counts.
    """
    print("--- Data Types ---")
    print(df.dtypes)
    
    print("\n--- Missing Values ---")
    print(df.isnull().sum())
    
    print("\n--- Basic Statistics (Distribution) ---")
    # We group by Ticker to see the distribution for each asset individually
    stats = df.groupby('ticker').describe().T
    print(stats)
    return None

def clean_data(df):
    """
    Step 2: Ensures data types are correct and handles missing values 
    using interpolation per ticker group.
    """
    # Ensure Date is datetime
    df['date'] = pd.to_datetime(df['date'])
    
    # Ensure price/volume columns are numeric (coerce errors to NaN)
    numeric_cols = ['open', 'high', 'low', 'close', 'volume']
    for col in numeric_cols:
        df[col] = pd.to_numeric(df[col], errors='coerce')
    
    # Handle missing values: Interpolate within each ticker group
    # This prevents TSLA data from being used to fill missing BND values
    df = df.sort_values(['ticker', 'date'])
    
    def handle_group_missing(group):
        # Linear interpolation for gaps, then carry forward/backward for edges
        return group.interpolate(method='linear').ffill().bfill()

    cleaned_df = df.groupby('ticker', group_keys=False).apply(handle_group_missing)
    
    print("\n[Cleaning] Missing values handled and types verified.")
    return cleaned_df

def scale_data(df, columns_to_scale=['open', 'high', 'low', 'close', 'volume']):
    """
    Step 3: Scales numeric data to a range of [0, 1] for ML models.
    Returns the scaled DataFrame and the scaler object used.
    """
    scaler = MinMaxScaler()
    
    # Create a copy to avoid modifying the original dataframe
    scaled_df = df.copy()
    
    # Apply scaling only to the specified numeric columns
    scaled_df[columns_to_scale] = scaler.fit_transform(df[columns_to_scale])
    
    print(f"\n[Scaling] Data scaled using MinMaxScaler for columns: {columns_to_scale}")
    return scaled_df, scaler


# =========================================================================
# 3. Exploratory Data Analysis (EDA)
# =========================================================================
# Set clean visualization style
sns.set_theme(style="whitegrid")

def plot_stock_trends(df: pd.DataFrame, target_col: str = 'Adj_Close'):
    """
    Plots historical closing price trends. Automatically detects if the 
    input DataFrame is in a 'Long' format or a 'Wide' format and plots safely.
    """
    plt.figure(figsize=(12, 6))
    
    # CASE 1: Data is in Long Format (Has explicit 'Ticker' and value columns)
    if 'Ticker' in df.columns:
        # Determine which column holds the price data dynamically
        value_col = target_col if target_col in df.columns else df.select_dtypes(include=[np.number]).columns[0]
        
        # Check if Date is the index or a column
        x_data = df.index if df.index.name == 'Date' else 'Date'
        
        sns.lineplot(data=df, x=x_data, y=value_col, hue='Ticker', linewidth=1.5)
        plt.ylabel(f"Price ({value_col})")
        plt.title("Historical Price Trends (Long Format)")
        
    # CASE 2: Data is in Wide Format (Tickers are the column headers themselves)
    else:
        print("Notice: 'Ticker' column not found. Treating DataFrame as Wide Format...")
        # If 'Date' is a column, set it as index temporarily for seamless plotting
        temp_df = df.set_index('Date') if 'Date' in df.columns else df.copy()
        
        # Filter out only numeric columns (the assets)
        numeric_cols = temp_df.select_dtypes(include=[np.number]).columns.tolist()
        
        sns.lineplot(data=temp_df[numeric_cols], linewidth=1.5)
        plt.ylabel("Price (USD)")
        plt.title("Historical Price Trends (Wide Format)")
        plt.legend(title="Assets")

    plt.xlabel("Date")
    plt.xticks(rotation=45)
    plt.tight_layout()
    plt.show()


# Set clean visualization style
sns.set_theme(style="whitegrid")

def calculate_daily_returns(price_df: pd.DataFrame, price_col: str = 'Adj_Close', ticker_col: str = 'Ticker') -> pd.DataFrame:
    """
    Calculates daily returns. Automatically detects Long vs Wide format.
    If it's Long format, it safely calculates returns independently per asset 
    using a groupby statement to avoid text-based TypeErrors.
    """
    df_copy = price_df.copy()
    
    # CASE 1: Long Format Data (Contains an explicit text Ticker column)
    if ticker_col in df_copy.columns:
        print(f"Detected Long Format. Grouping by '{ticker_col}' and computing returns on '{price_col}'...")
        
        # Ensure correct naming if 'Date' is hiding in the index
        if df_copy.index.name == 'Date':
            df_copy = df_copy.reset_index()
            
        # Group by Ticker, calculate percent change on the numeric price column, and drop NaNs
        df_copy['Daily_Return'] = df_copy.groupby(ticker_col)[price_col].pct_change()
        returns_df = df_copy.dropna(subset=['Daily_Return']).reset_index(drop=True)
        
    # CASE 2: Wide Format Data (Assets are the column headers themselves)
    else:
        print("Detected Wide Format. Computing matrix-wide percentage changes...")
        if 'Date' in df_copy.columns:
            df_copy = df_copy.set_index('Date')
            
        # Isolate only numeric columns to calculate returns safely
        numeric_assets = df_copy.select_dtypes(include=[np.number])
        returns_df = numeric_assets.pct_change().dropna()
        
    print(f"Daily returns matrix calculated successfully. Shape: {returns_df.shape}")
    return returns_df

def plot_daily_returns_volatility(returns_df: pd.DataFrame, ticker_col: str = 'Ticker'):
    """
    Plots daily returns to visualize volatility across assets safely.
    """
    plt.figure(figsize=(14, 6))
    
    # If Long Format
    if ticker_col in returns_df.columns:
        x_data = 'Date' if 'Date' in returns_df.columns else returns_df.index
        sns.lineplot(data=returns_df, x=x_data, y='Daily_Return', hue=ticker_col, alpha=0.6, linewidth=1)
        plt.ylabel("Daily Return")
        
    # If Wide Format
    else:
        sns.lineplot(data=returns_df, alpha=0.6, linewidth=1)
        plt.ylabel("Daily Return (Decimal)")
        plt.legend(title="Assets")
        
    plt.axhline(y=0, color='black', linestyle='--', alpha=0.5)
    plt.title("Asset Daily Volatility Comparison", fontsize=14, fontweight='bold')
    plt.xlabel("Date")
    plt.xticks(rotation=45)
    plt.tight_layout()
    plt.show()

def analyze_rolling_volatility(df, window=30, column='close'):
    """
    Calculates rolling mean and standard deviation per ticker and visualizes 
    them to identify trends and volatility fluctuations.
    """
    # 1. Prepare Data: Ensure Ticker and Date are columns, not indices
    df_plot = df.reset_index() if 'ticker' not in df.columns else df.copy()
    df_plot['date'] = pd.to_datetime(df_plot['date'])
    
    # 2. Calculate Rolling Statistics per Ticker
    # We use transform to keep the same number of rows as the original dataframe
    df_plot['Rolling Mean'] = df_plot.groupby('ticker')[column].transform(lambda x: x.rolling(window=window).mean())
    df_plot['Rolling Std'] = df_plot.groupby('ticker')[column].transform(lambda x: x.rolling(window=window).std())

    # 3. Visualization
    tickers = df_plot['ticker'].unique()
    sns.set_theme(style="whitegrid")
    
    for ticker in tickers:
        subset = df_plot[df_plot['ticker'] == ticker].dropna(subset=['Rolling Mean'])
        
        fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(14, 8), sharex=True)
        
        # Plot 1: Trends (Actual Price vs Rolling Mean)
        ax1.plot(subset['date'], subset['close'], label='Actual Close', alpha=0.4, color='gray')
        ax1.plot(subset['date'], subset['Rolling Mean'], label=f'{window}-Day Rolling Mean', color='blue', linewidth=2)
        ax1.set_title(f'{ticker}: Trend Analysis (Rolling Mean)', fontsize=14)
        ax1.set_ylabel('Price (USD)')
        ax1.legend(loc='upper left')

        # Plot 2: Fluctuations (Rolling Standard Deviation)
        ax2.fill_between(subset['date'], subset['Rolling Std'], color='orange', alpha=0.3, label='Volatility (Std Dev)')
        ax2.plot(subset['date'], subset['Rolling Std'], color='darkorange', linewidth=1)
        ax2.set_title(f'{ticker}: Volatility Analysis (Rolling Std Dev)', fontsize=14)
        ax2.set_ylabel('Volatility')
        ax2.set_xlabel('Year')
        ax2.legend(loc='upper left')

        plt.tight_layout()
        plt.show()

def detect_outliers_zscore(df, threshold=3):
    """
    Identifies significant anomalies (outliers) based on daily returns.
    Calculates statistics per ticker to ensure accuracy.
    """
    # 1. Ensure Data Structure (Ticker and Date as columns)
    df = df.reset_index() if 'ticker' not in df.columns else df.copy()
    df['date'] = pd.to_datetime(df['date'])
    
    # 2. Calculate Daily Returns per Ticker (if not already present)
    df = df.sort_values(['ticker', 'date'])
    df['Daily Return'] = df.groupby('ticker')['close'].pct_change()
    
    # 3. Detect Outliers per Ticker
    outliers_list = []
    
    for ticker in df['ticker'].unique():
        ticker_data = df[df['ticker'] == ticker].dropna(subset=['Daily Return'])
        
        # Calculate Mean and Std Dev for this specific asset
        mean_ret = ticker_data['Daily Return'].mean()
        std_ret = ticker_data['Daily Return'].std()
        
        # Define outliers: (Return - Mean) / StdDev > Threshold
        ticker_data['Z-Score'] = (ticker_data['Daily Return'] - mean_ret) / std_ret
        
        anomalies = ticker_data[ticker_data['Z-Score'].abs() > threshold]
        outliers_list.append(anomalies)
        
        print(f"{ticker}: Found {len(anomalies)} days with unusually high/low returns.")

    # Combine all outliers into one DataFrame
    all_outliers = pd.concat(outliers_list)
    return all_outliers, df

def visualize_outliers(full_df, outliers_df):
    """
    Plots daily returns and highlights outliers with red markers.
    """
    sns.set_theme(style="whitegrid")
    tickers = full_df['ticker'].unique()
    
    for ticker in tickers:
        plt.figure(figsize=(14, 5))
        
        # Plot regular returns
        ticker_full = full_df[full_df['ticker'] == ticker]
        ticker_outliers = outliers_df[outliers_df['ticker'] == ticker]
        
        plt.plot(ticker_full['date'], ticker_full['Daily Return'], label='Daily Return', color='steelblue', alpha=0.6)
        
        # Overlay outliers as red dots
        plt.scatter(ticker_outliers['date'], ticker_outliers['Daily Return'], color='red', label='Anomalies (Outliers)', zorder=5)
        
        plt.axhline(0, color='black', linestyle='--', linewidth=1)
        plt.title(f"{ticker}: Outlier Detection (Days with Extreme Returns)", fontsize=14)
        plt.ylabel("Return Percentage")
        plt.legend()
        plt.show()

# =========================================================================
# 4. Seasonality and Trend Analysis
# =========================================================================

def adf_test(series: pd.Series, name: str = "Series", significance: float = 0.05) -> dict:
    """
    Run ADF test, print results, and discuss implications.
    """
    series = series.dropna()
    adf_stat, p_value, used_lag, n_obs, critical_values, _ = adfuller(series, autolag="AIC")
    is_stationary = p_value < significance

    print(f"\nADF Test: {name}")
    print("-" * 40)
    print(f"ADF Statistic : {adf_stat:.4f}")
    print(f"p-value       : {p_value:.4f}")
    print(f"Used Lag      : {used_lag}")
    print(f"N Obs         : {n_obs}")
    for key, val in critical_values.items():
        print(f"  Critical {key} : {val:.4f}")

    if is_stationary:
        print(f"Result: STATIONARY (p < {significance}) -> "
              f"mean/variance stable, can be modeled directly (d=0).")
    else:
        print(f"Result: NON-STATIONARY (p >= {significance}) -> "
              f"likely trending/drifting, needs differencing before ARIMA.")

    return {"name": name, "adf_statistic": adf_stat, "p_value": p_value,
            "is_stationary": is_stationary}


def find_differencing_order(series: pd.Series, max_d: int = 3, significance: float = 0.05) -> dict:
    """
    Iteratively difference the series until stationary, to find ARIMA's 'd'.
    """
    current = series.dropna().copy()

    for d in range(max_d + 1):
        result = adf_test(current, name=f"Differencing check (d={d})", significance=significance)
        if result["is_stationary"]:
            return {"d": d, "stationary": True, "differenced_series": current}
        current = current.diff().dropna()

    print(f"Warning: still non-stationary after {max_d} differences.")
    return {"d": max_d, "stationary": False, "differenced_series": current}


def analyze_price_stationarity(df: pd.DataFrame, price_col: str = "close",
                                significance: float = 0.05, max_d: int = 3) -> dict:
    """
    Full pipeline: ADF test on prices and returns, discuss implications,
    and determine ARIMA differencing order 'd'.
    """
    prices = df[price_col]
    returns = prices.pct_change().dropna()

    price_result = adf_test(prices, name=f"{price_col} (Prices)", significance=significance)
    returns_result = adf_test(returns, name=f"{price_col} (Daily Returns)", significance=significance)

    print(f"\nFinding differencing order for '{price_col}'...")
    diff_result = find_differencing_order(prices, max_d=max_d, significance=significance)

    print("\nSummary")
    print("-" * 40)
    print(f"Prices stationary?     : {price_result['is_stationary']}")
    print(f"Returns stationary?    : {returns_result['is_stationary']}")
    print(f"Recommended ARIMA 'd'  : {diff_result['d']}")

    return {
        "prices": price_result,
        "returns": returns_result,
        "recommended_d": diff_result["d"],
        "differenced_series": diff_result["differenced_series"],
    }



# =========================================================================
# 5. Risk Metrics Calculation
# =========================================================================
def calculate_var(returns: pd.Series, confidence_level: float = 0.95,
                   method: str = "historical") -> float:
    """
    Calculate Value at Risk (VaR) for a series of returns.

    Parameters
    ----------
    returns : pd.Series
        Daily (or periodic) returns.
    confidence_level : float
        Confidence level for VaR (e.g. 0.95 = 95%).
    method : str
        'historical' -> empirical percentile of actual returns.
        'parametric' -> assumes normal distribution (mean & std).

    Returns
    -------
    float
        VaR as a negative return (the expected loss threshold).
    """
    returns = returns.dropna()
    alpha = 1 - confidence_level

    if method == "historical":
        var = np.percentile(returns, alpha * 100)

    elif method == "parametric":
        mean = returns.mean()
        std = returns.std()
        z_score = norm.ppf(alpha)
        var = mean + z_score * std

    else:
        raise ValueError("method must be 'historical' or 'parametric'")

    print(f"VaR ({method}, {confidence_level*100:.0f}% confidence): {var:.4%}")
    print(f"Interpretation: On {confidence_level*100:.0f}% of days, losses "
          f"are not expected to exceed {abs(var):.2%}. "
          f"There is a {alpha*100:.0f}% chance of losing more than {abs(var):.2%} in a single day.")

    return var


def calculate_sharpe_ratio(returns: pd.Series, risk_free_rate: float = 0.0,
                            periods_per_year: int = 252) -> float:
    """
    Calculate the annualized Sharpe Ratio (historical risk-adjusted return).

    Parameters
    ----------
    returns : pd.Series
        Daily (or periodic) returns.
    risk_free_rate : float
        Annual risk-free rate (e.g. 0.02 for 2%). Converted to per-period internally.
    periods_per_year : int
        Number of return periods per year (252 for daily trading days).

    Returns
    -------
    float
        Annualized Sharpe Ratio.
    """
    returns = returns.dropna()
    period_rf = risk_free_rate / periods_per_year

    excess_returns = returns - period_rf
    sharpe = (excess_returns.mean() / excess_returns.std()) * np.sqrt(periods_per_year)

    print(f"\nSharpe Ratio (annualized): {sharpe:.4f}")
    if sharpe < 0:
        print("Interpretation: Negative -> returns did not even beat the risk-free rate.")
    elif sharpe < 1:
        print("Interpretation: Sub-optimal -> return is not well compensating for risk taken.")
    elif sharpe < 2:
        print("Interpretation: Good -> reasonable risk-adjusted performance.")
    else:
        print("Interpretation: Very good/excellent risk-adjusted performance.")

    return sharpe


def calculate_risk_metrics(df: pd.DataFrame, price_col: str = "Close",
                            confidence_level: float = 0.95,
                            risk_free_rate: float = 0.0,
                            periods_per_year: int = 252) -> dict:
    """
    Full pipeline: compute daily returns, then calculate VaR (historical &
    parametric) and Sharpe Ratio.

    Parameters
    ----------
    df : pd.DataFrame
        Must contain a closing price column.
    price_col : str
        Name of the closing price column.
    confidence_level : float
        Confidence level for VaR.
    risk_free_rate : float
        Annual risk-free rate for Sharpe Ratio.
    periods_per_year : int
        Trading periods per year (252 for daily data).

    Returns
    -------
    dict
        Dictionary with VaR (historical & parametric) and Sharpe Ratio.
    """
    returns = df[price_col].pct_change().dropna()

    print("=" * 50)
    print(f"RISK METRICS: {price_col}")
    print("=" * 50)

    var_hist = calculate_var(returns, confidence_level, method="historical")
    var_param = calculate_var(returns, confidence_level, method="parametric")
    sharpe = calculate_sharpe_ratio(returns, risk_free_rate, periods_per_year)

    return {
        "var_historical": var_hist,
        "var_parametric": var_param,
        "sharpe_ratio": sharpe,
    }