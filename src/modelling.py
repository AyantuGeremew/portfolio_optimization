import itertools
import warnings
import pandas as pd
import numpy as np
import pmdarima as pm
import os
os.environ["TF_USE_LEGACY_KERAS"] = "1"

# Then your other imports...
import tensorflow as tf

warnings.filterwarnings("ignore")

import matplotlib.pyplot as plt
from statsmodels.graphics.tsaplots import plot_acf, plot_pacf
from statsmodels.tsa.statespace.sarimax import SARIMAX
from statsmodels.tsa.arima.model import ARIMA
from sklearn.preprocessing import MinMaxScaler
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, Dense, Dropout
from tensorflow.keras.callbacks import EarlyStopping
from tensorflow.keras.optimizers import Adam


# ---------------------------------------------------------
# 1. Split Data for Modeling
# ---------------------------------------------------------

def chronological_train_test_split(df, date_column, split_date=None, test_size=0.2):
    """
    Split a time-series dataset into training and testing sets while
    preserving chronological order (no shuffling). Handles tz-aware
    and tz-naive datetime columns safely.
    """
    data = df.copy()

    # Parse to datetime
    data[date_column] = pd.to_datetime(data[date_column])

    # If the column is timezone-aware, strip the timezone (make naive)
    if data[date_column].dt.tz is not None:
        data[date_column] = data[date_column].dt.tz_localize(None)

    # Sort chronologically
    data = data.sort_values(date_column).reset_index(drop=True)

    if split_date is not None:
        split_date = pd.to_datetime(split_date)
        # Ensure split_date is also tz-naive
        if split_date.tzinfo is not None:
            split_date = split_date.tz_localize(None)

        train_df = data[data[date_column] < split_date]
        test_df = data[data[date_column] >= split_date]
    else:
        split_idx = int(len(data) * (1 - test_size))
        train_df = data.iloc[:split_idx]
        test_df = data.iloc[split_idx:]

    return train_df, test_df


def summarize_split(train_df, test_df, date_column):
    """
    Print a quick summary confirming the chronological integrity of the split.
    """
    print("Train set:")
    print(f"  Rows: {len(train_df)}")
    print(f"  Date range: {train_df[date_column].min()} -> {train_df[date_column].max()}")

    print("Test set:")
    print(f"  Rows: {len(test_df)}")
    print(f"  Date range: {test_df[date_column].min()} -> {test_df[date_column].max()}")

    # Sanity check: no overlap, test strictly after train
    assert train_df[date_column].max() < test_df[date_column].min(), \
        "Data leakage detected: train and test sets overlap in time!"
    print("✔ No temporal leakage: train ends before test begins.")


# ---------------------------------------------------------
# 2. Implement ARIMA/SARIMA Model
# ---------------------------------------------------------

def plot_acf_pacf(series, lags=40, figsize=(12, 6)):
    fig, axes = plt.subplots(1, 2, figsize=figsize)
    plot_acf(series, lags=lags, ax=axes[0])
    axes[0].set_title("ACF")
    plot_pacf(series, lags=lags, ax=axes[1], method="ywm")
    axes[1].set_title("PACF")
    plt.tight_layout()
    plt.show()


def find_best_order(series, seasonal=False, m=1, trace=True):
    model = pm.auto_arima(
        series,
        seasonal=seasonal,
        m=m if seasonal else 1,
        start_p=0, start_q=0,
        max_p=5, max_q=5,
        d=None,
        start_P=0, start_Q=0,
        max_P=3, max_Q=3,
        D=None,
        trace=trace,
        error_action="ignore",
        suppress_warnings=True,
        stepwise=True
    )
    print("\nBest order (p, d, q):", model.order)
    if seasonal:
        print("Best seasonal order (P, D, Q, m):", model.seasonal_order)
    return model

def fit_sarima(train_series, order, seasonal_order=(0, 0, 0, 0)):
    model = SARIMAX(
        train_series,
        order=order,
        seasonal_order=seasonal_order,
        enforce_stationarity=False,
        enforce_invertibility=False
    )
    results = model.fit(disp=False)
    print(results.summary())
    return results

def forecast_sarima_period(fitted_results, steps, index=None):
    forecast_obj = fitted_results.get_forecast(steps=steps)
    forecast_mean = forecast_obj.predicted_mean
    conf_int = forecast_obj.conf_int()

    forecast_df = pd.DataFrame({
        "forecast": forecast_mean.values,
        "lower_ci": conf_int.iloc[:, 0].values,
        "upper_ci": conf_int.iloc[:, 1].values
    })
    forecast_df.index = index if index is not None else forecast_mean.index
    return forecast_df



# ---------------------------------------------------------
# 3. Implement LSTM Model
# ---------------------------------------------------------

def scale_data(train_series, test_series):
    scaler = MinMaxScaler(feature_range=(0, 1))

    train_values = np.array(train_series).reshape(-1, 1)
    test_values = np.array(test_series).reshape(-1, 1)

    train_scaled = scaler.fit_transform(train_values)
    test_scaled = scaler.transform(test_values)

    return train_scaled, test_scaled, scaler

# Build sequences (sliding window)
def create_sequences(data, window_size=60):
    """
    Convert a 1D array into sequences of length `window_size` (X)
    and the corresponding next-step value (y).

    Example: window_size=60 -> use last 60 days to predict next day.

    Parameters
    ----------
    data : np.ndarray
        Scaled 1D (or column) time series data.
    window_size : int
        Number of past time steps used as input.

    Returns
    -------
    X, y : np.ndarray
        X shape: (samples, window_size, 1)
        y shape: (samples,)
    """
    X, y = [], []
    for i in range(window_size, len(data)):
        X.append(data[i - window_size:i, 0])
        y.append(data[i, 0])

    X = np.array(X)
    y = np.array(y)
    X = X.reshape(X.shape[0], X.shape[1], 1)  # (samples, timesteps, features)

    return X, y

#  Build LSTM architecture
def build_lstm_model(window_size, n_units=50, n_lstm_layers=2, dropout_rate=0.2):
    """
    Build a stacked LSTM model.

    Parameters
    ----------
    window_size : int
        Length of input sequences (timesteps).
    n_units : int
        Number of units per LSTM layer.
    n_lstm_layers : int
        Number of stacked LSTM layers.
    dropout_rate : float
        Dropout applied after each LSTM layer.

    Returns
    -------
    model : keras.Sequential
        Compiled LSTM model.
    """
    model = Sequential()

    for i in range(n_lstm_layers):
        return_sequences = i < n_lstm_layers - 1  # True for all but the last LSTM layer
        if i == 0:
            model.add(LSTM(n_units, return_sequences=return_sequences,
                            input_shape=(window_size, 1)))
        else:
            model.add(LSTM(n_units, return_sequences=return_sequences))
        model.add(Dropout(dropout_rate))

    model.add(Dense(25, activation="relu"))
    model.add(Dense(1))  # output layer: predict next value

    model.compile(optimizer="adam", loss="mean_squared_error")
    model.summary()

    return model

# Train the model
def train_lstm_model(model, X_train, y_train, epochs=50, batch_size=32,
                      validation_split=0.1, patience=5):
    """
    Train the LSTM model with early stopping.

    Parameters
    ----------
    model : keras.Sequential
    X_train, y_train : np.ndarray
    epochs : int
    batch_size : int
    validation_split : float
        Fraction of training data used for validation.
    patience : int
        Early stopping patience (epochs with no improvement).

    Returns
    -------
    history : keras History object
    """
    early_stop = EarlyStopping(monitor="val_loss", patience=patience,
                                restore_best_weights=True)

    history = model.fit(
        X_train, y_train,
        epochs=epochs,
        batch_size=batch_size,
        validation_split=validation_split,
        callbacks=[early_stop],
        verbose=1
    )

    return history

#  Generate forecasts for the test period
def forecast_lstm_period(model, train_scaled, test_scaled, window_size, scaler):
    """
    Generate forecasts for every point in the test period.

    Uses the last `window_size` values (from train + test combined) to
    predict each next-step value in the test set (walk-forward using
    actual historical values, not model's own predictions).

    Parameters
    ----------
    model : trained keras model
    train_scaled : np.ndarray
        Scaled training data.
    test_scaled : np.ndarray
        Scaled test data.
    window_size : int
    scaler : fitted MinMaxScaler

    Returns
    -------
    forecast : np.ndarray
        Forecasted values in original scale, aligned with test set.
    """
    # Combine tail of train with test so we have enough history for first test predictions
    full_data = np.concatenate([train_scaled[-window_size:], test_scaled], axis=0)

    X_test = []
    for i in range(window_size, len(full_data)):
        X_test.append(full_data[i - window_size:i, 0])

    X_test = np.array(X_test)
    X_test = X_test.reshape(X_test.shape[0], X_test.shape[1], 1)

    predictions_scaled = model.predict(X_test)
    predictions = scaler.inverse_transform(predictions_scaled)

    return predictions.flatten()

def forecast_recursive(model, train_scaled, window_size, scaler, n_steps):
    """
    Alternative: pure multi-step forecasting where each prediction is
    fed back in as input for the next prediction (no real test values used).
    Useful when you want a true out-of-sample forecast without peeking
    at actual test data.

    Parameters
    ----------
    model : trained keras model
    train_scaled : np.ndarray
    window_size : int
    scaler : fitted MinMaxScaler
    n_steps : int
        Number of future steps to forecast (e.g., len(test_series)).

    Returns
    -------
    forecast : np.ndarray
        Forecasted values in original scale.
    """
    window = train_scaled[-window_size:].reshape(1, window_size, 1)
    forecasts_scaled = []

    for _ in range(n_steps):
        next_pred = model.predict(window, verbose=0)[0, 0]
        forecasts_scaled.append(next_pred)

        # Slide the window forward, appending the new prediction
        window = np.append(window[:, 1:, :], [[[next_pred]]], axis=1)

    forecasts_scaled = np.array(forecasts_scaled).reshape(-1, 1)
    forecasts = scaler.inverse_transform(forecasts_scaled)

    return forecasts.flatten()



# ---------------------------------------------------------
# 4. Optimize Model Parameters
# ---------------------------------------------------------

def find_best_order_auto(series, seasonal=False, m=1, trace=True):
    """
    Use pmdarima's auto_arima to automatically find the optimal
    (p, d, q) parameters (and seasonal (P, D, Q, m) if requested).

    Parameters
    ----------
    series : pd.Series or np.ndarray
        Training time series.
    seasonal : bool
        Whether to search seasonal parameters as well.
    m : int
        Seasonal period (e.g., 12 for monthly, 7 for weekly).
    trace : bool
        Print search progress.

    Returns
    -------
    order : tuple (p, d, q)
    seasonal_order : tuple (P, D, Q, m) or None if seasonal=False
    model : fitted pmdarima model object
    """
    model = pm.auto_arima(
        series,
        seasonal=seasonal,
        m=m if seasonal else 1,
        start_p=0, start_q=0,
        max_p=5, max_q=5,
        d=None,                # auto-determine differencing
        start_P=0, start_Q=0,
        max_P=3, max_Q=3,
        D=None,
        information_criterion="aic",
        trace=trace,
        error_action="ignore",
        suppress_warnings=True,
        stepwise=True
    )

    order = model.order
    seasonal_order = model.seasonal_order if seasonal else None

    print("\nBest (p, d, q):", order)
    if seasonal:
        print("Best seasonal (P, D, Q, m):", seasonal_order)
    print("AIC:", model.aic())

    return order, seasonal_order, model


# Manual grid search using AIC
def grid_search_arima(series, p_range=range(0, 4), d_range=range(0, 3),
                       q_range=range(0, 4), verbose=True):
    """
    Perform an exhaustive grid search over (p, d, q) combinations,
    fitting an ARIMA model for each and tracking the one with lowest AIC.

    Parameters
    ----------
    series : pd.Series or np.ndarray
        Training time series.
    p_range, d_range, q_range : range
        Ranges of values to try for p, d, q respectively.
    verbose : bool
        Print progress for each combination tried.

    Returns
    -------
    best_order : tuple (p, d, q)
    best_aic : float
    results_df : pd.DataFrame
        All tried combinations with their AIC (sorted ascending).
    """
    best_aic = np.inf
    best_order = None
    results = []

    for p, d, q in itertools.product(p_range, d_range, q_range):
        try:
            model = ARIMA(series, order=(p, d, q))
            fitted = model.fit()
            aic = fitted.aic

            results.append({"order": (p, d, q), "aic": aic})

            if verbose:
                print(f"ARIMA({p},{d},{q}) -> AIC: {aic:.2f}")

            if aic < best_aic:
                best_aic = aic
                best_order = (p, d, q)

        except Exception as e:
            if verbose:
                print(f"ARIMA({p},{d},{q}) -> failed ({e})")
            continue

    results_df = pd.DataFrame(results).sort_values("aic").reset_index(drop=True)

    print("\nBest order found:", best_order, "with AIC:", best_aic)

    return best_order, best_aic, results_df


#  Fit final ARIMA model using chosen order
def fit_arima(series, order):
    """
    Fit an ARIMA model on the training series using a specific order.

    Parameters
    ----------
    series : pd.Series or np.ndarray
    order : tuple (p, d, q)

    Returns
    -------
    results : fitted ARIMAResults object
    """
    model = ARIMA(series, order=order)
    results = model.fit()
    print(results.summary())
    return results


def build_lstm_model(window_size, n_units=50, n_lstm_layers=2,
                      dropout_rate=0.2, learning_rate=0.001):
    """
    Build and compile an LSTM model based on given architecture/hyperparameters.

    Parameters
    ----------
    window_size : int
        Length of input sequences (timesteps).
    n_units : int
        Number of units per LSTM layer.
    n_lstm_layers : int
        Number of stacked LSTM layers.
    dropout_rate : float
        Dropout applied after each LSTM layer.
    learning_rate : float
        Learning rate for the Adam optimizer.

    Returns
    -------
    model : compiled keras.Sequential model
    """
    model = Sequential()

    for i in range(n_lstm_layers):
        return_sequences = i < n_lstm_layers - 1
        if i == 0:
            model.add(LSTM(n_units, return_sequences=return_sequences,
                            input_shape=(window_size, 1)))
        else:
            model.add(LSTM(n_units, return_sequences=return_sequences))
        model.add(Dropout(dropout_rate))

    model.add(Dense(25, activation="relu"))
    model.add(Dense(1))

    model.compile(optimizer=Adam(learning_rate=learning_rate),
                  loss="mean_squared_error")

    return model


#  Run one experiment: train + validate a given config
def run_experiment(X_train, y_train, X_val, y_val, config, epochs=50,
                    batch_size=32, patience=5, verbose=0):
    """
    Train and evaluate a single LSTM configuration.

    Parameters
    ----------
    X_train, y_train : np.ndarray
        Training sequences and targets.
    X_val, y_val : np.ndarray
        Validation sequences and targets (used for early stopping & scoring).
    config : dict
        Architecture/hyperparameter config, e.g.:
        {"n_units": 50, "n_lstm_layers": 2, "dropout_rate": 0.2,
         "learning_rate": 0.001, "batch_size": 32}
    epochs : int
        Max training epochs.
    batch_size : int
        Overridden by config["batch_size"] if present.
    patience : int
        Early stopping patience.
    verbose : int
        Keras verbosity level.

    Returns
    -------
    result : dict
        Config plus resulting val_loss and trained model.
    """
    window_size = X_train.shape[1]
    batch_size = config.get("batch_size", batch_size)

    model = build_lstm_model(
        window_size=window_size,
        n_units=config.get("n_units", 50),
        n_lstm_layers=config.get("n_lstm_layers", 2),
        dropout_rate=config.get("dropout_rate", 0.2),
        learning_rate=config.get("learning_rate", 0.001)
    )

    early_stop = EarlyStopping(monitor="val_loss", patience=patience,
                                restore_best_weights=True)

    history = model.fit(
        X_train, y_train,
        validation_data=(X_val, y_val),
        epochs=epochs,
        batch_size=batch_size,
        callbacks=[early_stop],
        verbose=verbose
    )

    best_val_loss = min(history.history["val_loss"])

    result = {
        **config,
        "epochs_run": len(history.history["loss"]),
        "val_loss": best_val_loss,
        "model": model,
        "history": history
    }

    return result


# Grid search across multiple configs, return sorted comparison
def grid_search_lstm(X_train, y_train, X_val, y_val, param_grid,
                      epochs=50, patience=5, verbose=0):
    """
    Try all combinations in param_grid, run an experiment for each,
    and return a comparison table sorted by validation loss.

    Parameters
    ----------
    X_train, y_train, X_val, y_val : np.ndarray
    param_grid : dict
        Each key maps to a list of values to try, e.g.:
        {
            "n_units": [50, 100],
            "n_lstm_layers": [1, 2],
            "dropout_rate": [0.2],
            "learning_rate": [0.001, 0.0005],
            "batch_size": [16, 32]
        }
    epochs : int
        Max epochs per experiment.
    patience : int
        Early stopping patience.
    verbose : int
        Keras verbosity level per run.

    Returns
    -------
    results_df : pd.DataFrame
        All tried configs with val_loss, sorted ascending (best first).
    best_result : dict
        Full result dict (including trained model) for the best config.
    """
    keys = list(param_grid.keys())
    combinations = list(itertools.product(*param_grid.values()))

    all_results = []
    best_result = None
    best_val_loss = np.inf

    for combo in combinations:
        config = dict(zip(keys, combo))
        print(f"Running config: {config}")

        result = run_experiment(
            X_train, y_train, X_val, y_val,
            config=config, epochs=epochs, patience=patience, verbose=verbose
        )

        all_results.append({k: v for k, v in result.items()
                             if k not in ("model", "history")})

        if result["val_loss"] < best_val_loss:
            best_val_loss = result["val_loss"]
            best_result = result

        print(f"  -> val_loss: {result['val_loss']:.6f} "
              f"(stopped at epoch {result['epochs_run']})\n")

    results_df = pd.DataFrame(all_results).sort_values("val_loss").reset_index(drop=True)

    print("Best config found:")
    print(results_df.iloc[0])

    return results_df, best_result

# ---------------------------------------------------------
# 5. Evaluate and Compare Models
# ---------------------------------------------------------
def mean_absolute_error(y_true, y_pred):
    """MAE: average absolute difference between actual and predicted."""
    y_true, y_pred = np.array(y_true), np.array(y_pred)
    return np.mean(np.abs(y_true - y_pred))


def root_mean_squared_error(y_true, y_pred):
    """RMSE: square root of average squared differences (penalizes large errors more)."""
    y_true, y_pred = np.array(y_true), np.array(y_pred)
    return np.sqrt(np.mean((y_true - y_pred) ** 2))


def mean_absolute_percentage_error(y_true, y_pred):
    """MAPE: average absolute percentage error (scale-independent)."""
    y_true, y_pred = np.array(y_true), np.array(y_pred)
    # Avoid division by zero
    mask = y_true != 0
    return np.mean(np.abs((y_true[mask] - y_pred[mask]) / y_true[mask])) * 100



# 2. Compute all metrics for one model's forecast
def evaluate_model(y_true, y_pred, model_name="Model"):
    """
    Compute MAE, RMSE, and MAPE for a single model's predictions.

    Parameters
    ----------
    y_true : array-like
        Actual values from the test set.
    y_pred : array-like
        Forecasted values from the model.
    model_name : str
        Label used to identify the model in results.

    Returns
    -------
    metrics : dict
        Dictionary with model_name, MAE, RMSE, MAPE.
    """
    y_true = np.array(y_true)
    y_pred = np.array(y_pred)

    # Align lengths just in case of off-by-one issues
    min_len = min(len(y_true), len(y_pred))
    y_true, y_pred = y_true[:min_len], y_pred[:min_len]

    metrics = {
        "Model": model_name,
        "MAE": mean_absolute_error(y_true, y_pred),
        "RMSE": root_mean_squared_error(y_true, y_pred),
        "MAPE (%)": mean_absolute_percentage_error(y_true, y_pred)
    }

    return metrics


#  Compare multiple models at once
def compare_models(y_true, predictions_dict):
    """
    Evaluate and compare multiple models' forecasts against the same actuals.

    Parameters
    ----------
    y_true : array-like
        Actual test values (shared across all models).
    predictions_dict : dict
        Mapping of {model_name: predicted_values}.
        e.g. {"SARIMA": sarima_forecast, "LSTM": lstm_forecast}

    Returns
    -------
    results_df : pd.DataFrame
        Table of MAE, RMSE, MAPE per model, sorted by RMSE ascending.
    """
    results = []
    for model_name, y_pred in predictions_dict.items():
        metrics = evaluate_model(y_true, y_pred, model_name=model_name)
        results.append(metrics)

    results_df = pd.DataFrame(results).sort_values("RMSE").reset_index(drop=True)
    return results_df


# Generate a brief automated discussion of results-
def discuss_results(results_df):
    """
    Print a brief, data-driven discussion of which model performed best
    and possible reasons why, based on the computed metrics.

    Parameters
    ----------
    results_df : pd.DataFrame
        Output from compare_models().
    """
    best_row = results_df.iloc[0]
    worst_row = results_df.iloc[-1]

    print("=" * 60)
    print("MODEL PERFORMANCE COMPARISON")
    print("=" * 60)
    print(results_df.to_string(index=False))
    print("=" * 60)

    print(f"\nBest performing model: {best_row['Model']}")
    print(f"  MAE:  {best_row['MAE']:.4f}")
    print(f"  RMSE: {best_row['RMSE']:.4f}")
    print(f"  MAPE: {best_row['MAPE (%)']:.2f}%")

    print(f"\nWeakest performing model: {worst_row['Model']}")
    print(f"  MAE:  {worst_row['MAE']:.4f}")
    print(f"  RMSE: {worst_row['RMSE']:.4f}")
    print(f"  MAPE: {worst_row['MAPE (%)']:.2f}%")

    print("\nDiscussion:")
    print(f"- {best_row['Model']} achieved the lowest RMSE and MAE, indicating it produced")
    print("  forecasts closest to actual values on average, with fewer large errors.")
    print(f"- {worst_row['Model']} showed higher error metrics, which may be due to:")
    print("    * Model assumptions not matching the data's underlying structure")
    print("      (e.g., ARIMA/SARIMA assume linear relationships and fixed seasonality,")
    print("      while LSTM can capture nonlinear patterns but needs more data/tuning).")
    print("    * Insufficient training data, suboptimal hyperparameters, or window size.")
    print("    * Sensitivity to noise or structural breaks in the test period")
    print("      (e.g., sudden trend changes not seen during training).")
    print("- RMSE penalizes large errors more heavily than MAE, so a large gap between")
    print("  RMSE and MAE for a model suggests it has occasional large forecasting misses.")
    print("- MAPE gives a scale-independent view, useful for comparing performance")
    print("  across series of different magnitudes.")