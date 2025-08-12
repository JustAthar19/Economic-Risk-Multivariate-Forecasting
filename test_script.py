import numpy as np
import pandas as pd
import yfinance as yf
from sklearn.metrics import mean_squared_error, mean_absolute_error
import statsmodels.api as sm
import matplotlib.pyplot as plt

# 1. Data Preparation
def load_data(start_date='2004-01-02', end_date='2020-12-31'):
    vix = yf.download('^VIX', start=start_date, end=end_date)['Adj Close']
    spx = yf.download('^GSPC', start=start_date, end=end_date)['Adj Close']
    wti = yf.download('CL=F', start=start_date, end=end_date)['Adj Close']
    
    data = pd.concat([vix, spx, wti], axis=1)
    data.columns = ['VIX', 'SPX', 'WTI']
    data = data.dropna()
    
    # Feature engineering
    data['SPX_Return'] = data['SPX'].pct_change().shift(-1)
    data['WTI_Change'] = data['WTI'].pct_change().shift(-1)
    data['SPX_Squared_Return'] = data['SPX_Return'] ** 2
    data['VIX_Lag1'] = data['VIX'].shift(1)
    data = data.dropna()
    
    data['date'] = data.index
    return data

# 2. EWLS Training Function
def train_ewls(X, y, lambda_val=0.95):
    T = len(X)
    weights = np.array([lambda_val**(T-t) for t in range(1, T+1)])
    model = sm.OLS(y, sm.add_constant(X)).fit(cov_type='HAC', cov_kwds={'maxlags': 1, 'weights': weights})
    return model

# 3. Evaluate Model
def evaluate_model(y_true, y_pred, model_name):
    rmse = np.sqrt(mean_squared_error(y_true, y_pred))
    mae = mean_absolute_error(y_true, y_pred)
    print(f"{model_name} - RMSE: {rmse:.4f}, MAE: {mae:.4f}")
    return rmse, mae

# 4. Plotting Function
def plot_predictions(dates, y_true, predictions, seq_length):
    plt.figure(figsize=(15, 6))
    plt.plot(dates, y_true, label='True VIX', color='black', linewidth=2)
    for model_name, y_pred in predictions.items():
        plt.plot(dates, y_pred, label=f'{model_name} Predicted', linestyle='--')
    plt.title(f'VIX Forecasting (Sequence Length: {seq_length})')
    plt.xlabel('Date')
    plt.ylabel('VIX')
    plt.legend()
    plt.grid(True)
    plt.tight_layout()
    plt.savefig(f'vix_forecast_ewls_seq_{seq_length}.png')
    plt.close()

# 5. Main Experiment
def run_experiment(seq_length=20, lambda_val=0.95):
    data = load_data()
    predictions = {}
    y_true = []
    dates_test = []
    
    # Model configurations
    models = {
        'M0a': lambda x: x['VIX_Lag1'],  # Random walk (no regression)
        'M0b': ['VIX_Lag1'],
        'M1a': ['SPX'],
        'M1b': ['VIX_Lag1', 'SPX'],
        'M2a': ['SPX_Return'],
        'M2b': ['VIX_Lag1', 'SPX_Return'],
        'M3a': ['SPX_Squared_Return'],
        'M3b': ['VIX_Lag1', 'SPX_Squared_Return'],
        'M4a': ['WTI'],
        'M4b': ['VIX_Lag1', 'WTI_Change'],
        'M5a': ['WTI_Change'],
        'M5b': ['VIX_Lag1', 'WTI'],
        'M6a': ['SPX', 'WTI'],
        'M6b': ['VIX_Lag1', 'SPX', 'WTI'],
        'M7a': ['SPX_Return', 'WTI_Change'],
        'M7b': ['VIX_Lag1', 'SPX_Return', 'WTI_Change'],
        'M8a': ['VIX_Lag1', 'SPX'],
        'M8b': ['VIX_Lag1', 'SPX_Return'],
        'M9a': ['VIX_Lag1', 'WTI'],
        'M9b': ['VIX_Lag1', 'WTI_Change'],
    }
    
    for model_name in models:
        predictions[model_name] = []
    
    # Rolling window forecasting
    for i in range(seq_length, len(data) - 1):
        train_data = data.iloc[i-seq_length:i]
        test_data = data.iloc[i:i+1]
        y_true.append(test_data['VIX'].values[0])
        dates_test.append(test_data['date'].values[0])
        
        for model_name, features in models.items():
            if model_name == 'M0a':
                # Random walk
                y_pred = test_data['VIX_Lag1'].values[0]
            else:
                # EWLS regression
                X_train = train_data[features]
                y_train = train_data['VIX'].shift(-1).values[:-1]
                X_test = test_data[features]
                model = train_ewls(X_train, y_train, lambda_val)
                y_pred = model.predict(sm.add_constant(X_test))[0]
            predictions[model_name].append(y_pred)
    
    # Evaluate
    for model_name in predictions:
        evaluate_model(y_true, predictions[model_name], model_name)
    
    # Plot
    plot_predictions(dates_test, y_true, predictions, seq_length)

# 6. Run Experiment
if __name__ == "__main__":
    import statsmodels.api as sm
    seq_lengths = [20, 40, 60]
    for seq_length in seq_lengths:
        print(f"\nEvaluating with sequence length: {seq_length}")
        run_experiment(seq_length=seq_length, lambda_val=0.95)
