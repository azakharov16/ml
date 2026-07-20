import numpy as np
import torch
from transformers import TimesFm2_5ModelForPrediction as TimesFM
from pathlib import Path
device = 'cuda' if torch.cuda.is_available() else 'cpu'
path = Path('/media/andrey/datadisk/MODELS/TIMESERIES/TimesFM/TimesFM2.5_200m_tr')
model = TimesFM.from_pretrained(path, device_map=device)

n_samples = 1000
np.random.seed(123456)
u = np.random.standard_normal(size=n_samples)
np.random.seed(654321)
z = np.random.standard_normal(size=n_samples)
rho = 0.8
w = rho * u + np.sqrt(1 - rho ** 2) * z
x = np.zeros(n_samples)
y = np.zeros(n_samples)
x[0] = u[0]
y[0] = w[0]
for t in range(1, n_samples):
    x[t] = 0.6 * x[t-1] + u[t]
    y[t] = 0.5 * y[t-1] + w[t]

ts_arr = [x, y]
ts_data = [torch.tensor(ts, dtype=torch.float32, device='cuda') for ts in ts_arr]
with torch.no_grad():
    forecast = model(past_values=ts_data, return_dict=True)

# Optional arguments:
# - forecast_context_len: historical context analyzed (max=2048, must be a multiple of patch_size=32)
# - the forecast horizon is set in the model's config.json (default=128)

point_forecast = forecast.mean_predictions.cpu().numpy()
interval_forecast = forecast.full_predictions.cpu().numpy()
