import numpy as np
import torch
from chronos.chronos2 import Chronos2Pipeline
from pathlib import Path

device = 'cuda' if torch.cuda.is_available() else 'cpu'
path = Path('/media/andrey/datadisk/MODELS/TIMESERIES/Chronos2')
pipeline = Chronos2Pipeline.from_pretrained(path, device_map=device, dtype=torch.float16)

np.random.seed(1)
n_samples = 1000
x = w = np.random.normal(size=n_samples)
for t in range(n_samples):
    x[t] = x[t-1] + w[t]

# Convert data to tensor of shape (n_batches, n_variables, n_observations)
x_nd = x.reshape(1, 1, n_samples)
data = torch.tensor(x_nd)
# The base method is pipeline.predict()
x_hat_allq = pipeline.predict(inputs=data,prediction_length=4, context_length=None)
# x_hat[0].shape = (n_variables, n_quantiles, horizon), where n_quantiles=21 (quantiles pre-defined in config.json)
# Custom quantiles can be estimated with pipeline.predict_quantiles()
q_hat, x_hat = pipeline.predict_quantiles(
    inputs=data,
    prediction_length=4,  # max 1024 (64 patches with 16 points each)
    quantile_levels=[0.025, 0.5, 0.975],
    context_length=None
)
# x_hat[0].shape = (n_variables, horizon)
# q_hat[0].shape = (n_variables, horizon, n_quantiles)

# The __doc__ of pipeline.predict:
# Generate forecasts for the given time series.
#         Parameters
#         ----------
#         inputs
#             The time series to generate forecasts for, can be one of:
#             - A 3-dimensional `torch.Tensor` or `np.ndarray` of shape (batch, n_variates, history_length). When `n_variates > 1`, information
#             will be shared among the different variates of each time series in the batch and the model will perform multivariate forecasting.
#             - A list of `torch.Tensor` or `np.ndarray` where each element can either be 1-dimensional of shape (history_length,)
#             or 2-dimensional of shape (n_variates, history_length). The history_lengths may be different across elements; left-padding
#             will be applied, if needed. The model will perform univariate and multivariate inference for 1-d and 2-d elements, respectively.
#             A mixture of 1-d and 2-d elements can be provided in the same list.
#             - A list of dictionaries where each dictionary may have the following keys.
#                 1. `target` (required): a 1-d or 2-d `torch.Tensor` or `np.ndarray` of shape (history_length,) or (n_variates, history_length).
#                 Forecasts will be generated for items in `target`.
#                 2. `past_covariates` (optional): a dict of past-only covariates or past values of known future covariates. The keys of the dict
#                 must be names of the covariates and values must be 1-d `torch.Tensor` or `np.ndarray` with length equal to the `history_length`
#                 of `target`.
#                 3. `future_covariates` (optional): a dict of future values of known future covariates. The keys of the dict must be names of the
#                 covariates and values must be 1-d `torch.Tensor` or `np.ndarray` with length equal to the `prediction_length`. All keys in
#                 `future_covariates` must be a subset of the keys in `past_covariates`.
#               All dictionaries in the list must share the same schema: the same `target` shape (`n_variates`) and the same
#               `past_covariates` / `future_covariates` keys (the `history_length` may differ across dictionaries). To forecast
#               inputs with different schemas, loop over them and call the model once per schema.
#             Examples:
#             ```python
#             # Batch of univariate time series
#             inputs = torch.randn(32, 1, 100)
#             # Batch of multivariate time series
#             inputs = torch.randn(32, 3, 100)
#             # List of univariate time series with different lengths
#             inputs = [
#                 torch.randn(100),
#                 torch.randn(150),
#                 torch.randn(120),
#             ]
#             # List of dictionaries with covariates (one numeric and one categorical covariate known into the future).
#             # Note: categorical covariates are only supported as numpy arrays as torch does not support str dtype.
#             prediction_length = 24
#             inputs = [
#                 {
#                     "target": np.random.randn(history_length),
#                     "past_covariates": {
#                         "temperature": np.random.rand(history_length),
#                         "weather_type": np.random.choice(["sunny", "cloudy", "rainy"], size=history_length),
#                     },
#                     "future_covariates": {
#                         "temperature": np.random.rand(prediction_length),
#                         "weather_type": np.random.choice(["sunny", "cloudy", "rainy"], size=prediction_length),
#                     },
#                 }
#                 for history_length in [100, 150, 120]
#             ]
#             ```
#         prediction_length
#             The number of time steps to predict for, defaults to the model's default prediction length
#         batch_size
#             The batch size used for prediction. Note that the batch size here means the number of time series, including target(s) and covariates,
#             which are input into the model. If your data has multiple target and/or covariates, the effective number of time series tasks in a batch
#             will be lower than this value, by default 256
#         context_length
#             The maximum context length used during for inference, by default set to the model's default context length
#         cross_learning
#             If True, cross-learning is enabled, i.e., all the tasks in `inputs` will be predicted jointly and the model will share information across all inputs, by default False
#             The following must be noted when using cross-learning:
#             - Cross-learning doesn't always improve forecast accuracy and must be tested for individual use cases.
#             - Results become dependent on batch size. Very large batch sizes may not provide benefits as they deviate from the maximum group size used during pretraining.
#             For optimal results, consider using a batch size around 100 (as used in the Chronos-2 technical report).
#             - Cross-learning is most helpful when individual time series have limited historical context, as the model can leverage patterns from related series in the batch.
#         limit_prediction_length
#             If True, an error is raised when prediction_length is greater than model's default prediction length, by default False
#         Returns
#         -------
#         The model's predictions, a list of `torch.Tensor` where each element has shape (n_variates, n_quantiles, prediction_length) and the number of
#         elements are equal to the number of target time series (univariate or multivariate) in the `inputs`.
