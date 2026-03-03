# %% [1] Базові наукові бібліотеки
import numpy as np
import pandas as pd
import scipy
import sklearn

print("numpy    :", np.__version__)
print("pandas   :", pd.__version__)
print("scipy    :", scipy.__version__)
print("sklearn  :", sklearn.__version__)

# %% [2] Візуалізація
import matplotlib
import matplotlib.pyplot as plt
import plotnine

print("matplotlib:", matplotlib.__version__)
print("plotnine  :", plotnine.__version__)

# %% [3] Data I/O
import pyarrow
import h5py

print("pyarrow  :", pyarrow.__version__)
print("h5py     :", h5py.__version__)

# %% [4] GBDT моделі
import lightgbm
import xgboost
import catboost

print("lightgbm :", lightgbm.__version__)
print("xgboost  :", xgboost.__version__)
print("catboost :", catboost.__version__)

# %% [5] TensorFlow
import tensorflow as tf

print("tensorflow:", tf.__version__)
print("tf GPU доступний:", tf.config.list_physical_devices('GPU'))

# %% [6] PyTorch
import torch

print("torch    :", torch.__version__)
print("torch GPU доступний:", torch.cuda.is_available())

# %% [7] Функціональна перевірка numpy + scipy
a = np.array([1.0, 2.0, 3.0, 4.0, 5.0])
fft_result = np.fft.rfft(a)
assert fft_result.shape == (3,), "numpy FFT: неочікувана форма"
print("numpy FFT OK:", fft_result)

from scipy.stats import kurtosis
kurt = kurtosis(a)
print("scipy kurtosis OK:", kurt)

# %% [8] Функціональна перевірка pandas + pyarrow (Parquet round-trip)
import pathlib
import tempfile

df = pd.DataFrame({
    "signal": np.random.randn(100),
    "label" : np.random.randint(0, 4, size=100),
})
with tempfile.NamedTemporaryFile(suffix=".parquet", delete=False) as f:
    tmp_path = pathlib.Path(f.name)

df.to_parquet(tmp_path, engine="pyarrow")
df_loaded = pd.read_parquet(tmp_path, engine="pyarrow")
assert df.shape == df_loaded.shape, "Parquet round-trip: форми не збігаються"
tmp_path.unlink()
print(f"pyarrow Parquet round-trip OK: {df.shape}")

# %% [9] Функціональна перевірка h5py
with tempfile.NamedTemporaryFile(suffix=".h5", delete=False) as f:
    tmp_h5 = pathlib.Path(f.name)

with h5py.File(tmp_h5, "w") as hf:
    hf.create_dataset("vibration", data=np.random.randn(1024))

with h5py.File(tmp_h5, "r") as hf:
    loaded = hf["vibration"][:]
assert loaded.shape == (1024,), "h5py: неочікувана форма"
tmp_h5.unlink()
print(f"h5py read/write OK: shape={loaded.shape}")

# %% [10] Функціональна перевірка scikit-learn
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import f1_score

X = np.random.randn(200, 10)
y = np.random.randint(0, 4, size=200)
clf = RandomForestClassifier(n_estimators=10, random_state=42)
clf.fit(X[:150], y[:150])
preds = clf.predict(X[150:])
f1 = f1_score(y[150:], preds, average="macro")
print(f"sklearn RandomForest + Macro-F1 OK: {f1:.4f}")

# %% [11] Функціональна перевірка LightGBM
import lightgbm as lgb

dtrain = lgb.Dataset(X[:150], label=y[:150])
params = {"objective": "multiclass", "num_class": 4,
          "num_leaves": 15, "verbose": -1}
bst = lgb.train(params, dtrain, num_boost_round=20)
proba = bst.predict(X[150:])
preds_lgb = proba.argmax(axis=1)
f1_lgb = f1_score(y[150:], preds_lgb, average="macro")
print(f"LightGBM multiclass + Macro-F1 OK: {f1_lgb:.4f}")

# %% [12] Функціональна перевірка TensorFlow
x_tf = tf.constant([1.0, 2.0, 3.0])
result_tf = tf.reduce_mean(x_tf)
print(f"TensorFlow compute OK: mean={result_tf.numpy():.1f}")

# %% [13] Функціональна перевірка PyTorch
x_pt = torch.tensor([1.0, 2.0, 3.0])
result_pt = x_pt.mean()
print(f"PyTorch compute OK: mean={result_pt.item():.1f}")

# %% [14] Підсумок
print()
print("=" * 40)
print("Усі перевірки пройдено. Середовище стабільне.")
print("=" * 40)
