import pandas as pd
from pathlib import Path
DATA_PATH = Path.cwd() / "traces/pai"
from ml.config import DATA_PATH, TEST_PATH, feature_cols
from ml.model import LinearRegressorWrapper, XGBoostWrapper, model_registry, input_dim
from ml.data_utils import data_transformation


# df = pd.read_csv(TEST_PATH)

# for model in [LinearRegressorWrapper(len(feature_cols)), XGBoostWrapper()]:
#     df_copy = df
#     df_test = df[feature_cols]

#     X_test = df_test.to_numpy(dtype=float)
#     X_test = data_transformation(X_test)

#     model.fit()
#     y_pred = model.predict(X_test)

#     df_copy["predicted_duration"] = y_pred

#     df_copy.to_csv(DATA_PATH / f"test_{model}.csv", index=False)

shared_args = {
    "device": "cpu"
}


for c in model_registry.values():
    try:
        model = c(input_dim, **shared_args)
    except:
        model = c(**shared_args)
    model.fit(plot=True)
    model.save()