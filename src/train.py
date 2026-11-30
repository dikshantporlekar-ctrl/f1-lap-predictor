"""Compare regression models with race-level cross-validation and save the best."""
import json
from pathlib import Path

import joblib
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.model_selection import GroupKFold, cross_validate
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from src.features import FEATURES, TARGET, prepare_dataset

CAT = ["Compound", "Driver", "Team", "Event"]
NUM = ["TyreAge", "LapNumber", "LapsRemaining"]
MODEL_PATH = Path("models/lap_model.joblib")
OPTIONS_PATH = Path("models/options.json")
COMPARISON_PATH = Path("models/model_comparison.csv")


def make_preprocessor(scale_numeric):
    """Turn numbers and categories into numeric columns the models can use."""
    num_step = StandardScaler() if scale_numeric else "passthrough"
    return ColumnTransformer([
        ("num", num_step, NUM),
        ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), CAT),
    ])

def candidate_models():
    """The four models we compare. Each one is built on the same preprocessing."""
    return {
        "Linear Regression": make_pipeline(make_preprocessor(True), LinearRegression()),
        "Ridge": make_pipeline(make_preprocessor(True), Ridge(alpha=1.0)),
        "Random Forest": make_pipeline(
            make_preprocessor(False),
            RandomForestRegressor(n_estimators=200, min_samples_leaf=5, n_jobs=-1, random_state=42),
        ),
        "Hist Gradient Boosting": make_pipeline(
            make_preprocessor(False),
            HistGradientBoostingRegressor(max_iter=300, learning_rate=0.05, random_state=42),
        ),
    }


def main():
    data = prepare_dataset(pd.read_parquet("data/raw/laps.parquet"))
    X, y = data[FEATURES], data[TARGET]
    groups = data["Event"] + "-" + data["Year"].astype(str)  # one group per race

    cv = GroupKFold(n_splits=5)
    scoring = {
        "mae": "neg_mean_absolute_error",
        "rmse": "neg_root_mean_squared_error",
        "r2": "r2",
    }

    rows, fitted = [], {}
    for name, model in candidate_models().items():
        scores = cross_validate(model, X, y, groups=groups, cv=cv, scoring=scoring, n_jobs=-1)
        rows.append({
            "Model": name,
            "MAE (s)": -scores["test_mae"].mean(),
            "MAE std": scores["test_mae"].std(),
            "RMSE (s)": -scores["test_rmse"].mean(),
            "R2": scores["test_r2"].mean(),
        })
        fitted[name] = model.fit(X, y)  # refit on all data for the final model

    results = pd.DataFrame(rows).sort_values("MAE (s)").reset_index(drop=True)
    print(results.round(3).to_string(index=False))

    best_name = results.iloc[0]["Model"]
    MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(fitted[best_name], MODEL_PATH)
    print(f"\nSaved best model: {best_name} -> {MODEL_PATH}")

    options = {
        "drivers": sorted(data["Driver"].unique().tolist()),
        "teams": sorted(data["Team"].unique().tolist()),
        "compounds": sorted(data["Compound"].unique().tolist()),
        "events": sorted(data["Event"].unique().tolist()),
        "driver_team": data.groupby("Driver")["Team"].agg(lambda s: s.mode().iat[0]).to_dict(),
        "max_tyre_age": int(data["TyreAge"].max()),
        "max_laps": int(data["LapNumber"].max()),
    }
    OPTIONS_PATH.write_text(json.dumps(options, indent=2))
    results.to_csv(COMPARISON_PATH, index=False)
    print(f"Saved options to {OPTIONS_PATH} and results to {COMPARISON_PATH}")


if __name__ == "__main__":
    main()