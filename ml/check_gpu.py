"""Check CUDA training on Row 9 training data without touching test scores."""
import json
from pathlib import Path

import numpy as np
import pandas as pd
import xgboost as xgb


def main():
    folder = Path(__file__).resolve().parents[1] / "data/processed/features"
    manifest = json.loads((folder / "manifest.json").read_text())
    print("XGBoost", xgb.__version__)
    for name, features in manifest["features"].items():
        data = pd.read_csv(folder / f"{name}.csv")
        train = data.loc[data.split == "train"]
        if len(train) != manifest["split_counts"]["train"]:
            raise ValueError("Unexpected training split")
        X = train[features]
        model = xgb.XGBRegressor(device="cuda", tree_method="hist", n_estimators=32,
                                 max_depth=6, random_state=42)
        model.fit(X, train["rear_W_m2"])
        booster = model.get_booster()
        config = json.loads(booster.save_config())
        device = config["learner"]["generic_param"]["device"]
        if not device.startswith("cuda"):
            raise RuntimeError(f"Requested CUDA, but XGBoost used {device}")
        predictions = booster.predict(xgb.DMatrix(X.iloc[:32]))
        if not np.isfinite(predictions).all():
            raise RuntimeError("Nonfinite predictions")
        print(f"{name}: {X.shape}, {booster.num_boosted_rounds()} trees on {device}")


if __name__ == "__main__":
    main()
