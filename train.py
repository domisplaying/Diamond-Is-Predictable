"""Train and save the Gradient Boosting Regressor diamond price prediction model."""

from pathlib import Path
import joblib
import pandas as pd
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error
from sklearn.model_selection import train_test_split

BASE_DIR = Path(__file__).resolve().parent
DATA_PATH = BASE_DIR / "data" / "diamonds.csv"
MODEL_PATH = BASE_DIR / "model.pkl"

FEATURE_COLUMNS = [
    "carat",
    "depth",
    "table",
    "x",
    "y",
    "z",
    "cut_Fair",
    "cut_Good",
    "cut_Ideal",
    "cut_Premium",
    "cut_Very Good",
    "color_D",
    "color_E",
    "color_F",
    "color_G",
    "color_H",
    "color_I",
    "color_J",
    "clarity_I1",
    "clarity_IF",
    "clarity_SI1",
    "clarity_SI2",
    "clarity_VS1",
    "clarity_VS2",
    "clarity_VVS1",
    "clarity_VVS2",
]


def train_and_save(model_path: Path = MODEL_PATH) -> GradientBoostingRegressor:
    df = pd.read_csv(DATA_PATH)

    # Drop unnamed index column if present
    unnamed_cols = df.columns[df.columns.str.contains("unnamed", case=False)]
    if len(unnamed_cols) > 0:
        df = df.drop(columns=unnamed_cols)

    # Remove invalid zero-dimension rows and duplicates
    df = df[(df["x"] > 0) & (df["y"] > 0) & (df["z"] > 0)].drop_duplicates()

    features_df = pd.get_dummies(
        df.drop(columns=["price"]),
        columns=["cut", "color", "clarity"],
        dtype=int,
    ).reindex(columns=FEATURE_COLUMNS, fill_value=0)

    x = features_df.values
    y = df["price"].values

    x_train, x_test, y_train, y_test = train_test_split(
        x, y, train_size=0.7, random_state=7
    )

    gbr = GradientBoostingRegressor(
        n_estimators=200,
        max_depth=10,
        min_samples_leaf=8,
        learning_rate=0.05,
        max_features=0.5,
        loss="squared_error",
        random_state=7,
    )
    gbr.fit(x_train, y_train)

    train_mae = mean_absolute_error(y_train, gbr.predict(x_train))
    test_mae = mean_absolute_error(y_test, gbr.predict(x_test))
    test_rmse = mean_squared_error(y_test, gbr.predict(x_test)) ** 0.5
    print(f"Train MAE: ${train_mae:.2f} | Test MAE: ${test_mae:.2f} | Test RMSE: ${test_rmse:.2f}")

    joblib.dump(gbr, model_path)
    print(f"Saved model to {model_path}")
    return gbr


if __name__ == "__main__":
    train_and_save()
