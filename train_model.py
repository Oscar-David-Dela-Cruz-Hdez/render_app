from pathlib import Path

import joblib
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.decomposition import PCA
from sklearn.impute import SimpleImputer
from sklearn.neural_network import MLPRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


BASE_DIR = Path(__file__).resolve().parent
DATA_PATH = BASE_DIR.parent / "electricity_cost_dataset.csv"
MODEL_PATH = BASE_DIR / "model_pipeline.pkl"

TARGET = "electricity cost"
NUMERIC_FEATURES = [
    "site area",
    "water consumption",
    "recycling rate",
    "utilisation rate",
    "air qality index",
    "issue reolution time",
    "resident count",
]
CATEGORICAL_FEATURES = ["structure type"]


def build_pipeline() -> Pipeline:
    numeric_transformer = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )

    categorical_transformer = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
        ]
    )

    preprocessor = ColumnTransformer(
        transformers=[
            ("num", numeric_transformer, NUMERIC_FEATURES),
            ("cat", categorical_transformer, CATEGORICAL_FEATURES),
        ]
    )

    return Pipeline(
        steps=[
            ("preprocesador", preprocessor),
            ("pca", PCA(n_components=0.95, random_state=42)),
            (
                "modelo",
                MLPRegressor(
                    hidden_layer_sizes=(100, 50),
                    max_iter=1000,
                    random_state=42,
                ),
            ),
        ]
    )


def main() -> None:
    dataset = pd.read_csv(DATA_PATH)
    X = dataset[NUMERIC_FEATURES + CATEGORICAL_FEATURES]
    y = dataset[TARGET]

    pipeline = build_pipeline()
    pipeline.fit(X, y)
    joblib.dump(pipeline, MODEL_PATH)

    print(f"Modelo guardado en: {MODEL_PATH}")
    print(f"Registros usados para entrenamiento final: {len(dataset)}")
    print(f"Componentes PCA conservados: {pipeline.named_steps['pca'].n_components_}")


if __name__ == "__main__":
    main()
