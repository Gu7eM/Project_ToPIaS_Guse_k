from __future__ import annotations

from io import BytesIO
from pathlib import Path
from urllib.request import urlopen
import zipfile

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import GroupShuffleSplit
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


DATASET_URL = "https://archive.ics.uci.edu/static/public/186/wine+quality.zip"
DATASET_DOI = "https://doi.org/10.24432/C56S3T"
PAPER_DOI = "https://doi.org/10.1016/j.dss.2009.05.016"

NUMERIC_FEATURES = [
    "fixed_acidity",
    "volatile_acidity",
    "citric_acid",
    "residual_sugar",
    "chlorides",
    "free_sulfur_dioxide",
    "total_sulfur_dioxide",
    "density",
    "pH",
    "sulphates",
    "alcohol",
]
CATEGORICAL_FEATURES = ["color"]
FEATURE_COLUMNS = NUMERIC_FEATURES + CATEGORICAL_FEATURES
TARGET_COLUMN = "quality"
EXPECTED_FILES = ("winequality-red.csv", "winequality-white.csv")


def _extract_csvs(zip_bytes: bytes, data_dir: Path) -> None:
    """Извлечь из официального архива только два исходных CSV-файла."""
    data_dir.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(BytesIO(zip_bytes)) as archive:
        members = {Path(name).name: name for name in archive.namelist()}
        missing = [name for name in EXPECTED_FILES if name not in members]
        if missing:
            raise ValueError(f"В архиве UCI отсутствуют файлы: {missing}")
        for filename in EXPECTED_FILES:
            with archive.open(members[filename]) as source, (data_dir / filename).open("wb") as target:
                target.write(source.read())


def load_wine_data(data_dir: str | Path = "data", download: bool = True) -> pd.DataFrame:
    """Загрузить, объединить и вернуть красные и белые вина из UCI.

    Если оба CSV уже лежат в data_dir, используется локальная копия.
    Иначе при download=True скачивается официальный ZIP-архив UCI.
    """
    data_dir = Path(data_dir)
    data_dir.mkdir(parents=True, exist_ok=True)
    paths = {name: data_dir / name for name in EXPECTED_FILES}

    if not all(path.is_file() for path in paths.values()):
        if not download:
            missing = [str(path) for path in paths.values() if not path.is_file()]
            raise FileNotFoundError(
                "Не найдены исходные CSV-файлы: " + ", ".join(missing)
                + ". Скачайте официальный архив UCI и поместите оба CSV в папку data."
            )
        try:
            with urlopen(DATASET_URL, timeout=45) as response:
                archive_bytes = response.read()
            _extract_csvs(archive_bytes, data_dir)
        except Exception as exc:
            raise RuntimeError(
                "Не удалось автоматически загрузить архив UCI. Проверьте подключение к интернету "
                "или скачайте архив вручную: " + DATASET_URL
                + ". Извлеките winequality-red.csv и winequality-white.csv в папку data."
            ) from exc

    red = pd.read_csv(paths[EXPECTED_FILES[0]], sep=";")
    white = pd.read_csv(paths[EXPECTED_FILES[1]], sep=";")

    # В официальных CSV пробелы в именах признаков; нормализуем их до snake_case.
    for frame in (red, white):
        frame.columns = [str(column).strip().replace(" ", "_") for column in frame.columns]

    expected_columns = set(NUMERIC_FEATURES + [TARGET_COLUMN])
    for name, frame in (("красное", red), ("белое", white)):
        if set(frame.columns) != expected_columns:
            raise ValueError(
                f"Неожиданная структура файла для {name} вина. "
                f"Ожидались столбцы {sorted(expected_columns)}, получены {sorted(frame.columns)}."
            )

    # Создаём категориальный признак по принадлежности к исходному CSV-файлу.
    red["color"] = "red"
    white["color"] = "white"
    combined = pd.concat([red, white], ignore_index=True)

    for column in NUMERIC_FEATURES + [TARGET_COLUMN]:
        combined[column] = pd.to_numeric(combined[column], errors="raise")
    combined[TARGET_COLUMN] = combined[TARGET_COLUMN].astype(int)
    combined["color"] = combined["color"].astype(str)
    return combined


def validate_dataset(df: pd.DataFrame) -> dict:
    """Проверить структуру, пропуски, числовые значения и дубликаты."""
    required = set(FEATURE_COLUMNS + [TARGET_COLUMN])
    missing_columns = sorted(required - set(df.columns))
    if missing_columns:
        raise ValueError(f"В таблице отсутствуют обязательные столбцы: {missing_columns}")

    numeric = df[NUMERIC_FEATURES + [TARGET_COLUMN]].apply(pd.to_numeric, errors="coerce")
    non_numeric = int(numeric.isna().sum().sum() - df[NUMERIC_FEATURES + [TARGET_COLUMN]].isna().sum().sum())
    infinite_values = int(np.isinf(numeric.to_numpy(dtype=float)).sum())
    quality_numeric = pd.to_numeric(df[TARGET_COLUMN], errors="coerce")
    quality_values = sorted(quality_numeric.dropna().unique().tolist())
    color_values = sorted(df["color"].dropna().astype(str).str.lower().unique().tolist())
    quality_non_integer = int(((quality_numeric.dropna() % 1) != 0).sum())
    quality_out_of_range = int(((quality_numeric.dropna() < 0) | (quality_numeric.dropna() > 10)).sum())

    return {
        "rows": int(len(df)),
        "columns": int(df.shape[1]),
        "missing_cells": int(df[FEATURE_COLUMNS + [TARGET_COLUMN]].isna().sum().sum()),
        "non_numeric_cells": non_numeric,
        "infinite_values": infinite_values,
        "quality_non_integer_values": quality_non_integer,
        "quality_out_of_range_values": quality_out_of_range,
        "duplicate_full_rows": int(df.duplicated().sum()),
        "rows_with_repeated_feature_profile": int(df.duplicated(subset=FEATURE_COLUMNS, keep=False).sum()),
        "unique_quality_scores": quality_values,
        "color_values": color_values,
    }


def split_by_feature_groups(
    df: pd.DataFrame,
    random_state: int = 42,
) -> dict[str, pd.DataFrame | pd.Series | np.ndarray]:
    """Разделить данные примерно 60/20/20, не разнося одинаковые X между частями.

    Группы строятся по полному набору входных характеристик, включая цвет.
    Это уменьшает риск, что повторяющиеся профили попадут одновременно в train и test.
    """
    X = df[FEATURE_COLUMNS].copy().reset_index(drop=True)
    y = df[TARGET_COLUMN].copy().reset_index(drop=True)
    groups = pd.util.hash_pandas_object(X, index=False).to_numpy(dtype="uint64")

    first_split = GroupShuffleSplit(n_splits=1, test_size=0.40, random_state=random_state)
    train_idx, temporary_idx = next(first_split.split(X, y, groups=groups))

    X_temporary = X.iloc[temporary_idx]
    y_temporary = y.iloc[temporary_idx]
    groups_temporary = groups[temporary_idx]
    second_split = GroupShuffleSplit(n_splits=1, test_size=0.50, random_state=random_state + 1)
    valid_relative, test_relative = next(
        second_split.split(X_temporary, y_temporary, groups=groups_temporary)
    )
    valid_idx = temporary_idx[valid_relative]
    test_idx = temporary_idx[test_relative]

    return {
        "X_train": X.iloc[train_idx].copy(),
        "X_valid": X.iloc[valid_idx].copy(),
        "X_test": X.iloc[test_idx].copy(),
        "y_train": y.iloc[train_idx].copy(),
        "y_valid": y.iloc[valid_idx].copy(),
        "y_test": y.iloc[test_idx].copy(),
        "groups_train": groups[train_idx],
        "groups_valid": groups[valid_idx],
        "groups_test": groups[test_idx],
    }


def build_preprocessor() -> ColumnTransformer:
    """Создать обучаемые преобразования; они fit только внутри train Pipeline."""
    numeric_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )
    categorical_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("onehot", OneHotEncoder(handle_unknown="ignore")),
        ]
    )
    return ColumnTransformer(
        transformers=[
            ("numeric", numeric_pipeline, NUMERIC_FEATURES),
            ("categorical", categorical_pipeline, CATEGORICAL_FEATURES),
        ],
        remainder="drop",
    )


def build_candidate_models(random_state: int = 42) -> dict[str, Pipeline]:
    """Базовая модель, линейная регрессия и случайный лес."""
    return {
        "Базовая модель (медиана)": Pipeline(
            steps=[("preprocessor", build_preprocessor()), ("regressor", DummyRegressor(strategy="median"))]
        ),
        "Линейная регрессия": Pipeline(
            steps=[("preprocessor", build_preprocessor()), ("regressor", LinearRegression())]
        ),
        "Случайный лес": Pipeline(
            steps=[
                ("preprocessor", build_preprocessor()),
                (
                    "regressor",
                    RandomForestRegressor(
                        n_estimators=400,
                        min_samples_leaf=2,
                        max_features=1.0,
                        random_state=random_state,
                        n_jobs=-1,
                    ),
                ),
            ]
        ),
    }


def regression_metrics(y_true, y_pred) -> dict[str, float]:
    """Рассчитать метрики регрессии, включая долю прогнозов с ошибкой <= 1 балла."""
    from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    return {
        "MAE": float(mean_absolute_error(y_true, y_pred)),
        "RMSE": float(np.sqrt(mean_squared_error(y_true, y_pred))),
        "R2": float(r2_score(y_true, y_pred)),
        "В пределах 1 балла, %": float(np.mean(np.abs(y_true - y_pred) <= 1.0) * 100),
    }


def validate_prediction_input(
    sample: pd.DataFrame | dict,
    feature_columns: list[str] | tuple[str, ...] = FEATURE_COLUMNS,
) -> pd.DataFrame:
    """Проверить входные данные для демонстрации/применения модели."""
    if isinstance(sample, dict):
        sample = pd.DataFrame([sample])
    if not isinstance(sample, pd.DataFrame):
        raise TypeError("Вход должен быть словарём или pandas.DataFrame.")
    if sample.empty:
        raise ValueError("Входная таблица не содержит строк.")

    missing = [column for column in feature_columns if column not in sample.columns]
    if missing:
        raise ValueError(f"Отсутствуют обязательные признаки: {missing}")

    result = sample.loc[:, list(feature_columns)].copy()
    for column in NUMERIC_FEATURES:
        converted = pd.to_numeric(result[column], errors="coerce")
        bad_text = result[column].notna() & converted.isna()
        if bad_text.any():
            raise ValueError(f"Признак {column} содержит нечисловые значения.")
        if np.isinf(converted.dropna().to_numpy(dtype=float)).any():
            raise ValueError(f"Признак {column} содержит бесконечные значения.")
        result[column] = converted

    color_values = result["color"].astype("string").str.strip().str.lower()
    result["color"] = color_values.astype(object).where(color_values.notna(), np.nan)
    unknown_color = result["color"].notna() & ~result["color"].isin(["red", "white"])
    if unknown_color.any():
        raise ValueError("Признак color должен принимать значения 'red' или 'white'.")
    return result


def predict_quality(model, sample: pd.DataFrame | dict) -> np.ndarray:
    """Получить прогноз оценки качества после проверки структуры входа."""
    checked = validate_prediction_input(sample)
    return np.asarray(model.predict(checked), dtype=float)


def save_model_bundle(
    model,
    model_name: str,
    output_path: str | Path = "artifacts/wine_quality_model.joblib",
    validation_mae: float | None = None,
) -> Path:
    """Сохранить модель и метаданные, необходимые для последующего применения."""
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    bundle = {
        "model": model,
        "model_name": model_name,
        "feature_columns": FEATURE_COLUMNS,
        "numeric_features": NUMERIC_FEATURES,
        "categorical_features": CATEGORICAL_FEATURES,
        "target": TARGET_COLUMN,
        "validation_mae": validation_mae,
        "data_source": "UCI Machine Learning Repository, Wine Quality, dataset 186",
        "data_doi": DATASET_DOI,
    }
    joblib.dump(bundle, output_path)
    return output_path


def load_model_bundle(path: str | Path = "artifacts/wine_quality_model.joblib") -> dict:
    """Загрузить ранее сохранённую модель из доверенного локального файла."""
    return joblib.load(Path(path))
