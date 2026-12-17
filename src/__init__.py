"""
Пакет для загрузки, валидации и моделирования качества вина.

Предоставляет доступ к основным функциям и константам для работы с датасетом Wine Quality.
"""

from .wine_quality_project import (
    #Основные константы
    DATASET_URL,
    DATASET_DOI,
    PAPER_DOI,
    NUMERIC_FEATURES,
    CATEGORICAL_FEATURES,
    FEATURE_COLUMNS,
    TARGET_COLUMN,
    #Функции
    load_wine_data,
    validate_dataset,
    split_by_feature_groups,
    build_preprocessor,
    build_candidate_models,
    regression_metrics,
    validate_prediction_input,
    predict_quality,
    save_model_bundle,
    load_model_bundle,
)

__all__ = [
    "DATASET_URL",
    "DATASET_DOI",
    "PAPER_DOI",
    "NUMERIC_FEATURES",
    "CATEGORICAL_FEATURES",
    "FEATURE_COLUMNS",
    "TARGET_COLUMN",
    "load_wine_data",
    "validate_dataset",
    "split_by_feature_groups",
    "build_preprocessor",
    "build_candidate_models",
    "regression_metrics",
    "validate_prediction_input",
    "predict_quality",
    "save_model_bundle",
    "load_model_bundle",
]