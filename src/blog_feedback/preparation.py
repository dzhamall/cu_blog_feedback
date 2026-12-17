from pathlib import Path

from .data import load_blogfeedback
from .selected_features import TOP50_FEATURES


def prepare_data():
    """Подготовить выборки BlogFeedback для обучения и оценки моделей регрессии.

    Данные загружаются из архива data/raw/blogfeedback.zip в репозитории.

    Возвращает
    ----------
    data : dict
        Словарь с ключами "train", "validation" и "test". В архиве проекта
        train содержит 52 397 строк исходной обучающей выборки, validation —
        3 503 строки за февраль 2012 года, test — 3 607 строк за 5–31 марта.
        Наблюдения за 1–4 марта пропускаются.

        Для каждой выборки data[split]["X"] — pandas.DataFrame с одинаковыми
        276 столбцами признаков в одном порядке. Постоянные признаки
        определяются на train и удаляются из всех трёх выборок.
        data[split]["y"] — pandas.Series с тем же индексом, что и X.
        Значения y — число комментариев за следующие 24 часа в исходной шкале.
    top50 : list[str]
        Фиксированный упорядоченный список из 50 названий столбцов X,
        отобранных на обучающей выборке. Чтобы использовать все признаки,
        берите X целиком. Для сокращённого набора применяйте top50 к каждой X.

    Пример
    ------
    >>> data, top50 = prepare_data()
    >>> X_train, y_train = data["train"]["X"], data["train"]["y"]
    >>> X_train_top50 = X_train[top50]
    >>> X_val_top50 = data["validation"]["X"][top50]
    >>> X_test_top50 = data["test"]["X"][top50]
    """
    project_root = Path(__file__).resolve().parents[2]
    train, dated = load_blogfeedback(project_root / "data/raw/blogfeedback.zip")
    splits = {
        "train": train,
        "validation": dated.loc[dated["pred_time"] < "2012-03-01"],
        "test": dated.loc[dated["pred_time"] >= "2012-03-05"],
    }

    counts = train.drop(columns="target").nunique(dropna=False)
    features = counts[counts != 1].index
    prepared_data = {
        name: {"X": frame.loc[:, features], "y": frame["target"]}
        for name, frame in splits.items()
    }

    missing = [name for name in TOP50_FEATURES if name not in features]
    if missing:
        raise ValueError(
            f"В подготовленных данных отсутствуют признаки из топ-50: {missing}"
        )
    return prepared_data, list(TOP50_FEATURES)
