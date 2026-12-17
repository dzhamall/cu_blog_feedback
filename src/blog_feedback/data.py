from datetime import datetime
from pathlib import Path, PurePosixPath
from zipfile import ZipFile

import pandas as pd


def load_blogfeedback(archive_path: str | Path) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Прочитать обучающие данные и датированные наблюдения из архива BlogFeedback."""
    columns = [f"feature_{i}" for i in range(1, 281)] + ["target"]
    dated_parts = []

    with ZipFile(archive_path) as archive:
        paths = sorted(PurePosixPath(name) for name in archive.namelist())
        train_paths = [path for path in paths if path.name == "blogData_train.csv"]
        if len(train_paths) != 1:
            raise ValueError("В архиве ожидается один файл blogData_train.csv")
        with archive.open(str(train_paths[0])) as source:
            train = pd.read_csv(source, header=None, names=columns)

        for path in paths:
            if path.match("blogData_test-*.csv"):
                date_text = path.stem.removeprefix("blogData_test-")
                prediction_time = datetime.strptime(date_text, "%Y.%m.%d.%H_%M")
                with archive.open(str(path)) as source:
                    part = pd.read_csv(source, header=None, names=columns)
                part["pred_time"] = prediction_time
                dated_parts.append(part)

    if not dated_parts:
        raise ValueError("В архиве отсутствуют датированные файлы blogData_test-*.csv")
    return train, pd.concat(dated_parts, ignore_index=True)
