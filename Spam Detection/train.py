from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix, recall_score
from sklearn.model_selection import (
    StratifiedKFold,
    cross_val_predict,
    train_test_split,
)
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import Pipeline


# Порядок столбцов в массивах средних значений и стандартных отклонений.
ACCURACY, RECALL_HAM, RECALL_SPAM = 0, 1, 2


def load_data():
    df = pd.read_csv("data/spam.csv", encoding="cp1252")
    extra_columns = ["Unnamed: 2", "Unnamed: 3", "Unnamed: 4"]
    df[extra_columns] = df[extra_columns].fillna("")
    df["v2"] = df[["v2"] + extra_columns].agg(" ".join, axis=1).str.strip()
    df.drop(columns=extra_columns, inplace=True)
    df.drop_duplicates(keep="first", inplace=True)
    return df


def prepare_data(df):
    # x — тексты SMS, из которых модель получит числовые признаки.
    x = df["v2"]
    # y — правильные ответы. Спам обозначаем единицей, обычное SMS — нулём.
    y = df["v1"].map({"spam": 1, "ham": 0})

    # 80% оставляем для обучения и кросс-валидации. Остальные 20% дают
    # около тысячи SMS для независимой проверки, в том числе примеры спама.
    # Стратификация сохраняет примерное соотношение классов в обеих частях.
    return train_test_split(x, y, test_size=0.2, stratify=y, random_state=42)


def create_models():
    # TF-IDF превращает текст в числа. L2-нормализация приводит длину
    # каждого ненулевого вектора к единице. Словарь обучается внутри Pipeline.
    nb_pipeline = Pipeline([
        ("tfidf", TfidfVectorizer(norm="l2")),
        # До анализа слов задаём классам равные вероятности (по 0,5).
        ("model", MultinomialNB(fit_prior=False)),
    ])
    lr_pipeline = Pipeline([
        ("tfidf", TfidfVectorizer(norm="l2")),
        # Веса классов зависят от их частот в текущей обучающей части.
        # Ошибка на редком классе (спам) получает больший вес.
        ("model", LogisticRegression(class_weight="balanced")),
    ])
    return {"MultinomialNB": nb_pipeline, "LogisticRegression": lr_pipeline}


def calculate_metrics(y_train, predictions, splits):
    scores = []
    for _, val_idx in splits:
        actual = y_train.iloc[val_idx]
        predicted = predictions[val_idx]
        scores.append([
            accuracy_score(actual, predicted),
            recall_score(actual, predicted, pos_label=0),
            recall_score(actual, predicted, pos_label=1),
        ])
    scores = np.array(scores)
    return scores.mean(axis=0), scores.std(axis=0)


def evaluate_models(models, x_train, y_train):
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    splits = list(cv.split(x_train, y_train))
    results = {}

    for name, model in models.items():
        # Для каждой SMS получаем прогноз модели, которая её не видела.
        predictions = cross_val_predict(model, x_train, y_train, cv=splits)
        mean, std = calculate_metrics(y_train, predictions, splits)
        results[name] = {"mean": mean, "std": std, "predictions": predictions}

    return results


def select_best_model(results):
    nb = results["MultinomialNB"]
    lr = results["LogisticRegression"]
    nb_mean = nb["mean"][RECALL_SPAM]
    lr_mean = lr["mean"][RECALL_SPAM]

    if nb_mean > lr_mean or (
        nb_mean == lr_mean and nb["std"][RECALL_SPAM] < lr["std"][RECALL_SPAM]
    ):
        return "MultinomialNB"
    return "LogisticRegression"


def evaluate_final_model(model, x_train, y_train, x_test, y_test):
    model.fit(x_train, y_train)
    y_pred = model.predict(x_test)
    recall_spam = recall_score(y_test, y_pred, pos_label=1)
    _, fp, fn, _ = confusion_matrix(y_test, y_pred, labels=[0, 1]).ravel()

    if fp > fn:
        error = "Обычные сообщения чаще ошибочно определяются как спам."
    elif fn > fp:
        error = "Спам чаще принимается за обычные сообщения."
    elif fp == 0:
        error = "Ошибок не обнаружено."
    else:
        error = "Оба типа ошибок встречаются одинаково часто."

    return recall_spam, error


def plot_accuracy(results):
    names = list(results)
    accuracy = [results[name]["mean"][ACCURACY] for name in names]
    fig, ax = plt.subplots(figsize=(7, 5))
    bars = ax.bar(names, accuracy, width=0.5)
    ax.bar_label(bars, fmt="%.4f", padding=3)
    ax.set_title("Сравнение Accuracy моделей")
    ax.set_ylabel("Accuracy")
    ax.set_ylim(0, 1.1)
    ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()


def plot_recall(results):
    positions = np.arange(2)
    width = 0.35
    fig, ax = plt.subplots(figsize=(8, 5))

    for i, name in enumerate(results):
        mean = results[name]["mean"]
        values = [mean[RECALL_HAM], mean[RECALL_SPAM]]
        offset = (i - 0.5) * width
        bars = ax.bar(positions + offset, values, width, label=name)
        ax.bar_label(bars, fmt="%.4f", padding=3)

    ax.set_xticks(positions, ["Ham", "Spam"])
    ax.set_title("Сравнение Recall по классам")
    ax.set_ylabel("Recall")
    ax.set_ylim(0, 1.2)
    ax.legend(loc="upper center", ncol=2)
    ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()


def plot_errors(results, x_train, y_train):
    errors = pd.DataFrame({"length": x_train.str.len(), "actual": y_train})
    for name, result in results.items():
        # Среди настоящего спама прогноз 0 означает пропуск.
        errors[name] = result["predictions"] == 0

    spam = errors[errors["actual"] == 1].copy()
    spam["length_group"] = pd.cut(
        spam["length"],
        bins=[0, 50, 100, 150, np.inf],
        labels=["1–50", "51–100", "101–150", "Более 150"],
    )
    # Среднее логических значений даёт долю пропусков в каждой группе.
    groups = spam.groupby("length_group", observed=False)
    error_rates = groups[list(results)].mean() * 100
    counts = groups.size()
    ax = error_rates.plot(kind="bar", figsize=(10, 6), rot=0)
    for bars in ax.containers:
        ax.bar_label(bars, fmt="%.2f%%", padding=3)

    ax.set_xticklabels([f"{group}\n{count} SMS" for group, count in counts.items()])
    ax.set_title("Как часто модели пропускают спам разной длины")
    ax.set_xlabel("Длина сообщения в символах и число спам-сообщений в группе")
    ax.set_ylabel("Доля пропущенного спама (%)")
    ax.set_ylim(0, 110)
    ax.set_yticks(np.arange(0, 101, 20))
    ax.legend()
    ax.grid(axis="y", alpha=0.3)
    ax.figure.tight_layout()


def main():
    df = load_data()
    x_train, x_test, y_train, y_test = prepare_data(df)
    models = create_models()
    results = evaluate_models(models, x_train, y_train)

    plot_accuracy(results)
    plot_recall(results)
    plot_errors(results, x_train, y_train)

    best_name = select_best_model(results)
    best_model = models[best_name]
    recall_spam, error = evaluate_final_model(best_model, x_train, y_train, x_test, y_test)

    Path("models").mkdir(exist_ok=True)
    joblib.dump(best_model, "models/spam_model.joblib")

    print(f"Лучшая модель — {best_name}.")
    print(f"Recall спама на новых данных — {recall_spam:.4f}.")
    print(error)
    plt.show()


if __name__ == "__main__":
    main()
