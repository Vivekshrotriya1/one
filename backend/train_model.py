import argparse
import re
from pathlib import Path

import joblib
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline

PROJECT_ROOT = Path(__file__).resolve().parent.parent


def resolve_from_project_root(path_str: str) -> Path:
    path = Path(path_str)
    return path if path.is_absolute() else (PROJECT_ROOT / path)


def load_and_prepare_data(true_path: Path, fake_path: Path) -> pd.DataFrame:
    true_df = pd.read_csv(true_path)
    fake_df = pd.read_csv(fake_path)

    true_df["label"] = 1
    fake_df["label"] = 0

    df = pd.concat([true_df, fake_df], ignore_index=True)
    df = df.sample(frac=1.0, random_state=42).reset_index(drop=True)

    required_cols = {"title", "text", "subject"}
    missing = required_cols - set(df.columns)
    if missing:
        raise ValueError(f"Dataset missing required columns: {sorted(missing)}")

    df["title"] = df["title"].astype(str).fillna("")
    df["text"] = df["text"].astype(str).fillna("")
    df["subject"] = df["subject"].astype(str).fillna("")
    df["combined_text"] = (
        df["title"].str.strip() + " " + df["subject"].str.strip() + " " + df["text"].str.strip()
    )
    df["combined_text"] = df["combined_text"].apply(clean_text)
    df = df[df["combined_text"].str.strip() != ""]
    return df


def clean_text(text: str) -> str:
    text = text.lower()
    text = re.sub(r"http\\S+|www\\.\\S+", " ", text)
    text = re.sub(r"[^a-z\\s]", " ", text)
    text = re.sub(r"\\s+", " ", text).strip()
    return text


def train(df: pd.DataFrame):
    x = df["combined_text"]
    y = df["label"]

    x_train, x_test, y_train, y_test = train_test_split(
        x, y, test_size=0.2, random_state=42, stratify=y
    )

    pipeline = Pipeline(
        steps=[
            (
                "tfidf",
                TfidfVectorizer(
                    stop_words="english",
                    ngram_range=(1, 2),
                    min_df=2,
                    max_df=0.85,
                    sublinear_tf=True,
                ),
            ),
            ("clf", LogisticRegression(max_iter=2000, random_state=42, class_weight="balanced")),
        ]
    )

    pipeline.fit(x_train, y_train)
    y_pred = pipeline.predict(x_test)

    accuracy = accuracy_score(y_test, y_pred)
    report = classification_report(y_test, y_pred, target_names=["Fake", "True"])
    return pipeline, accuracy, report


def main():
    parser = argparse.ArgumentParser(description="Train Fake News Detection model.")
    parser.add_argument(
        "--true_csv",
        type=str,
        default="True.csv",
        help="Path to CSV file containing true news.",
    )
    parser.add_argument(
        "--fake_csv",
        type=str,
        default="Fake.csv",
        help="Path to CSV file containing fake news.",
    )
    parser.add_argument(
        "--output_model",
        type=str,
        default="models/fake_news_model.joblib",
        help="Path where trained model will be saved.",
    )
    args = parser.parse_args()

    true_path = resolve_from_project_root(args.true_csv)
    fake_path = resolve_from_project_root(args.fake_csv)
    model_path = resolve_from_project_root(args.output_model)

    if not true_path.exists():
        raise FileNotFoundError(f"True dataset not found at: {true_path}")
    if not fake_path.exists():
        raise FileNotFoundError(f"Fake dataset not found at: {fake_path}")

    df = load_and_prepare_data(true_path, fake_path)
    model, accuracy, report = train(df)

    model_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, model_path)

    print(f"Model saved to: {model_path}")
    print(f"Accuracy: {accuracy:.4f}")
    print("\nClassification Report:\n")
    print(report)


if __name__ == "__main__":
    main()
