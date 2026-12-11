
import json
from pathlib import Path
import sys

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT))

from sklearn.model_selection import GroupShuffleSplit

from src.data.load_dataset import load_dataset
from src.preprocessing.normalization import normalize_dataset
from src.preprocessing.tokenization import load_tokenizer, format_chat


PROCESSED_PATH = Path("data/processed/support_data_clean.csv")
SPLITS_DIR = Path("data/splits")


def clean_dataset(df):
    df = df.dropna(subset=["instruction", "response"]).copy()

    df = normalize_dataset(df)

    df = df[
        (df["instruction"] != "")
        & (df["response"] != "")
    ].copy()

    df = df.drop_duplicates(
        subset=["instruction", "response"]
    ).reset_index(drop=True)

    return df


def split_dataset(df):
    splitter = GroupShuffleSplit(
        n_splits=1,
        test_size=0.2,
        random_state=42
    )

    train_idx, temp_idx = next(
        splitter.split(
            df,
            groups=df["instruction"]
        )
    )

    train_df = df.iloc[train_idx].copy()
    temp_df = df.iloc[temp_idx].copy()

    splitter = GroupShuffleSplit(
        n_splits=1,
        test_size=0.5,
        random_state=42
    )

    val_idx, test_idx = next(
        splitter.split(
            temp_df,
            groups=temp_df["instruction"]
        )
    )

    val_df = temp_df.iloc[val_idx].copy()
    test_df = temp_df.iloc[test_idx].copy()

    return train_df, val_df, test_df


def format_dataset(df, tokenizer):
    df = df.copy()

    df["text"] = [
        format_chat(row["instruction"], row["response"], tokenizer)
        for _, row in df.iterrows()
    ]

    return df


def save_jsonl(df, path):
    with open(path, "w", encoding="utf-8") as file:
        for row in df.to_dict("records"):
            file.write(
                json.dumps(row, ensure_ascii=False) + "\n"
            )


def prepare():
    df = load_dataset()

    print(f"Raw dataset: {len(df)} rows")

    df = clean_dataset(df)

    print(f"Cleaned dataset: {len(df)} rows")

    PROCESSED_PATH.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(PROCESSED_PATH, index=False)

    train_df, val_df, test_df = split_dataset(df)

    tokenizer = load_tokenizer()

    train_df = format_dataset(train_df, tokenizer)
    val_df = format_dataset(val_df, tokenizer)
    test_df = format_dataset(test_df, tokenizer)

    SPLITS_DIR.mkdir(parents=True, exist_ok=True)

    save_jsonl(train_df, SPLITS_DIR / "train.jsonl")
    save_jsonl(val_df, SPLITS_DIR / "validation.jsonl")
    save_jsonl(test_df, SPLITS_DIR / "test.jsonl")

    print("\nDataset preparation completed!")
    print(f"Train: {len(train_df)}")
    print(f"Validation: {len(val_df)}")
    print(f"Test: {len(test_df)}")

    print(
        "\nTotal:",
        len(train_df) + len(val_df) + len(test_df)
    )


if __name__ == "__main__":
    prepare()
