
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT))

from src.data.load_dataset import load_dataset


def analyze_data_quality(df):
    print("\n========== DATA QUALITY ANALYSIS ==========")

    # 1. Empty values
    print("\nEmpty instructions:")
    print((df["instruction"].fillna("").str.strip() == "").sum())

    print("\nEmpty responses:")
    print((df["response"].fillna("").str.strip() == "").sum())

    # 2. Duplicate instructions
    print("\nDuplicate instructions:")
    print(df["instruction"].duplicated().sum())

    # 3. Duplicate conversation pairs
    print("\nDuplicate conversation pairs:")
    print(
        df.duplicated(
            subset=["instruction", "response"]
        ).sum()
    )

    # 4. Text length analysis
    df = df.copy()

    df["instruction_length"] = (
        df["instruction"].fillna("").str.split().str.len()
    )

    df["response_length"] = (
        df["response"].fillna("").str.split().str.len()
    )

    print("\nInstruction length statistics:")
    print(df["instruction_length"].describe())

    print("\nResponse length statistics:")
    print(df["response_length"].describe())

    # 5. Very short conversations
    print("\nInstructions with 2 words or less:")
    print((df["instruction_length"] <= 2).sum())

    print("\nResponses with 2 words or less:")
    print((df["response_length"] <= 2).sum())

    # 6. Category and intent relationship
    print("\nUnique intents per category:")
    print(df.groupby("category")["intent"].nunique())

    print("\nCategory and intent distribution:")
    print(
        df.groupby(["category", "intent"])
        .size()
        .sort_values(ascending=False)
    )


def explore_dataset():
    df = load_dataset()

    print("\n========== DATASET OVERVIEW ==========")

    # 1. Dataset structure
    print("\nShape:")
    print(df.shape)

    print("\nColumns:")
    print(df.columns.tolist())

    print("\nData types:")
    print(df.dtypes)

    print("\nFirst 5 rows:")
    print(df.head())

    # 2. Missing values
    print("\nMissing values:")
    print(df.isnull().sum())

    # 3. Duplicate rows
    print("\nDuplicate rows:")
    print(df.duplicated().sum())

    # 4. Unique values
    print("\nUnique values per column:")
    print(df.nunique())

    # 5. Category distribution
    print("\nCategory distribution:")
    print(df["category"].value_counts())

    # 6. Intent distribution
    print("\nIntent distribution (Top 15):")
    print(df["intent"].value_counts().head(15))

    # 7. Conversation examples
    print("\nInstruction examples:")
    for instruction in df["instruction"].head(5):
        print(f"- {instruction}")

    print("\nResponse examples:")
    for response in df["response"].head(5):
        print(f"- {response}")

    # 8. Advanced data quality analysis
    analyze_data_quality(df)

def inspect_suspicious_data(df):
    print("\n========== REPEATED INSTRUCTIONS ==========")

    repeated = df[
        df["instruction"].duplicated(keep=False)
    ]

    print(
        repeated[
            ["instruction", "category", "intent", "response"]
        ].head(10).to_string(index=False)
    )

    print("\n========== VERY SHORT INSTRUCTIONS ==========")

    short = df[
        df["instruction"].str.split().str.len() <= 2
    ]

    print(short[["instruction", "category", "intent"]].head(20))

    print("\n========== FLAGS ==========")

    print(df["flags"].value_counts().head(15))



if __name__ == "__main__":
    df = load_dataset()
    explore_dataset()
    inspect_suspicious_data(df)
