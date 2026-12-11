
from pathlib import Path
import pandas as pd
from datasets import load_dataset as hf_load_dataset


RAW_PATH = Path("data/raw/support_data.csv")


def load_dataset():
    if RAW_PATH.exists():
        print("Loading dataset from raw folder...")
        return pd.read_csv(RAW_PATH)

    print("Downloading dataset from Hugging Face...")

    dataset = hf_load_dataset(
        "bitext/Bitext-customer-support-llm-chatbot-training-dataset",
        split="train"
    )

    df = dataset.to_pandas()

    RAW_PATH.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(RAW_PATH, index=False)

    print(f"Dataset saved to {RAW_PATH}")

    return df


if __name__ == "__main__":
    df = load_dataset()
    print(f"Dataset shape: {df.shape}")
    print(f"Dataset shape: {df.head()}")
    print(f"Dataset shape: {df.columns}")
