import pandas as pd
import numpy as np
from datasets import Dataset
from sklearn.model_selection import train_test_split
from sklearn.utils.class_weight import compute_class_weight

from config import DATA_PATH, LABEL_TO_ID, NUM_LABELS


def load_and_prepare_data():
    print(f"Loading data from {DATA_PATH}...")
    df = pd.read_csv(DATA_PATH)

    # Normalize text and label columns
    df["text"] = df["text"].astype(str).str.strip()
    df["intent"] = df["intent"].astype(str).str.lower().str.strip()

    # Map textual labels to IDs
    df["label"] = df["intent"].map(LABEL_TO_ID)

    # Drop bad rows
    df = df.dropna(subset=["label", "text"])
    df = df[df["text"].str.len() > 0]
    df["label"] = df["label"].astype(int)

    # Stratified split keeps label ratios in train/val
    train_df, test_df = train_test_split(
        df,
        test_size=0.2,
        random_state=42,
        stratify=df["label"],
    )

    # Compute class weights from train split only (avoid leakage)
    classes = np.arange(NUM_LABELS)
    class_weights = compute_class_weight(
        class_weight="balanced",
        classes=classes,
        y=train_df["label"].values,
    ).astype(np.float32)

    train_dataset = Dataset.from_pandas(train_df[["text", "label"]], preserve_index=False)
    test_dataset = Dataset.from_pandas(test_df[["text", "label"]], preserve_index=False)

    print("Class weights (train split):", class_weights)
    return train_dataset, test_dataset, class_weights


if __name__ == "__main__":
    train_ds, test_ds, class_w = load_and_prepare_data()
    print(f"Training samples ready: {len(train_ds)}")
    print(f"Validation samples ready: {len(test_ds)}")
    print(f"Class weights: {class_w}")
    print(f"Example format: {train_ds[0]}")