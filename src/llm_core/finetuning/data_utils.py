"""
Data utilities for fine-tuning tasks.

This module provides functions to download, prepare, and split datasets
for classification fine-tuning.
"""

import os
import zipfile
from pathlib import Path
import requests
import pandas as pd


def download_and_unzip_spam_data(url, zip_path, extracted_path, data_file_path):
    """
    Download and extract SMS Spam Collection dataset.
    
    Downloads the spam dataset from UCI repository, extracts it,
    and renames to .tsv format.
    
    Args:
        url (str): URL to download from
        zip_path (str): Path to save zip file
        extracted_path (str): Path to extract to
        data_file_path (Path): Final path for .tsv file
    """
    if data_file_path.exists():
        print(f"{data_file_path} already exists. Skipping download and extraction.")
        return
    
    # Download
    print(f"Downloading from {url}...")
    response = requests.get(url, stream=True, timeout=60)
    response.raise_for_status()
    
    with open(zip_path, "wb") as out_file:
        for chunk in response.iter_content(chunk_size=8192):
            if chunk:
                out_file.write(chunk)
    
    print(f"Downloaded to {zip_path}")
    
    # Extract
    print(f"Extracting to {extracted_path}...")
    with zipfile.ZipFile(zip_path, "r") as zip_ref:
        zip_ref.extractall(extracted_path)
    
    # Rename file
    original_file_path = Path(extracted_path) / "SMSSpamCollection"
    os.rename(original_file_path, data_file_path)
    
    print(f"File downloaded and saved as {data_file_path}")


def create_balanced_dataset(df):
    """
    Create a balanced dataset by matching ham instances to spam count.
    
    The original dataset is heavily imbalanced (747 spam, 4,827 ham).
    This function randomly samples ham instances to match spam count.
    
    Args:
        df (pd.DataFrame): DataFrame with 'Label' column
    
    Returns:
        pd.DataFrame: Balanced dataset with equal spam/ham
    """
    # Count spam instances
    num_spam = df[df["Label"] == "spam"].shape[0]
    
    # Sample ham to match spam count
    ham_subset = df[df["Label"] == "ham"].sample(num_spam, random_state=123)
    
    # Combine
    balanced_df = pd.concat([ham_subset, df[df["Label"] == "spam"]])
    
    return balanced_df


def random_split(df, train_frac, validation_frac):
    """
    Split dataset into train/validation/test sets.
    
    Args:
        df (pd.DataFrame): Dataset to split
        train_frac (float): Fraction for training (e.g., 0.7 for 70%)
        validation_frac (float): Fraction for validation (e.g., 0.1 for 10%)
    
    Returns:
        tuple: (train_df, validation_df, test_df)
    """
    # Shuffle
    df = df.sample(frac=1, random_state=123).reset_index(drop=True)
    
    # Calculate split indices
    train_end = int(len(df) * train_frac)
    validation_end = train_end + int(len(df) * validation_frac)
    
    # Split
    train_df = df[:train_end]
    validation_df = df[train_end:validation_end]
    test_df = df[validation_end:]
    
    return train_df, validation_df, test_df


def prepare_spam_dataset(data_dir="data/spam"):
    """
    Complete pipeline to prepare spam dataset.

    Args:
        data_dir (str): Directory to save data files
    
    Returns:
        tuple: (train_df, val_df, test_df)
    """
    # Setup paths
    data_path = Path(data_dir)
    data_path.mkdir(parents=True, exist_ok=True)
    
    url = "https://archive.ics.uci.edu/static/public/228/sms+spam+collection.zip"
    zip_path = data_path / "sms_spam_collection.zip"
    extracted_path = data_path / "extracted"
    data_file_path = data_path / "SMSSpamCollection.tsv"
    
    # Download
    try:
        download_and_unzip_spam_data(url, zip_path, extracted_path, data_file_path)
    except (requests.exceptions.RequestException, TimeoutError) as e:
        print(f"Primary URL failed: {e}. Trying backup URL...")
        backup_url = "https://f001.backblazeb2.com/file/LLMs-from-scratch/sms%2Bspam%2Bcollection.zip"
        download_and_unzip_spam_data(backup_url, zip_path, extracted_path, data_file_path)
    
    # Load and process
    df = pd.read_csv(data_file_path, sep="\t", header=None, names=["Label", "Text"])
    balanced_df = create_balanced_dataset(df)
    
    # Map labels to integers
    balanced_df["Label"] = balanced_df["Label"].map({"ham": 0, "spam": 1})
    
    # Split
    train_df, val_df, test_df = random_split(balanced_df, 0.7, 0.1)
    
    # Save
    train_df.to_csv(data_path / "train.csv", index=False)
    val_df.to_csv(data_path / "validation.csv", index=False)
    test_df.to_csv(data_path / "test.csv", index=False)
    
    print(f"\nDataset prepared:")
    print(f"  Train: {len(train_df)} samples")
    print(f"  Validation: {len(val_df)} samples")
    print(f"  Test: {len(test_df)} samples")
    print(f"  Files saved in {data_path}/")
    
    return train_df, val_df, test_df
