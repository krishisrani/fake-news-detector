"""
Model Training Script for Fake News Detector
----------------------------------------------
This script trains a Logistic Regression model on the Kaggle Fake News Dataset.
It performs text preprocessing, TF-IDF vectorization, and saves the trained model.

Dataset: https://www.kaggle.com/datasets/clmentbisaillon/fake-and-real-news-dataset
Place 'True.csv' and 'Fake.csv' in the 'data/' folder before running.

Usage: python train_model.py
"""

import os
import re
import pickle
import pandas as pd
import numpy as np
import nltk
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, classification_report
from config import Config


# Download required NLTK data
nltk.download('stopwords', quiet=True)
nltk.download('wordnet', quiet=True)
nltk.download('punkt', quiet=True)


def load_dataset():
    """Load and combine the True and Fake news CSV files."""
    true_path = os.path.join(Config.DATA_DIR, 'True.csv')
    fake_path = os.path.join(Config.DATA_DIR, 'Fake.csv')

    if not os.path.exists(true_path) or not os.path.exists(fake_path):
        print("ERROR: Dataset files not found!")
        print(f"Please download from Kaggle and place in: {Config.DATA_DIR}")
        print("  - True.csv")
        print("  - Fake.csv")
        print("\nDataset link: https://www.kaggle.com/datasets/clmentbisaillon/fake-and-real-news-dataset")
        return None

    # Load both datasets
    true_df = pd.read_csv(true_path)
    fake_df = pd.read_csv(fake_path)

    # Add labels: 1 = Real, 0 = Fake
    true_df['label'] = 1
    fake_df['label'] = 0

    # Combine title and text into a single column for better prediction
    true_df['content'] = true_df['title'] + ' ' + true_df['text']
    fake_df['content'] = fake_df['title'] + ' ' + fake_df['text']

    # Merge both datasets
    df = pd.concat([true_df, fake_df], ignore_index=True)

    # Shuffle the data so model doesn't learn order
    df = df.sample(frac=1, random_state=42).reset_index(drop=True)

    print(f"[OK] Dataset loaded: {len(true_df)} real + {len(fake_df)} fake = {len(df)} total articles")
    return df


def preprocess_text(text):
    """
    Clean and preprocess a single text string.
    Steps: lowercase -> remove URLs -> remove special chars -> 
           remove stopwords -> lemmatize
    """
    lemmatizer = WordNetLemmatizer()
    stop_words = set(stopwords.words('english'))

    # Convert to lowercase
    text = str(text).lower()

    # Remove URLs
    text = re.sub(r'http\S+|www\S+', '', text)

    # Remove email addresses
    text = re.sub(r'\S+@\S+', '', text)

    # Remove special characters and numbers
    text = re.sub(r'[^a-z\s]', '', text)

    # Remove extra whitespace
    text = re.sub(r'\s+', ' ', text).strip()

    # Tokenize, remove stopwords, and lemmatize
    words = text.split()
    words = [lemmatizer.lemmatize(w) for w in words if w not in stop_words and len(w) > 2]

    return ' '.join(words)


def train_model():
    """Main training pipeline."""
    print("=" * 60)
    print("  Fake News Detector - Model Training")
    print("=" * 60)
    print()

    # Step 1: Load data
    print("[1/5] Loading dataset...")
    df = load_dataset()
    if df is None:
        return

    # Step 2: Preprocess text
    print("[2/5] Preprocessing text (this may take a few minutes)...")
    df['cleaned'] = df['content'].apply(preprocess_text)
    print(f"  Processed {len(df)} articles.")

    # Step 3: TF-IDF Vectorization
    print("[3/5] Creating TF-IDF features...")
    vectorizer = TfidfVectorizer(max_features=10000, ngram_range=(1, 2))
    X = vectorizer.fit_transform(df['cleaned'])
    y = df['label']
    print(f"  Feature matrix shape: {X.shape}")

    # Step 4: Train/Test split and model training
    print("[4/5] Training Logistic Regression model...")
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    model = LogisticRegression(max_iter=1000, C=1.0, random_state=42)
    model.fit(X_train, y_train)

    # Evaluate
    y_pred = model.predict(X_test)
    accuracy = accuracy_score(y_test, y_pred)
    print(f"\n  Model Accuracy: {accuracy:.4f} ({accuracy * 100:.2f}%)")
    print("\n  Classification Report:")
    print(classification_report(y_test, y_pred, target_names=['Fake', 'Real']))

    # Step 5: Save model and vectorizer
    print("[5/5] Saving model and vectorizer...")
    os.makedirs(os.path.dirname(Config.MODEL_PATH), exist_ok=True)

    with open(Config.MODEL_PATH, 'wb') as f:
        pickle.dump(model, f)
    print(f"  Model saved: {Config.MODEL_PATH}")

    with open(Config.VECTORIZER_PATH, 'wb') as f:
        pickle.dump(vectorizer, f)
    print(f"  Vectorizer saved: {Config.VECTORIZER_PATH}")

    print("\n" + "=" * 60)
    print("  Training complete! You can now run the web app.")
    print("=" * 60)


if __name__ == '__main__':
    train_model()
