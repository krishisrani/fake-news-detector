"""
Download the Fake and Real News Dataset from Kaggle.
"""
import os
import shutil
import kagglehub

DATA_DIR = os.path.join(os.path.dirname(__file__), 'data')

print("Downloading Fake and Real News Dataset from Kaggle...")
print("(This may ask you to authenticate on first run)\n")

# Download the dataset
path = kagglehub.dataset_download("clmentbisaillon/fake-and-real-news-dataset")
print(f"\nDataset downloaded to: {path}")

# Copy the CSV files to our data/ folder
os.makedirs(DATA_DIR, exist_ok=True)

for filename in ['True.csv', 'Fake.csv']:
    src = os.path.join(path, filename)
    dst = os.path.join(DATA_DIR, filename)
    if os.path.exists(src):
        shutil.copy2(src, dst)
        size_mb = os.path.getsize(dst) / (1024 * 1024)
        print(f"[OK] Copied {filename} ({size_mb:.1f} MB) -> data/{filename}")
    else:
        print(f"[WARNING] {filename} not found in download path")

print("\nDone! You can now run: python train_model.py")
