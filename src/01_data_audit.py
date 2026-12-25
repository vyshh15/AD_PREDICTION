import pandas as pd
import os

# --------------------------------------------------
# Project paths
# --------------------------------------------------

RAW_DIR = "../data/raw"

print("=" * 60)
print("ADNI ALZHEIMER'S PROJECT - DATA AUDIT")
print("=" * 60)

# --------------------------------------------------
# Check files
# --------------------------------------------------

print("\nFiles available in data/raw:\n")

for file in sorted(os.listdir(RAW_DIR)):
    print(file)