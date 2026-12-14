import os
import glob
import pandas as pd
import numpy as np
from sklearn.preprocessing import LabelEncoder
'''
DATA_DIR = "data"
OUTPUT_FILE = "data/ciciot2023_curated_subset.csv"
'''
#tempcode
DATA_DIR = "data/archive (1)"
OUTPUT_FILE = "data/cicids2018.csv"
#tempcode
# Configuration: (High-Level Category, Target Sample Quota)
# Setting sample quota to None retains 100% of the available rows.
FILE_CONFIG = ['02-14-2018','02-15-2018','02-16-2018','02-21-2018','02-22-2018','02-23-2018','02-28-2018','03-01-2018','03-02-2018']

def preprocess_dataset(data_dir: str = DATA_DIR, output_file: str = OUTPUT_FILE):
    """
    Curates raw CICIoT2023 CSV files by mapping granular sub-folder attack types
    into 7 high-level parent categories, sampling rows according to configured quotas,
    sanitizing invalid numerical values, and encoding target labels.
    """
    processed_dfs = []
    print("Starting CICIoT2023 file aggregation and sub-class mapping...")
    
    for file_key in FILE_CONFIG:
        matching_files = glob.glob(os.path.join(data_dir, f"*{file_key}*.csv"))
        if not matching_files:
            print(f"[WARNING] Skipping missing raw file key: {file_key}")
            continue
            
        filepath = matching_files[0]
        df = pd.read_csv(filepath)
        
        # Map sub-folder attack to parent category
        
        # Remove raw sub-class label column to prevent duplicated target columns
            
        processed_dfs.append(df)
        print(f"Loaded {len(df):>7} rows from {os.path.basename(filepath)}")
        
    if not processed_dfs:
        raise FileNotFoundError(f"No matching CSV files found in directory: {data_dir}")
        
    # Combine into master dataframe
    master_df = pd.concat(processed_dfs, ignore_index=True)
    
    # Clean non-finite floating point numbers and missing values
    print("Sanitizing infinite values and dropping nulls...")
    master_df = master_df.replace([np.inf, -np.inf], np.nan).dropna()
    
    # Encode parent labels into numerical targets (0 to 6)
    label_encoder = LabelEncoder()
    master_df['label_encoded'] = label_encoder.fit_transform(master_df['Label'])
    
    # Build class mapping reference dict
    class_mapping = dict(zip(label_encoder.classes_, label_encoder.transform(label_encoder.classes_)))
    print(f"Label Encoding Map: {class_mapping}")
    
    # Save curated output CSV
    os.makedirs(os.path.dirname(output_file), exist_ok=True)
    master_df.to_csv(output_file, index=False)
    print(f"[SUCCESS] Curated dataset saved to {output_file} | Shape: {master_df.shape}")
    
    return master_df, class_mapping

if __name__ == "__main__":
    preprocess_dataset()
