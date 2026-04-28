# check_hepatitis.py
import pandas as pd
import os

filepath = "data/hepatitis.data"

print(f"File exists: {os.path.exists(filepath)}")

if os.path.exists(filepath):
    # Check file size
    size = os.path.getsize(filepath)
    print(f"File size: {size} bytes")
    
    # Read first few lines raw
    print("\nFirst 5 lines of file:")
    with open(filepath, 'r') as f:
        for i, line in enumerate(f):
            if i < 5:
                print(f"  Line {i+1}: {line[:100]}...")
            else:
                break
    
    # Try to load with pandas
    print("\nAttempting to load with pandas...")
    try:
        columns = ['CLASS', 'AGE', 'SEX', 'STEROID', 'ANTIVIRALS', 'FATIGUE',
                   'MALAISE', 'ANOREXIA', 'LIVER_BIG', 'LIVER_FIRM', 'SPLEEN_PALPABLE',
                   'SPIDERS', 'ASCITES', 'VARICES', 'BILIRUBIN', 'ALK_PHOSPHATE',
                   'SGOT', 'ALBUMIN', 'PROTIME', 'HISTOLOGY']
        
        df = pd.read_csv(filepath, header=None, names=columns, na_values=['?'], sep=r'\s+')
        print(f"Raw loaded: {len(df)} rows")
        print(f"Columns: {df.columns.tolist()}")
        print(f"\nFirst 3 rows:\n{df.head(3)}")
        
        # Check CLASS column
        print(f"\nCLASS unique values: {df['CLASS'].unique()}")
        print(f"CLASS value counts:\n{df['CLASS'].value_counts()}")
        
    except Exception as e:
        print(f"Error loading: {e}")