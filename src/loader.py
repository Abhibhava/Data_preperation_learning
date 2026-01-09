import pandas as pd
from pathlib import Path
import chardet
import numpy as np

encoding =""
path = Path("C:/Users/manan/OneDrive/Desktop/Diabetes_data_prep/data/Diabetes Missing Data.csv")

def detect_encoding(file_path : Path) -> str :
    """Detect the encoding of a file."""
    with open(file_path, "rb") as file : 
        result = chardet.detect(file.read(100000))
    return result['encoding']


def create_dataframe(file_path : Path, encoding : str) -> pd.DataFrame :
    """Load CSV file into a DataFrame.""" 
    df = pd.read_csv(file_path,encoding=encoding)
    return df


def basic_info(df : pd.DataFrame) :
    """Printing basic information about the DataFrame."""
    print("="*50)
    print("BASIC INFORMATION")
    print("="*50)
    print(f"\nShape : {df.shape} (Rows : {df.shape[0]}, Columns : {df.shape[1]})")
    print(f"\nMemory Usage : {df.memory_usage(deep=True).sum() / (1024):.2f} KB")
    print(f"\nColumn types:\n{df.dtypes.value_counts()}")



def missing_data_analysis(df : pd.DataFrame) : 
    """Analysis on missing data in the DataFrame."""
    print("\n" + "="*50)
    print("MISSING DATA ANALYSIS")
    print("="*50)
    missing = df.isnull().sum()
    missing_percent = (missing / len(df)) * 100

    missing_df = pd.DataFrame({
        'Missing_Count': missing,
        'Missing_Percentage': missing_percent
    }).sort_values('Missing_Percentage', ascending=False)

    print(missing_df[missing_df['Missing_Count'] > 0])

    print("\n--- Missing Data Patterns ---")
    print(f"Rows with any missing values: {df.isnull().any(axis=1).sum()} ({df.isnull().any(axis=1).sum()/len(df)*100:.1f}%)")
    print(f"Rows with all values present: {df.notnull().all(axis=1).sum()} ({df.notnull().all(axis=1).sum()/len(df)*100:.1f}%)")


def statistical_summary(df : pd.DataFrame) -> None : 
    """Printing the statistical summary of the dataframe"""
    print("\n" + "="*50)
    print("STATISTICAL SUMMARY")
    print("="*50)
    print(df.describe().round(2).T)


def check_data_quality(df: pd.DataFrame) -> None:
    """Check for data quality issues"""
    print("\n" + "="*50)
    print("DATA QUALITY CHECKS")
    print("="*50)
    
    # Check for duplicates
    duplicates = df.duplicated().sum()
    print(f"Duplicate rows: {duplicates}")
    
    # Check for suspicious zeros (medical impossibilities)
    numeric_cols = df.select_dtypes(include=[np.number]).columns
    print("\n--- Zero Values (potentially suspicious) ---")
    for col in numeric_cols:
        zero_count = (df[col] == 0).sum()
        if zero_count > 0:
            print(f"{col}: {zero_count} zeros ({zero_count/len(df)*100:.1f}%)")
    
    # Check for negative values in columns that shouldn't have them
    print("\n--- Negative Values (potentially invalid) ---")
    for col in numeric_cols:
        negative_count = (df[col] < 0).sum()
        if negative_count > 0:
            print(f"{col}: {negative_count} negative values")


encoding = detect_encoding(path)
df = create_dataframe(path,encoding)
basic_info(df)
missing_data_analysis(df)
statistical_summary(df)
check_data_quality(df)