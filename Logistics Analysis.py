import numpy as np
import pandas as pd

def generate_mock_logistics_data():
    """Simulates a raw, corrupted logistics dataset for pipe verification."""
    np.random.seed(42)
    rows = 1500
    
    # Generate balanced baseline vectors
    ids = [f"SHIP{1000 + i}" for i in range(rows)]
    modes = np.random.choice(['Truck', 'Van', 'Scooter'], size=rows, p=[0.6, 0.3, 0.1])
    distance = np.random.uniform(10.0, 500.0, size=rows)
    time = (distance / np.random.uniform(40.0, 80.0, size=rows)) + np.random.exponential(1.0, size=rows)
    fuel = (distance * np.random.uniform(0.15, 0.35, size=rows))
    status = np.random.choice(['Delivered', 'Delayed', 'Cancelled'], size=rows, p=[0.85, 0.12, 0.03])
    
    df = pd.DataFrame({
        'Shipment_ID': ids, 'Transport_Mode': modes, 'Distance_km': distance,
        'Actual_Time_hr': time, 'Fuel_Consumed_L': fuel, 'Delivery_Status': status
    })
    
    # Inject Artificial Corruptions (Missing cells and extreme entry noise)
    df.loc[np.random.choice(df.index, 40, replace=False), 'Actual_Time_hr'] = np.nan
    df.loc[np.random.choice(df.index, 60, replace=False), 'Fuel_Consumed_L'] = np.nan
    df.loc[np.random.choice(df.index, 10, replace=False), 'Shipment_ID'] = np.nan
    
    # Outlier injection (Fat-finger typo additions)
    df.loc[15, 'Actual_Time_hr'] = 450.0  # Truck stopped for weeks?
    df.loc[102, 'Fuel_Consumed_L'] = 8900.0 # Leak or entry typo
    
    return df

def run_preprocessing_pipeline():
    # 1. Initialize Simulated Data Stream
    raw_df = generate_mock_logistics_data()
    print("--- PIPELINE INITIALIZATION ---")
    print(f"Initial Shape: {raw_df.shape}")
    print(f"Missing Values Found:\n{raw_df.isnull().sum()}\n")
    
    # 2. Data Cleaning Phase: Critical Deletions & Structural Drops
    # Strip records lacking tracking IDs immediately
    clean_df = raw_df.dropna(subset=['Shipment_ID']).copy()
    
    # 3. Handling Missing Values via Resilient Median Imputation
    time_median = clean_df['Actual_Time_hr'].median()
    fuel_median = clean_df['Fuel_Consumed_L'].median()
    
    clean_df['Actual_Time_hr'] = clean_df['Actual_Time_hr'].fillna(time_median)
    clean_df['Fuel_Consumed_L'] = clean_df['Fuel_Consumed_L'].fillna(fuel_median)
    
    # 4. Outlier Removal via Interquartile Range (IQR) Filtering
    metrics_to_filter = ['Actual_Time_hr', 'Fuel_Consumed_L']
    before_iqr_count = len(clean_df)
    
    for col in metrics_to_filter:
        q1 = clean_df[col].quantile(0.25)
        q3 = clean_df[col].quantile(0.75)
        iqr = q3 - q1
        lower_bound = q1 - (1.5 * iqr)
        upper_bound = q3 + (1.5 * iqr)
        
        # Keep rows that fall completely within acceptable statistical bounds
        clean_df = clean_df[(clean_df[col] >= lower_bound) & (clean_df[col] <= upper_bound)]
        
    print(f"--- OUTLIER CLEANING ---")
    print(f"Records dropped during IQR scanning: {before_iqr_count - len(clean_df)}")
    print(f"Shape after outlier clearing: {clean_df.shape}\n")
    
    # 5. Data Normalization Phase (Min-Max Feature Transformation)
    scale_cols = ['Distance_km', 'Actual_Time_hr', 'Fuel_Consumed_L']
    
    for col in scale_cols:
        col_min = clean_df[col].min()
        col_max = clean_df[col].max()
        # Edge case handling to prevent zero-division bugs
        if col_max - col_min > 0:
            clean_df[f'{col}_Normalized'] = (clean_df[col] - col_min) / (col_max - col_min)
            
    print("--- FINAL PROCESSED SAMPLE RECORD VIEW ---")
    print(clean_df[['Shipment_ID', 'Distance_km_Normalized', 'Actual_Time_hr_Normalized', 'Fuel_Consumed_L_Normalized']].head(3))
    return clean_df

if __name__ == "__main__":
    processed_logistics_data = run_preprocessing_pipeline()
