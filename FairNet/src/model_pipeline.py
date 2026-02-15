import pandas as pd
import pickle
import numpy as np
import os
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
# CORRECT IMPORT
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.cluster import KMeans, DBSCAN
from sklearn.ensemble import RandomForestClassifier

def train_hybrid_system():
    print("⚙️ Starting Hybrid Training Pipeline...")
    
    # ---------------------------------------------------------
    # STEP 1: LOAD DATA
    # ---------------------------------------------------------
    df = pd.read_csv('data/raw/complex_users.csv')
    print(f"   Original Data Size: {df.shape}")

    # ---------------------------------------------------------
    # STEP 1.5: COMPREHENSIVE DATA CLEANING
    # ---------------------------------------------------------
    print("   ... 🧹 Running Data Cleaning Protocols")

    # 1. Remove Duplicates
    # Checks if any user ID or complete row is duplicated
    initial_count = len(df)
    df = df.drop_duplicates(subset=['User_ID']) 
    if len(df) < initial_count:
        print(f"       - Removed {initial_count - len(df)} duplicate users")

    # 2. Handle Missing Values (Nulls)
    # Check for nulls
    null_count = df.isnull().sum().sum()
    if null_count > 0:
        print(f"       - Found {null_count} missing values. Dropping rows...")
        df = df.dropna()
    
    # 3. Data Type Fixes (Sanity Check)
    # Ensure Income and Usage are floats, not strings/objects
    df['Income_EGP'] = pd.to_numeric(df['Income_EGP'], errors='coerce')
    df['Usage_GB'] = pd.to_numeric(df['Usage_GB'], errors='coerce')
    df = df.dropna() # Drop rows if conversion failed

    # 4. Outlier Handling (IQR Method)
    # We remove extreme outliers that would confuse the K-Means algorithm.
    print("       - Detecting Outliers (IQR Method)...")
    
    # Function to remove outliers for a specific column
    def remove_outliers(data, column):
        Q1 = data[column].quantile(0.25)
        Q3 = data[column].quantile(0.75)
        IQR = Q3 - Q1
        lower_bound = Q1 - 1.5 * IQR
        upper_bound = Q3 + 1.5 * IQR
        
        # Filtering
        data_clean = data[(data[column] >= lower_bound) & (data[column] <= upper_bound)]
        removed = len(data) - len(data_clean)
        return data_clean, removed

    # Apply to Usage (Remove Bots/Commercial Lines)
    df, removed_usage = remove_outliers(df, 'Usage_GB')
    print(f"       - Removed {removed_usage} outliers from 'Usage_GB'")

    # Apply to Income (Remove Extreme Wealth Anomalies that skew averages)
    df, removed_income = remove_outliers(df, 'Income_EGP')
    print(f"       - Removed {removed_income} outliers from 'Income_EGP'")

    print(f"   ✨ Cleaned Data Size: {df.shape}")

    # ---------------------------------------------------------
    # STEP 2: PREPROCESSING (Feature Engineering)
    # ---------------------------------------------------------
    categorical_features = ['Governorate', 'Device']
    numerical_features = ['Income_EGP', 'Usage_GB', 'Affordability_Index']

    # Pipeline Strategy: 
    # 1. Impute (Fill missing values with Mean) -> Safety net for future data
    # 2. Scale (Standardize numbers so Income doesn't dominate Usage)
    num_pipeline = Pipeline([
        ('imputer', SimpleImputer(strategy='mean')), 
        ('scaler', StandardScaler())
    ])

    preprocessor = ColumnTransformer(
        transformers=[
            ('num', num_pipeline, numerical_features),
            ('cat', OneHotEncoder(handle_unknown='ignore'), categorical_features)
        ])
    
    # Fit the preprocessor
    X_processed = preprocessor.fit_transform(df)
    
    # ---------------------------------------------------------
    # STEP 3: MODELING
    # ---------------------------------------------------------
    # A. K-Means (The Core Grouper)
    print("   ... Running K-Means Clustering")
    kmeans = KMeans(n_clusters=4, random_state=42, n_init=10)
    clusters = kmeans.fit_predict(X_processed)
    
    # B. Random Forest (The Predictor)
    print("   ... Training Random Forest Classifier")
    clf = RandomForestClassifier(n_estimators=100, random_state=42)
    clf.fit(X_processed, clusters)
    
    # C. DBSCAN (The Security Layer)
    print("   ... Training DBSCAN for Anomaly Detection")
    dbscan = DBSCAN(eps=2.5, min_samples=5)
    outliers = dbscan.fit_predict(X_processed)
    
    # ---------------------------------------------------------
    # STEP 4: SAVE ARTIFACTS
    # ---------------------------------------------------------
    # Ensure folders exist
    os.makedirs('models', exist_ok=True)
    os.makedirs('data/processed', exist_ok=True) 

    with open('models/preprocessor.pkl', 'wb') as f: pickle.dump(preprocessor, f)
    with open('models/kmeans_engine.pkl', 'wb') as f: pickle.dump(kmeans, f)
    with open('models/classifier.pkl', 'wb') as f: pickle.dump(clf, f)
    with open('models/outlier_detector.pkl', 'wb') as f: pickle.dump(dbscan, f)
    
    # Save mapped data
    df['Cluster_Label'] = clusters
    df['Is_Anomaly'] = outliers
    df.to_csv('data/processed/trained_users.csv', index=False)
    print("✅ Hybrid System Trained & Saved!")

if __name__ == "__main__":
    train_hybrid_system()