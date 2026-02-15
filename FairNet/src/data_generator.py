import pandas as pd
import numpy as np
import os

def generate_complex_data():
    print("🚀 Generating Advanced Dataset...")
    np.random.seed(42)
    n = 10000

    # 1. Demographics
    govs = np.random.choice(['Cairo', 'Alex', 'Delta', 'Upper_Egypt'], size=n, p=[0.4, 0.2, 0.3, 0.1])
    devices = np.random.choice(['Mobile', 'PC', 'Tablet', 'IoT'], size=n, p=[0.6, 0.3, 0.08, 0.02])
    
    # 2. Income Logic (Dependent on City)
    incomes = []
    for g in govs:
        if g == 'Cairo': incomes.append(np.random.gamma(3, 4000) + 5000)
        elif g == 'Upper_Egypt': incomes.append(np.random.gamma(2, 2000) + 3000)
        else: incomes.append(np.random.gamma(2.5, 3000) + 4000)
    
    # 3. Usage Logic (Dependent on Device)
    usage = []
    for d in devices:
        if d == 'PC': usage.append(np.random.normal(250, 60))
        elif d == 'Mobile': usage.append(np.random.normal(80, 20))
        elif d == 'IoT': usage.append(np.random.normal(10, 2))
        else: usage.append(np.random.normal(40, 10))

    df = pd.DataFrame({
        'User_ID': range(1, n+1),
        'Governorate': govs,
        'Device': devices,
        'Income_EGP': np.round(incomes, 0),
        'Usage_GB': np.abs(np.round(usage, 1))
    })

    # 4. Feature Engineering
    df['Affordability_Index'] = df['Income_EGP'] / 150 
    df['Usage_Intensity'] = df['Usage_GB'] / (df['Income_EGP'] / 1000)

    # Ensure folder exists
    os.makedirs('data/raw', exist_ok=True)
    
    df.to_csv('data/raw/complex_users.csv', index=False)
    print("✅ Complex Data Saved!")

if __name__ == "__main__":
    generate_complex_data()