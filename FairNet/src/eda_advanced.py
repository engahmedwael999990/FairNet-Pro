import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import os

def run_eda():
    print("📊 Generating Visual Analysis...")
    df = pd.read_csv('data/raw/complex_users.csv')
    
    os.makedirs('data/processed', exist_ok=True)

    # Plot 1: Income by City
    plt.figure(figsize=(10, 6))
    sns.boxplot(x='Governorate', y='Income_EGP', data=df)
    plt.title('Income Distribution by Region')
    plt.savefig('data/processed/eda_income_city.png')
    
    # Plot 2: Usage by Device
    plt.figure(figsize=(10, 6))
    sns.violinplot(x='Device', y='Usage_GB', data=df)
    plt.title('Internet Usage by Device Type')
    plt.savefig('data/processed/eda_usage_device.png')
    
    print("✅ EDA Plots saved to data/processed/")

if __name__ == "__main__":
    run_eda()