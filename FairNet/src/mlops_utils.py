import pandas as pd
import os

FEEDBACK_FILE = 'data/logs/feedback.csv'

def save_feedback(income, rec_quota, real_usage):
    os.makedirs('data/logs', exist_ok=True)
    
    # --- SECURITY: DATA VALIDATION ---
    if income <= 0 or real_usage < 0:
        return False, "❌ Invalid data: Income and Usage must be positive."
    
    if real_usage > 5000: # Example ceiling for home users
        return False, "❌ Data Outlier: Usage exceeds logical limits for feedback."

    new_row = {
        'Income': income,
        'Rec_Quota': rec_quota,
        'Real_Usage': real_usage,
        'Diff': real_usage - rec_quota
    }
    
    if not os.path.exists(FEEDBACK_FILE):
        df = pd.DataFrame(columns=['Income', 'Rec_Quota', 'Real_Usage', 'Diff'])
    else:
        df = pd.read_csv(FEEDBACK_FILE)
        
    df = pd.concat([df, pd.DataFrame([new_row])], ignore_index=True)
    df.to_csv(FEEDBACK_FILE, index=False)
    return True, "✅ Feedback successfully logged!"

def get_learning_factor():
    if not os.path.exists(FEEDBACK_FILE):
        return 1.0
    df = pd.read_csv(FEEDBACK_FILE)
    if df.empty: return 1.0
    
    # Calculate a smoothed moving average of the difference
    avg_diff = df['Diff'].tail(20).mean() 
    
    if avg_diff > 15: return 1.20 # Significant under-provisioning
    if avg_diff > 5:  return 1.10 # Slight under-provisioning
    return 1.0