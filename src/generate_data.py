import pandas as pd
import numpy as np
import os

np.random.seed(42)
n = 1000

# Get project root (one level up from src/)
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR = os.path.join(BASE_DIR, "data")

# Ensure data directory exists
os.makedirs(DATA_DIR, exist_ok=True)

data = {
    'age': np.random.randint(22, 60, size=n),
    'monthly_income': np.random.randint(2000, 15000, size=n),
    'total_working_years': np.random.randint(0, 35, size=n),
    'years_at_company': np.random.randint(0, 30, size=n),
    'overtime': np.random.choice(['Yes', 'No'], size=n, p=[0.3, 0.7]),
    'job_satisfaction': np.random.randint(1, 5, size=n),
}

df = pd.DataFrame(data)

df['years_at_company'] = df.apply(
    lambda r: min(r['years_at_company'], r['total_working_years']), axis=1
)

attrition_score = (
    (4 - df['job_satisfaction']) * 0.3 +
    (df['overtime'] == 'Yes').astype(int) * 0.25 +
    (1 - df['monthly_income'] / 15000) * 0.25 +
    (1 - df['age'] / 60) * 0.2
)
attrition_prob = attrition_score / attrition_score.max()
df['attrition'] = np.where(np.random.rand(n) < attrition_prob * 0.4, 'Yes', 'No')

# Save files OUTSIDE src/
train_path = os.path.join(DATA_DIR, "employees.csv")
test_path = os.path.join(DATA_DIR, "test_employees.csv")

df.to_csv(train_path, index=False)
print(f"Created {train_path} with {len(df)} rows")

test_df = df.drop(columns=['attrition']).sample(5, random_state=99)
test_df.to_csv(test_path, index=False)
print(f"Created {test_path} with {len(test_df)} rows")