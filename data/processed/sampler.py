import pandas as pd

# Load the dataset
df = pd.read_csv('clean_telco.csv')

# Sample 30 records where Churn is 'Yes'
churn_yes = df[df['Churn'] == 'Yes'].sample(n=30, random_state=42)

# Sample 20 records where Churn is 'No'
churn_no = df[df['Churn'] == 'No'].sample(n=20, random_state=42)

# Concatenate the samples
sampled_df = pd.concat([churn_yes, churn_no]).reset_index(drop=True)

# Save the sampled records to a new CSV file
sampled_df.to_csv('sampled_telco.csv', index=False)