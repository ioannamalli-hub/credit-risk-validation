# Step 0: cut the big Kaggle Lending Club file down to what the model needs.
# Keeps loans issued 2012-2015 that have finished (fully paid or charged off).
# Usage: python prepare_data.py path/to/loan.csv

import sys
import pandas as pd

cols = ["loan_amnt", "term", "int_rate", "grade", "emp_length", "home_ownership",
        "annual_inc", "verification_status", "issue_d", "loan_status", "purpose",
        "dti", "delinq_2yrs", "earliest_cr_line", "revol_util", "total_acc"]

parts = []
for chunk in pd.read_csv(sys.argv[1], usecols=cols, chunksize=500000):
    year = chunk["issue_d"].str[-4:].astype(int)
    keep = year.between(2012, 2015) & chunk["loan_status"].isin(["Fully Paid", "Charged Off"])
    parts.append(chunk[keep])

df = pd.concat(parts)
df.to_csv("data/lending_club_2012_2015.csv.gz", index=False)
print(len(df), "loans saved to data/lending_club_2012_2015.csv.gz")
