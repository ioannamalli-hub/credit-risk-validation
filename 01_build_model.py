# Step 1: build a simple PD (probability of default) model.
# This plays the role of the "model developer". Step 2 validates it.
# Data: Lending Club 36-month loans issued 2012-2015 that have finished
# (fully paid or charged off). Train on 2012-2014, test on 2015 (out-of-time).

import numpy as np
import pandas as pd
import statsmodels.formula.api as smf

df = pd.read_csv("data/lending_club_2012_2015.csv.gz")

# 36-month loans only: 60-month loans from 2015 had not all finished when the
# data was published, so their outcomes would be biased towards defaults
df = df[df["term"].str.strip() == "36 months"].copy()

df["bad_loan"] = (df["loan_status"] == "Charged Off").astype(int)
df["year"] = df["issue_d"].str[-4:].astype(int)

# --- basic cleaning ---
# employment length: "10+ years" -> 10, "< 1 year" -> 0
df["emp_length"] = (df["emp_length"].str.replace("< 1", "0")
                    .str.extract(r"(\d+)")[0].astype(float))
df["emp_missing"] = df["emp_length"].isna().astype(int)
df["emp_length"] = df["emp_length"].fillna(df["emp_length"].median())

# credit history length in years at the time of the loan
first_credit = df["earliest_cr_line"].str[-4:].astype(int)
df["credit_history_years"] = df["year"] - first_credit

# small, odd home_ownership groups go into OTHER
df["home_ownership"] = df["home_ownership"].replace({"ANY": "OTHER", "NONE": "OTHER"})

# small loan purposes go into "other"
small = df["purpose"].value_counts()
small = small[small < 2000].index
df["purpose"] = df["purpose"].replace(dict.fromkeys(small, "other"))

# fill the few missing numbers with the median, cap extreme values
for col in ["dti", "revol_util"]:
    df[col] = df[col].fillna(df[col].median())
df["log_income"] = np.log(df["annual_inc"].clip(lower=1000))
df["revol_util"] = df["revol_util"].clip(upper=100)
df["dti"] = df["dti"].clip(upper=60)
df["delinq_2yrs"] = df["delinq_2yrs"].clip(upper=5)

# --- split by time: develop on 2012-2014, keep 2015 for out-of-time testing ---
df["sample"] = np.where(df["year"] <= 2014, "dev", "oot")

# --- the model ---
formula = """bad_loan ~ int_rate + np.log(loan_amnt) + log_income + dti
             + revol_util + delinq_2yrs + total_acc + credit_history_years
             + emp_length + emp_missing + C(home_ownership) + C(purpose)
             + C(verification_status)"""

model = smf.logit(formula, data=df[df["sample"] == "dev"]).fit(disp=0)
print(model.summary())

df["pd"] = model.predict(df)
df.to_csv("data/scored_loans.csv.gz", index=False)
print("Saved data/scored_loans.csv.gz")
