import pandas as pd

df = pd.read_csv("data/lending_club_2012_2015.csv.gz")

# size and first rows
print(df.shape)
print(df.head())

# column types and missing values
print(df.dtypes)
print(df.isna().sum())

# summary of the number columns
print(df.describe())

# how many loans per year and term
df["year"] = df["issue_d"].str[-4:]
print(pd.crosstab(df["year"], df["term"]))

# loan status counts
print(df["loan_status"].value_counts())

# default rate by year (Charged Off = default)
df["bad_loan"] = (df["loan_status"] == "Charged Off").astype(int)
print(df.groupby("year")["bad_loan"].mean())

# default rate by Lending Club grade
print(df.groupby("grade")["bad_loan"].mean())

print(df.groupby(df["emp_length"].isna())["bad_loan"].mean())