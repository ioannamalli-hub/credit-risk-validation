# Step 2: validate the PD model from step 1, like a model validation team would.
# Development sample = loans issued 2012-2014. Out-of-time (OOT) sample = 2015.
# Tests: data quality, discrimination, calibration, stability, segments, dependence on int_rate.

import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import statsmodels.formula.api as smf
from scipy.stats import beta, ks_2samp
from sklearn.metrics import roc_auc_score, roc_curve

os.makedirs("results", exist_ok=True)
df = pd.read_csv("data/scored_loans.csv.gz")


def gini(y, p):
    return 2 * roc_auc_score(y, p) - 1


def ks(y, p):
    return ks_2samp(p[y == 1], p[y == 0]).statistic


def psi(expected, actual):
    e = expected.value_counts(normalize=True).sort_index()
    a = actual.value_counts(normalize=True).sort_index()
    return ((a - e) * np.log(a / e)).sum()


# Put loans into 7 grades by predicted PD, like a bank rating scale.
bands = [0, 0.05, 0.10, 0.15, 0.20, 0.30, 0.40, 1]
labels = ["G1", "G2", "G3", "G4", "G5", "G6", "G7"]
df["grade_pd"] = pd.cut(df["pd"], bands, labels=labels)
dev = df[df["sample"] == "dev"]
oot = df[df["sample"] == "oot"]

# ---------- 1. Data quality ----------
raw = pd.read_csv("data/lending_club_2012_2015.csv.gz")
raw = raw[raw["term"].str.strip() == "36 months"]
print("1. DATA QUALITY")
print("Loans:", len(raw), "| duplicates:", raw.duplicated().sum())
print("Missing values:\n", raw.isna().sum()[raw.isna().sum() > 0])
print("Income > 1M:", (raw["annual_inc"] > 1_000_000).sum())
print("Revolving utilisation > 100%:", (raw["revol_util"] > 100).sum())
print("DTI > 60:", (raw["dti"] > 60).sum())
print("Default rate by employment length missing:",
      df.groupby("emp_missing")["bad_loan"].mean().round(3).to_dict())
print("Default rate by verification:",
      df.groupby("verification_status")["bad_loan"].mean().round(3).to_dict())

# ---------- 2. Discrimination ----------
print("\n2. DISCRIMINATION")
for name, s in [("dev 2012-2014", dev), ("oot 2015", oot)]:
    print(f"{name}: loans={len(s)}  AUC={roc_auc_score(s.bad_loan, s.pd):.3f}  "
          f"Gini={gini(s.bad_loan, s.pd):.3f}  KS={ks(s.bad_loan, s.pd):.3f}")

# bootstrap a 95% interval for the OOT Gini
rng = np.random.default_rng(1)
boot = []
for _ in range(100):
    b = oot.sample(len(oot), replace=True, random_state=rng.integers(1e9))
    boot.append(gini(b.bad_loan, b.pd))
print("OOT Gini 95% interval:", np.percentile(boot, [2.5, 97.5]).round(3))

print("Gini by issue year:")
for year, s in df.groupby("year"):
    print(f"  {year}: Gini={gini(s.bad_loan, s.pd):.3f}  "
          f"predicted PD={s.pd.mean():.3f}  observed={s.bad_loan.mean():.3f}")

plt.figure(figsize=(4.5, 4))
for name, s in [("Development 2012-14", dev), ("Out-of-time 2015", oot)]:
    fpr, tpr, _ = roc_curve(s.bad_loan, s.pd)
    plt.plot(fpr, tpr, label=f"{name} (Gini {gini(s.bad_loan, s.pd):.2f})")
plt.plot([0, 1], [0, 1], "--", color="grey", label="Random")
plt.xlabel("False positive rate")
plt.ylabel("True positive rate")
plt.title("ROC curve")
plt.legend()
plt.tight_layout()
plt.savefig("results/roc.png", dpi=150)

# ---------- 3. Calibration by rating grade (Jeffreys test) on OOT ----------
calib = oot.groupby("grade_pd", observed=True).agg(
    loans=("bad_loan", "size"), defaults=("bad_loan", "sum"),
    predicted_pd=("pd", "mean"), observed_dr=("bad_loan", "mean"))
# Jeffreys test (ECB): small p-value = PD is too low for this grade
a = calib["defaults"] + 0.5
b = calib["loans"] - calib["defaults"] + 0.5
calib["p_value"] = beta.cdf(calib["predicted_pd"], a, b)
calib["result"] = np.where(calib["p_value"] < 0.05, "PD too low",
                  np.where(calib["p_value"] > 0.95, "PD too high", "OK"))
print("\n3. CALIBRATION (OOT 2015)")
print(calib.round(4))
print("Portfolio OOT: predicted", round(oot.pd.mean(), 4), "observed", round(oot.bad_loan.mean(), 4))
calib.round(4).to_csv("results/calibration.csv")

plt.figure(figsize=(4.5, 4))
x = np.arange(len(calib))
plt.bar(x - 0.2, calib["predicted_pd"], 0.4, label="Predicted PD")
plt.bar(x + 0.2, calib["observed_dr"], 0.4, label="Observed default rate")
plt.xticks(x, calib.index)
plt.ylabel("Default rate")
plt.title("Calibration by grade, 2015")
plt.legend()
plt.tight_layout()
plt.savefig("results/calibration.png", dpi=150)

# ---------- 4. Stability (PSI), dev vs OOT ----------
# rule of thumb: < 0.10 stable, 0.10-0.25 watch, > 0.25 significant shift
print("\n4. STABILITY (PSI dev vs OOT)")
print("Model grades:", round(psi(dev.grade_pd, oot.grade_pd), 4))
for col in ["int_rate", "log_income", "dti", "revol_util", "loan_amnt"]:
    edges = np.unique(np.quantile(dev[col], np.linspace(0, 1, 11)))
    edges[0], edges[-1] = -np.inf, np.inf
    print(f"{col}: {psi(pd.cut(dev[col], edges), pd.cut(oot[col], edges)):.4f}")
for col in ["grade", "purpose", "home_ownership", "verification_status"]:
    print(f"{col}: {psi(dev[col], oot[col]):.4f}")

# ---------- 5. Performance by segment (OOT) ----------
print("\n5. SEGMENTS (OOT 2015)")
rows = []
for col in ["grade", "verification_status", "home_ownership", "purpose"]:
    for val, s in oot.groupby(col):
        if len(s) < 1000:
            continue
        rows.append({"segment": f"{col} = {val}", "loans": len(s),
                     "gini": round(gini(s.bad_loan, s.pd), 3),
                     "predicted_pd": round(s.pd.mean(), 3),
                     "observed_dr": round(s.bad_loan.mean(), 3)})
seg = pd.DataFrame(rows)
print(seg.to_string(index=False))
seg.to_csv("results/segments.csv", index=False)

# ---------- 6. Challenger: how much does the model rely on int_rate? ----------
# int_rate is set by Lending Club from its own risk grade, so it already contains
# the lender's view of risk. Refit the model without it and compare.
formula = """bad_loan ~ np.log(loan_amnt) + log_income + dti
             + revol_util + delinq_2yrs + total_acc + credit_history_years
             + emp_length + emp_missing + C(home_ownership) + C(purpose)
             + C(verification_status)"""
challenger = smf.logit(formula, data=dev).fit(disp=0)
print("\n6. CHALLENGER WITHOUT int_rate (OOT 2015)")
print("Gini with int_rate:   ", round(gini(oot.bad_loan, oot.pd), 3))
print("Gini without int_rate:", round(gini(oot.bad_loan, challenger.predict(oot)), 3))
print("Gini of int_rate alone:", round(gini(oot.bad_loan, oot.int_rate), 3))
