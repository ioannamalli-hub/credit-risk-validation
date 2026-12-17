![Credit risk model validation](assets/banner_scissors.png)

# Credit risk model validation: PD model for consumer loans

A practice validation of a probability-of-default (PD) model, done the way a bank's model validation team would.

1. `01_build_model.py`: builds a simple logistic regression PD model on Lending Club 36-month loans issued 2012-2014 (the "developer" role).
2. `02_validate.py`: validates it out-of-time on 2015 loans: data quality, discrimination (AUC, Gini, KS), calibration by grade (Jeffreys test), stability (PSI), segment performance, and a challenger model without the interest rate.

## Main findings
- Ranking holds out-of-time: Gini 0.366 on 2015 loans vs 0.333 on 2012-2014.
- Calibration fails: the model predicts 11.7% defaults for 2015, the actual rate is 14.9%. Five of seven grades fail the Jeffreys test as too low.
- Cause: in 2015 Lending Club cut interest rates within each grade while defaults rose. The model reads a lower rate as lower risk (interest rate PSI 0.20, every other input below 0.07).
- The interest rate alone gives Gini 0.357; the full model adds only 0.009 on top of it.

## Data
Kaggle "Lending Club" dataset (`loan.csv`). `prepare_data.py` cuts it down to the columns and years used:
```
python prepare_data.py path/to/loan.csv
```
This writes `data/lending_club_2012_2015.csv.gz`.

## Run it
```
pip install pandas numpy statsmodels scikit-learn scipy matplotlib
python 01_build_model.py
python 02_validate.py
```
Results go to `results/`.

## Limitations
One out-of-time year, 36-month loans only (later and 60-month loans had not all finished). Default = charge-off, not 90 days past due. PD only (no LGD, EAD or IFRS 9).
