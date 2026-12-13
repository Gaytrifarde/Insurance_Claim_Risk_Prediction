# Insurance Claim Risk Prediction

Predicting the probability that a car-insurance policy results in a claim, then turning that probability into a **risk ranking** an insurer can act on.

!\[Gains and lift by risk decile](images/gains\_and\_lift.png)

> \\\\\\\*\\\\\\\*Headline result:\\\\\\\*\\\\\\\* reviewing the riskiest \\\\\\\*\\\\\\\*30%\\\\\\\*\\\\\\\* of policies captures about \\\\\\\*\\\\\\\*51%\\\\\\\*\\\\\\\* of all claims (random would capture 30%). The riskiest 10% hold \\\\\\\*\\\\\\\*1.87x\\\\\\\*\\\\\\\* the average claim rate.

!\[SHAP summary](images/shap\_summary.png)

## Business problem

Only about 6% of policies make a claim. An insurer that can identify the riskiest policies in advance can price more accurately, focus underwriting reviews and plan resources better. Because claims are rare, accuracy is misleading (predicting "no claim" for everyone is already about 94% accurate), so this project focuses on **PR-AUC, lift and calibrated probabilities**.

## Dataset

58,592 policies x 41 columns: policy, customer, region and vehicle attributes (engine, safety features, dimensions, NCAP rating). Target: `claim\\\\\\\_status` (0 = no claim, 1 = claim, 6.4% claim rate).

## Results (held-out test set, 11,719 policies)

|Metric|Value|
|-|-|
|Final model|Tuned XGBoost + isotonic calibration|
|Cross-validated PR-AUC (5-fold, train)|0.109 ± 0.006|
|Test PR-AUC (random guessing = 0.064)|0.106|
|Lift vs random|1.65x|
|Test ROC-AUC|0.668|
|Brier score, before / after calibration|0.228 / 0.059|
|Claims captured in riskiest 10% / 30% of policies|18.7% / 50.8%|
|Operating point (threshold 0.085, chosen on out-of-fold data)|precision 11.3%, recall 45.3%|

**Model comparison (5-fold CV PR-AUC):** baseline 0.064, Logistic Regression 0.089, Random Forest 0.100, XGBoost 0.105, HistGradientBoosting 0.105, tuned XGBoost 0.109.

!\[Model comparison](images/model\_comparison.png)

## Key insights

* **Subscription length (policy exposure) and vehicle age are the two dominant drivers.** Claim rates rise from 3.7% for the newest subscriptions to about 9% at 8-10 years, and newer cars claim more than older ones (6.8% vs 3.3%).
* **Only 11 distinct vehicle profiles exist.** Every one of the 35+ vehicle columns is fixed by the car model, and 3 columns are exact duplicates. The data holds far less independent information than its width suggests, which caps achievable performance.
* **Calibration matters.** Class weighting inflated the raw probabilities (Brier 0.228); isotonic calibration brought them back to honest claim probabilities (0.059).
* The signal in this dataset is modest, so the model is best used to **rank** policies by risk rather than to classify them.

!\[Claim rate by customer age, vehicle age and subscription length](images/claim\_rate\_by\_driver.png)

## Approach

1. **Data audit:** no missing values, no duplicates, one row per policy.
2. **Feature engineering:** Yes/No flags to 1/0; engine strings like `113Nm@4400rpm` parsed into torque/power and RPM; power-to-weight, torque-to-weight and a safety-feature count.
3. **Structural check:** detection of redundant and fully dependent features.
4. **EDA and leakage audit:** every feature checked for availability at the time of policy assessment.
5. **Modelling:** five models plus a baseline compared with 5-fold stratified cross-validation inside leak-free scikit-learn pipelines; XGBoost tuned with randomised search (25 configurations).
6. **Calibration and threshold:** isotonic calibration; threshold chosen on out-of-fold predictions, never on the test set.
7. **Business evaluation:** confusion matrix, gains and lift by risk decile.
8. **Explainability:** permutation importance and SHAP.

!\[Evaluation curves](images/evaluation\_curves.png)

## Limitations and next steps

* `subscription\\\\\\\_length` must be measured at the assessment date in production, otherwise it leaks exposure information.
* No driver history, mileage or prior-claims data; adding these would likely improve performance substantially.
* Predicts whether a claim occurs, not its cost. Next: a claim-severity model (expected loss = frequency x severity), a cost-based threshold, and a small Streamlit app to score individual policies.

## How to run

```bash
pip install -r requirements.txt
jupyter notebook Insurance\\\\\\\_Claim\\\\\\\_Risk\\\\\\\_Prediction.ipynb
```

The dataset is included in `data/`. In Google Colab, upload `Insurance\\\\\\\_claims\\\\\\\_data.csv` to `/content/` and run all cells (a few minutes in total).

## Repository structure

```
Insurance\\\\\\\_Claim\\\\\\\_Risk\\\\\\\_Prediction.ipynb    full analysis, executed with outputs
data/Insurance\\\\\\\_claims\\\\\\\_data.csv           dataset
images/                                  charts used in this README and the app
requirements.txt
```

## Tech stack

Python, pandas, scikit-learn, XGBoost, SHAP, matplotlib, seaborn





### Dataset Link:

https://www.kaggle.com/datasets/litvinenko630/insurance-claims

