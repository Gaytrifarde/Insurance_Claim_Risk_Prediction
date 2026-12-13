# 🚗 Insurance Claim Risk Prediction

![Python](https://img.shields.io/badge/Python-3.10%2B-blue)
![scikit-learn](https://img.shields.io/badge/scikit--learn-pipelines-orange)
![XGBoost](https://img.shields.io/badge/XGBoost-tuned-green)
![SHAP](https://img.shields.io/badge/Explainability-SHAP-purple)

**Which car-insurance policies are most likely to produce a claim?** This project builds a calibrated risk-scoring model on 58,592 policies and turns it into something a business can act on: a ranked list where reviewing the riskiest **30%** of policies captures about **51%** of all claims.

![Gains and lift by risk decile](images/gains_and_lift.png)

## Contents
[Highlights](#highlights) · [Business problem](#business-problem) · [Dataset](#dataset) · [Approach](#approach) · [Results](#results) · [Key insights](#key-insights) · [Limitations](#limitations) · [Next steps](#next-steps) · [Run it yourself](#run-it-yourself)

## Highlights
- **Imbalanced problem handled properly.** Only 6.4% of policies claim, so a model that always says "no claim" is 94% accurate and useless. The project is judged on **PR-AUC, lift and calibrated probabilities**, never accuracy.
- **Honest evaluation.** Everything is built inside leak-free scikit-learn pipelines, compared with 5-fold stratified cross-validation, and the held-out test set is used exactly once.
- **Calibrated probabilities.** Isotonic calibration cut the Brier score from **0.228 to 0.059**, so the output reads as a real claim probability, not just a score.
- **Business-ready output.** Gains and lift by risk decile, plus a decision threshold chosen on out-of-fold data, show how the model would be used.
- **A data discovery that explains the ceiling.** All 35+ vehicle columns collapse into just **11 vehicle profiles**, so the data holds far less independent information than its width suggests.

![SHAP summary](images/shap_summary.png)

## Business problem
An insurer that can anticipate claims can price more accurately, focus underwriting review where it matters and plan resources better. The task is binary classification: predict `claim_status` (0 = no claim, 1 = claim) for each policy using only information known when the policy is assessed.

## Dataset
58,592 policies × 41 columns, included in [`data/`](data/Insurance_claims_data.csv).

| Group | Examples |
|---|---|
| Policy | `subscription_length` |
| Customer | `customer_age` |
| Region | `region_code`, `region_density` |
| Vehicle | `model`, `segment`, `fuel_type`, engine torque/power, airbags, NCAP rating, dimensions, safety features |
| Target | `claim_status` (6.4% positive, imbalance about 1 : 14.6) |

The data is clean: no missing values, no duplicate rows, one row per policy.

## Approach
| Step | What was done | Why |
|---|---|---|
| 1. Audit | Checked types, missing values, duplicates, ID uniqueness | Know the data before modelling |
| 2. Feature engineering | Yes/No flags → 1/0; parsed strings like `113Nm@4400rpm` into torque, power and RPM; added power-to-weight, torque-to-weight and a safety-feature count | Turn text specs into usable signal |
| 3. Redundancy check | Found 3 exact duplicate columns (dropped) and showed every vehicle attribute is fixed by the car model | Understand how much real information exists |
| 4. EDA | Claim rate by age, vehicle age, policy length, region, segment, fuel and model; effect sizes (Cohen's d) | Find the signal and sanity-check it |
| 5. Leakage audit | Checked every feature is known at assessment time; flagged `subscription_length` as a caveat | Prevent a model that cheats |
| 6. Split | 80/20 stratified; test set untouched until the end | Unbiased final estimate |
| 7. Modelling | Logistic Regression, Random Forest, HistGradientBoosting, XGBoost vs. a baseline, via 5-fold stratified CV in pipelines | Fair, stable comparison |
| 8. Tuning | Randomised search over 25 XGBoost configurations on PR-AUC | Squeeze out reliable gains without overfitting the test set |
| 9. Calibration | Isotonic calibration of the final model | Make scores behave like true probabilities |
| 10. Threshold | Chosen on out-of-fold training predictions (max F1), applied once to the test set | No test-set peeking |
| 11. Business view | Gains and lift by risk decile | Show how the score would actually be used |
| 12. Explainability | Permutation importance and SHAP | Explain *why* policies are risky |

## Results
All figures are on the **held-out test set** (11,719 policies) unless stated otherwise.

| Metric | Value |
|---|---|
| Final model | Tuned XGBoost + isotonic calibration |
| Cross-validated PR-AUC (train, 5-fold) | 0.109 ± 0.006 |
| **Test PR-AUC** (random guessing = 0.064) | **0.106** |
| **Lift vs random** | **1.65x** |
| Test ROC-AUC | 0.668 |
| Brier score, before → after calibration | 0.228 → 0.059 |
| Claims captured in the riskiest 10% / 20% / 30% of policies | 18.7% / 36.8% / 50.8% |
| Operating point (threshold 0.085) | precision 11.3%, recall 45.3% |

**Model comparison (5-fold cross-validated PR-AUC):**

![Model comparison](images/model_comparison.png)

**Evaluation curves** (the calibration panel shows predicted probabilities matching real claim rates):

![Evaluation curves](images/evaluation_curves.png)

## Key insights
1. **Policy length and vehicle age are the two dominant drivers.** The claim rate climbs from 3.7% for the newest subscriptions to about 9% at 8–10 years, and newer cars claim more than older ones (6.8% for cars under a year old vs. 3.3% for 5+ years). Region and customer age come next.
2. **The vehicle features carry little independent information.** Every vehicle attribute is determined by one of just **11 car models**, which caps achievable performance. This is a property of the dataset, not of the modelling.
3. **Calibration matters.** Class weighting inflates raw probabilities, so the uncalibrated model predicted 16–74% risk for policies that really claim 2–12% of the time. Calibration fixed this.
4. **The model is a ranking tool, not a crystal ball.** The signal is modest (1.65x lift), so the right use is prioritising review of the riskiest slice of the portfolio, not classifying individual policies.

![Claim rate by customer age, vehicle age and policy length](images/claim_rate_by_driver.png)

## Limitations
- **Possible exposure effect:** `subscription_length` is the strongest predictor. If it measures how long a policy has already been active, longer exposure naturally means more chances to claim. In production it must be measured at the assessment date.
- **Limited features:** no driver history, mileage, prior claims or telematics, which insurers typically rely on.
- **No time dimension:** a forward-in-time validation was not possible.
- **Frequency only:** the model predicts whether a claim happens, not how much it costs.

## Next steps
- Add driver behaviour, prior-claims and telematics features where available.
- Model claim **severity** and combine it with frequency into expected loss.
- Choose the decision threshold from real costs (claim cost vs. review cost).
- Wrap the model in a small Streamlit app to score individual policies.

## Run it yourself
```bash
git clone https://github.com/<your-username>/insurance-claim-risk-prediction.git
cd insurance-claim-risk-prediction
pip install -r requirements.txt
jupyter notebook Insurance_Claim_Risk_Prediction.ipynb
```
Choose **Run all**; the full notebook takes a few minutes. The dataset is in `data/`. In Google Colab, upload `Insurance_claims_data.csv` to `/content/` first.

```
├── Insurance_Claim_Risk_Prediction.ipynb   full analysis, executed with outputs
├── data/Insurance_claims_data.csv          dataset
├── images/                                 charts used in this README
├── requirements.txt
└── README.md
```

**Tech stack:** Python · pandas · scikit-learn · XGBoost · SHAP · matplotlib · seaborn


**Dataset Link:**
https://www.kaggle.com/datasets/litvinenko630/insurance-claims
