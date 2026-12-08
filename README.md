# Who Will Accept a Personal Loan? Targeting a Bank Campaign with Machine Learning

A bank's last loan campaign converted only **9.6%** of the customers it contacted. This project builds and compares a **Decision Tree** and a **Logistic Regression** to predict who will accept a personal-loan offer. It then turns the predictions into a targeting strategy, a rough value estimate and a responsible-use review.

**Tools:** Python · pandas · scikit-learn · matplotlib · seaborn

![Cumulative gains](images/cumulative_gains.png)

## Results at a glance

| | Decision Tree (tuned) | Logistic Regression |
|---|---|---|
| Test ROC-AUC | **0.997** | 0.968 |
| Recall: accepters found at the 0.5 cut-off | **136 of 144 (94%)** | 96 of 144 (67%) |
| Precision | **0.94** | 0.87 |
| Accepters reached by contacting the top 10% | **95%** (lift 9.5×) | 78% (lift 7.8×) |

All figures are from a held-out test set of 1,500 customers that was used only once, after every modelling choice had been made with cross-validation.

## Key findings

**1. Income on its own isn't enough. It has to come with a graduate degree or a larger family.**
Customers earning over about $118K with a graduate or advanced degree accepted 100% of the time in the training data. High-income undergraduates with a family of 1–2 accepted 0% of the time.

![Tuned decision tree](images/decision_tree.png)

**2. The tree wins because the predictors interact, not because it's more complex.**
An unrestricted tree (61 leaves) memorized the training data: 1.000 ROC-AUC in training but only 0.939 in cross-validation. Tuning cut it to **12 leaves** and lifted cross-validated ROC-AUC to **0.992**. A standard logistic regression gives each predictor one fixed effect for everyone, so it can't express "education matters mainly at high incomes." Adding three income interaction terms closes **70% of the gap** between the two models, which confirms the explanation.

**3. The result holds up under scrutiny.**
- *Leakage check:* `CD Account` might have been opened *because of* the loan offer. Removing it leaves the tree's performance unchanged (CV ROC-AUC 0.992 → 0.992).
- *Benchmark:* a 500-tree Random Forest and Gradient Boosting reach 0.996, so the readable 12-leaf tree gives up almost nothing.

![Model benchmark](images/model_benchmark.png)

**4. Recommendation: target in three tiers.**

![Targeting tiers](images/targeting_tiers.png)

| Tier | Share of customers | Acceptance rate | Action |
|---|---|---|---|
| High (≥ 0.7) | 9% | 97% | Personal contact from an advisor |
| Medium (0.2–0.7) | 2% | 41% | Lower-cost channel (email, online offer) |
| Low (< 0.2) | 89% | 0.4% | Don't target, except a random **control group** to measure true uplift |

**5. Responsible use is part of the design.**
The model decides who receives an *offer*, never who is approved for credit. ZIP code is excluded because location can stand in for race or ethnicity. Targeting rates were checked across age groups (about 10–12% each, so no age bias). Undergraduates are targeted less often (6% vs. 13–16%), which is flagged for monitoring.

## Approach

| Stage | What was done |
|---|---|
| Data quality | Fixed 52 impossible negative `Experience` values. Dropped `Experience` (r = 0.99 with Age), `ID` and `ZIP Code`. Flagged `CD Account` as possible leakage. |
| Preparation | Stratified 70/30 split. Separate scikit-learn **pipelines** for each model (one-hot encoding; scaling for the regression), so cross-validation can't leak information between folds. |
| Decision Tree | Grid search over depth, minimum leaf size and pruning (128 combinations, 5-fold stratified CV, scored on ROC-AUC). Checked the tree's structure for stability across folds. |
| Logistic Regression | Interpreted odds ratios and tuned regularization (C). Checked multicollinearity and the linearity assumption. |
| Evaluation | Accuracy, balanced accuracy, precision, recall, F1, ROC-AUC, confusion matrices. Compared against an "always No" baseline that scores 90% accuracy while finding zero accepters. |
| Business translation | Cumulative gains and lift, cut-off trade-offs on out-of-fold predictions, targeting tiers, an illustrative value estimate, limitations. |
| Extensions | Leakage robustness check, interaction test, ensemble benchmark. |

## Limitations

- **No causal claim.** The models predict *who accepted*, not whether the offer *caused* it. A randomized control group is needed to measure real uplift.
- **Missing drivers.** Credit history, existing debt, loan purpose and the offer's terms aren't in the data.
- **Narrow sample.** It covers one past campaign and 480 accepters, almost all with California ZIP codes. Results should be re-validated after each campaign.
- **Value estimate is illustrative only.** It uses assumed costs ($20 per contact, $500 profit per loan).

## How to run

```bash
git clone https://github.com/nadeer4/bank-loan-classification.git
cd bank-loan-classification
pip install -r requirements.txt
jupyter notebook bank_loan_classification.ipynb
```

## Repository structure

```
├── bank_loan_classification.ipynb   # Full analysis: exploration → models → evaluation → recommendations
├── data/UniversalBank.csv           # Dataset (5,000 customers)
├── images/                          # Figures used in this README
└── requirements.txt
```

## Data

The Universal Bank dataset from the textbook *Data Mining for Business Analytics* (Shmueli, Bruce, Gedeck & Patel, Wiley). Each row is a customer of a small bank; the target is whether they accepted a personal loan in a previous campaign.

| Column | Description |
|---|---|
| `Age`, `Experience` | Age and years of professional experience |
| `Income` | Annual income ($000s) |
| `ZIP Code` | Home ZIP code (excluded from modelling) |
| `Family` | Family size (1–4) |
| `CCAvg` | Average monthly credit-card spending ($000s) |
| `Education` | 1 = Undergraduate, 2 = Graduate, 3 = Advanced/Professional |
| `Mortgage` | Value of house mortgage ($000s) |
| `Personal Loan` | **Target:** accepted the loan offer (1) or not (0) |
| `Securities Account`, `CD Account` | Has a securities or certificate-of-deposit account with the bank |
| `Online` | Uses online banking |
| `CreditCard` | Has a credit card issued by the bank |


