# Decision Tree Classification — Airline Customer Satisfaction

A tuned Decision Tree that predicts whether a passenger is satisfied or dissatisfied based on 22 service, demographic, and flight-operational features, benchmarked against Logistic Regression.

## Files

- `decision_tree_airline.ipynb` — full notebook, all cells executed, includes the GridSearchCV run, confusion matrix, tree visualization, feature importance ranking, and the Logistic Regression comparison
- `data/Invistico_Airline.csv` — source dataset (129,880 passenger survey responses)

## Dataset

129,880 rows, 22 columns. Target is `satisfaction` (satisfied / dissatisfied), reasonably balanced at 54.7% / 45.3%. Features cover 14 service ratings (seat comfort, wifi, food, cleanliness, etc.), flight details (distance, delays), and passenger info (age, customer type, travel type, class).

`Arrival Delay in Minutes` had 393 missing values (0.3% of rows) — dropped rather than imputed, since the volume was too small to risk inventing a number for. `Customer Type` and `Type of Travel` were mapped to 0/1. `Class` (Eco, Eco Plus, Business) was one-hot encoded with Business as the reference level. Final feature matrix: 129,487 rows × 22 columns.

## Approach

**Split:** 80/20 train/test, stratified on the target so both sets keep the same satisfaction ratio.

**Tuning:** `GridSearchCV` with 5-fold cross-validation, scoring on F1, searching:
- `max_depth`: 3, 4, 5, 6, 7, 8, 10, 12
- `min_samples_split`: 2, 10, 20
- `min_samples_leaf`: 1, 5, 10

**Best parameters found:** `max_depth=12`, `min_samples_split=20`, `min_samples_leaf=5` (cross-validated F1 = 0.940)

## Results

### Decision Tree (test set)

| Metric | Score |
|---|---|
| Accuracy | 0.9365 |
| Precision (satisfied) | 0.9516 |
| Recall (satisfied) | 0.9314 |
| F1-score (satisfied) | 0.9414 |

Training F1 was 0.9497 against a test F1 of 0.9414 — a gap of just 0.008, which means the tuning held: the tree generalizes instead of memorizing the training rows.

Confusion matrix (test set, 25,898 passengers):

| | Predicted Dissatisfied | Predicted Satisfied |
|---|---|---|
| **Actually Dissatisfied** | 11,049 | 672 |
| **Actually Satisfied** | 972 | 13,205 |

False positives (672 passengers predicted satisfied who weren't) are the costlier error for an airline — that's a dissatisfied customer who never gets flagged for service recovery. The model keeps these lower than false negatives, which is the right direction to lean.

### Top satisfaction drivers (feature importance)

| Rank | Feature | Importance |
|---|---|---|
| 1 | Inflight entertainment | 46.6% |
| 2 | Seat comfort | 20.4% |
| 3 | Ease of online booking | 6.9% |
| 4 | Departure/Arrival time convenient | 2.9% |
| 5 | Customer Type (loyal) | 2.8% |
| 6 | Type of Travel (business) | 2.5% |
| 7 | Flight Distance | 2.2% |
| 8 | Leg room service | 1.8% |
| 9 | Online support | 1.8% |
| 10 | On-board service | 1.8% |

Inflight entertainment and seat comfort alone account for two-thirds of the tree's decision-making. That's a far more concentrated picture than most service-quality surveys suggest, and it's the clearest, most actionable finding in this analysis: if there's a limited budget for service improvement, these two areas have by far the most leverage on whether a passenger ends up satisfied.

### Decision Tree vs. Logistic Regression

| Metric | Decision Tree | Logistic Regression | DT advantage |
|---|---|---|---|
| Accuracy | 0.9365 | 0.8253 | +0.111 |
| Precision (satisfied) | 0.9516 | 0.8392 | +0.112 |
| Recall (satisfied) | 0.9314 | 0.8421 | +0.089 |
| F1-score (satisfied) | 0.9414 | 0.8407 | +0.101 |

The Decision Tree beats Logistic Regression by roughly 10 points of F1 on this dataset. That gap is consistent with what's actually in the data: several of these features have threshold effects rather than straight-line relationships (a 5-minute delay and a 300-minute delay don't affect satisfaction proportionally; a wifi rating of 0 vs. 2 likely matters more than 3 vs. 5). Logistic Regression assumes a linear, additive relationship between each feature and the outcome, so it can't capture that kind of effect on its own — it would need manually engineered interaction or threshold terms to get close, which defeats some of the simplicity that makes it attractive in the first place.

## Decision Tree vs. Logistic Regression — for stakeholders

| | Decision Tree | Logistic Regression |
|---|---|---|
| Performance here | Higher (F1 = 0.94) — picks up non-linear and threshold effects | Lower (F1 = 0.84) — assumes linear, additive effects |
| Interpretability | Rule-based: "if entertainment rating ≤ 2 and seat comfort ≤ 3, predict dissatisfied." Reads directly as an operational checklist | Coefficient-based: shows direction and relative weight of each feature, but not thresholds or interactions |
| Stability | More sensitive to the exact training sample; small data changes can shift the top split | More stable coefficients across resamples |
| Business actionability | Converts directly into staff-facing rules ("flag any passenger rating entertainment 0–1 for a service recovery follow-up") | Better for prioritizing where to invest, weaker as a real-time decision rule |

**Recommendation:** use the Decision Tree as the operational model — it's both more accurate on this data and easier to hand to a non-technical service team as a literal checklist. Keep Logistic Regression around as a secondary check: when both models agree on which features matter most, that agreement is good evidence the tree's feature ranking isn't an artifact of one particular split, rather than a real, generalizable pattern in the data.

## Reproducing this

```bash
pip install pandas numpy scikit-learn matplotlib seaborn jupyter
jupyter notebook decision_tree_airline.ipynb
```

Random state is fixed at 42 throughout, so re-running the notebook end to end reproduces these exact numbers.
