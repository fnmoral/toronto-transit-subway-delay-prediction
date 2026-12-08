# Predicting Major TTC Subway Delays

Course project for **Machine Learning Optimization Strategies**
- **Program:** Artificial Intelligence and Machine Learning, Fanshawe College, Fall 2026
- **Professor:** Fazal Ahmad
- **Team:** Francis Neil Moral, Berkin Ozturk

## Contents
- [A. Dataset Selection](#a-dataset-selection)
- [B. Model Application](#b-model-application)
  - [1. Data Preprocessing](#1-data-preprocessing)
  - [2. Hyperparameter Optimization (Core Focus)](#2-hyperparameter-optimization-core-focus)
  - [3. Optimizer & Regularization Choices](#3-optimizer--regularization-choices)
  - [4. Training Process & Challenges](#4-training-process--challenges)
  - [5. Evaluation Metrics](#5-evaluation-metrics)
  - [6. Explainability](#6-explainability)
- [Results & Evaluation](#results--evaluation)
- [Conclusion & Future Work](#conclusion--future-work)
- [References](#references)
- [How to run](#how-to-run)

The notebook `TTC_Major_Delay_Optimization.ipynb` uses the same section names, so each part here can be found there by heading.

```mermaid
flowchart LR
    A[Raw delay files<br/>2023 to 2026] --> B[Clean and combine]
    B --> C[Build inputs<br/>station, cause, time,<br/>recent incidents]
    C --> D[Split by date<br/>70% train / 15% validation / 15% test]
    D --> E1[KerasTuner<br/>Random Search]
    D --> E2[KerasTuner<br/>Bayesian]
    D --> E3[Optuna<br/>Grid Search]
    D --> E4[Optuna<br/>TPE]
    E1 --> F[Best settings<br/>on validation set]
    E2 --> F
    E3 --> F
    E4 --> F
    F --> G[Final model<br/>optimizer and<br/>regularization tests]
    G --> H[Compare with<br/>simpler models]
    H --> I[Explain with<br/>SHAP and LIME]
```

## A. Dataset Selection
- **Dataset:** TTC Subway Delay Data, City of Toronto Open Data portal, January 2023 to 2026
- Every row is one incident: date, time, station, line, delay code and minutes of delay
- **Question:** when an incident is first reported, can we tell if it will turn into a **major delay (10+ minutes)**?
- **Why it matters:** an early warning gives staff and riders time to react (send crews, run shuttle buses, post alerts)
- **Why this dataset:**
  - Real, public and updated monthly, so anyone can check the results
  - Big enough for a neural network, small enough to run many tuning tries
  - Mostly categories (station, line, cause), which gives the tuner real choices to make
  - Major delays are rare, so the choice of score and class weighting really matters
  - Ordered in time, so we can test on future incidents like real use
- The raw files are kept in `data/`, so results stay the same even after the city updates the live files

## B. Model Application
- **Model:** a small neural network (Keras)

```mermaid
flowchart LR
    A[Inputs<br/>station · cause · line] --> B[Embeddings<br/>station 16, cause 7, line 4]
    T[+ Time & history<br/>10 numbers] --> H
    B --> H[Hidden layers<br/>tuned 1 to 3<br/>best: 1 layer of 32]
    H --> R[Risk score<br/>0 to 1: major or not]
```

- **Embeddings:** each value becomes a short list of learned numbers (station 16, cause 7, line 4)
- **Time & history:** 10 numbers: hour, day, month, rush hour, weekend, recent incidents
- **Hidden layers:** tuned 1 to 3 layers; best: 1 layer of 32 units (2,607 learned weights)
- **Output:** a risk score from 0 to 1 (major or not)
- **Why this model:**
  - Handles 75 stations and 13 causes without hundreds of extra columns
  - Trains in about a minute, so 102 tuning tries were possible
  - Has many settings that change the result, which is the focus of this course
- **Why small wins:**
  - Little to learn: more size adds nothing (TPE's best model, 2 layers of 256, scored the same)
  - Big models memorize rare delays
  - Faster to train, easier to explain

### 1. Data Preprocessing

```mermaid
flowchart LR
    A[Raw files<br/>100,098 rows] --> B[Clean<br/>100,002 rows]
    B --> C[Label<br/>major = 10+ min]
    C --> D[Sort by time<br/>add history features]
    D --> E[Split by time<br/>70 / 15 / 15]
    E --> F[Encode<br/>using train only]
    F --> G[Model inputs]
```

| Step | What we did | Why / effect on the model |
|---|---|---|
| Combine files | Stacked three years of files with different layouts and column names | One clean table to work from |
| Clean rows | Fixed date and time formats, dropped rows missing date, time, delay, station or code, kept 2023 onward, removed duplicates (100,098 → 100,002 rows) | Every row has what the model needs |
| Target | Major = delay of 10 minutes or more (6.3% of incidents) | One clear yes/no question |
| Station names | Matched free-text locations (e.g. "DAVISVILLE BUILD UP") to the 75 real stations; 5.9% did not match and became "Other location" | Fewer, cleaner categories, so the model learns more from each |
| Cause groups | 198 codes → 13 plain causes (12 groups plus "Other": Person on Track, Signals, Train Equipment, ...), each tagged as within or outside TTC control | Easier to explain; rare and new codes still count |
| Recent history | Sorted all incidents by time, then for each line added: incidents in the past 60 minutes, and minutes since the last one (capped at 1 day) | Captures problems piling up; uses only the past, so nothing leaks from the future |
| Time inputs | Hour, weekday and month drawn on a circle (11 pm sits next to midnight) plus rush-hour and weekend flags | Smooth inputs the model can use directly |
| Scaling | Long gaps squashed with a log; everything already in a small range, so no extra normalization | Stable training, safe to try higher learning rates |
| Encoding | Each category becomes one ID for the embedding layer; values seen fewer than 20 times in training, or never seen, share one "other" ID. The ID lists come from the training set only | Far fewer inputs and faster tuning; validation and test stay unseen |
| No augmentation | No made-up rows | Incidents are real events; fake rows would blur the time order |
| Leaks removed | Dropped "Min Gap" and "Bound": filled in after the delay, so they give away the answer | With "Min Gap", even logistic regression scores 0.61, four times the honest 0.15 |
| Time split | Train 70% (oldest), validation 15%, test 15% (newest), no shuffling; one split, not rolling folds | Tests on the future, like real use |
| Class weights | Major delays weighted 7.28, minor 0.54 | Catches 62% of major delays, not 3% |

**Before and after: the same 5 incidents (1 Jan 2025, all in the training set)**

*Before: raw file*

| Date | Time | Station | Code | MinDelay | MinGap | Bound | Line |
|---|---|---|---|---|---|---|---|
| 2025-01-01 | 02:10 | BATHURST STATION | MUSAN | 5 | 9 | E | BD |
| 2025-01-01 | 02:30 | DUNDAS STATION | MUIRS | 0 | 0 | (blank) | YU |
| 2025-01-01 | 02:32 | BROADVIEW STATION | PUMST | 0 | 0 | E | BD |
| 2025-01-01 | 02:58 | KEELE STATION | EUSC | 0 | 0 | W | BD |
| 2025-01-01 | 02:58 | COXWELL STATION | SUAE | 0 | 0 | (blank) | BD |

*After cleaning: readable, with history added* (`MinGap` and `Bound` are not used as features)

| Station | Line | Code meaning | Cause group | Control | Hour | Day | Month | Incidents past hour | Min since last | Major |
|---|---|---|---|---|---|---|---|---|---|---|
| Bathurst | Line 2 | Unsanitary vehicle | Train Equipment | Within TTC | 2 | Wed | 1 | 2 | 18 | 0 |
| Dundas | Line 1 | Injured/ill customer, aid refused | Medical Emergency | Outside TTC | 2 | Wed | 1 | 1 | 52 | 0 |
| Broadview | Line 2 | Stairway incident | Medical Emergency | Outside TTC | 2 | Wed | 1 | 3 | 22 | 0 |
| Keele | Line 2 | Speed control equipment | Train Equipment | Within TTC | 2 | Wed | 1 | 2 | 26 | 0 |
| Coxwell | Line 2 | Assault, employee involved | Security / Disorder | Outside TTC | 2 | Wed | 1 | 3 | 0 | 0 |

*Model inputs: category IDs for the embeddings plus 10 numbers*

| Station ID | Cause ID | Line ID | Hour sin, cos | Day sin, cos | Month sin, cos | Rush | Weekend | log recent | log since |
|---|---|---|---|---|---|---|---|---|---|
| 1 | 12 | 3 | 0.500, 0.866 | 0.975, −0.223 | 0.500, 0.866 | 0 | 0 | 1.099 | 2.944 |
| 17 | 4 | 1 | 0.500, 0.866 | 0.975, −0.223 | 0.500, 0.866 | 0 | 0 | 0.693 | 3.970 |
| 6 | 4 | 3 | 0.500, 0.866 | 0.975, −0.223 | 0.500, 0.866 | 0 | 0 | 1.386 | 3.135 |
| 31 | 12 | 3 | 0.500, 0.866 | 0.975, −0.223 | 0.500, 0.866 | 0 | 0 | 1.099 | 3.296 |
| 11 | 9 | 3 | 0.500, 0.866 | 0.975, −0.223 | 0.500, 0.866 | 0 | 0 | 1.386 | 0.000 |

- "BATHURST STATION" and "BD" become "Bathurst" and "Line 2"; codes like "MUSAN" become a plain cause group
- **Cyclic time:** hour, day and month are placed on a circle (angle = 2π × value ÷ 24, 7 or 12) and given as sine and cosine. Hour 2 = 30° → (0.500, 0.866); Wednesday = 103° → (0.975, −0.223). Hour 23 (−0.26, 0.97) sits next to hour 0 (0, 1), and December next to January. Two numbers are needed: sine alone gives 1 am and 11 am the same value
- Coxwell shows 0 minutes since the last incident because Keele was reported in the same minute on the same line
- None of these 5 reached 10 minutes, so all are labelled 0 (not major)

**The data after cleaning**

| | Incidents | Dates | Major delays |
|---|---|---|---|
| All | 100,002 | Jan 2023 to Oct 2026 | 6.3% |
| Train | 70,001 | Jan 2023 to Oct 2025 | 6.9% |
| Validation | 15,000 | Oct 2025 to May 2026 | 6.3% |
| Test | 15,001 | May 2026 to Oct 2026 | 3.9% |

- About 65% of incidents cause no delay at all; only about 1 in 16 reaches 10 minutes
- Bomb threats (55%), fire / smoke (54%) and person on track (31%) are the causes most likely to become major

![Data overview](images/01_data_overview.png)

**What we see** (cause sets most of the risk before any model is trained)
- Bomb Threat and Fire / Smoke turn major over half the time; Passenger Alarm almost never
- Most major delays: St George, Spadina, Kennedy. Highest rate: Summerhill, Lawrence, Yorkdale
- Early morning (about 2 to 4 am) rarely has major delays
- Major delays per month fell in 2026, so test months differ from training
- Recent incidents barely change the raw rate (about 6 to 7%)

### 2. Hyperparameter Optimization (Core Focus)
**Settings tuned and search space**

| Setting | Values searched | Scale | Why this range |
|---|---|---|---|
| Learning rate | 0.0001 to 0.01 | Log | Its effect changes by powers of 10 |
| Batch size | 128, 256, 512, 1024 | Choice | Small = noisier but helpful updates, large = faster |
| Hidden layers | 1 to 3 | Whole number | Table data rarely needs deep networks |
| Hidden units | 32, 64, 128, 256 | Choice | Small to medium width |
| Dropout | 0.0 to 0.5, step 0.1 | Even steps | 0 tests "none"; above 0.5 usually learns too little |
| L2 weight decay | 0.000001 to 0.001 | Log | Effect changes by powers of 10 |
| Embedding size | 4, 8, 16 | Choice | Enough detail without memorizing |
| Optimizer | Adam, RMSProp, SGD + momentum | Choice | The three most used optimizers |

**4 search methods**

| Type | Method | How it picks | Settings covered | Library · tries |
|---|---|---|---|---|
| Baseline · picks without learning | Random Search | random picks | All 8 settings | KerasTuner · 25 |
| Baseline · picks without learning | Grid Search | every combination | 3 key settings × 3 values | Optuna · 27 |
| Bayesian · learns from past tries | Bayesian Optimization | predicts the next best try (first 5 tries random) | All 8 settings | KerasTuner · 25 |
| Bayesian · learns from past tries | TPE | models good vs bad tries | All 8 settings | Optuna · 25 |

- **Same goal for all four:** highest validation PR-AUC (how well rare major delays are caught). The test set is never used to choose (see [5. Evaluation Metrics](#5-evaluation-metrics))
- KerasTuner Random vs Bayesian is the main comparison; Optuna Grid and TPE are a cross-check in a second library

**Random Search vs Bayesian Optimization**

| | Random Search | Bayesian Optimization |
|---|---|---|
| Best validation score (PR-AUC) | 0.1919 | **0.1936** |
| Best model on test (PR-AUC) | 0.1526 | **0.1550** |
| Average score of all 25 tries | 0.1447 | **0.1727** |
| Tries to reach 99% of its best | 23 | **15** |
| Total tuning time | **19.7 min** | 37.9 min |
| Average time per try | **46.9 s** | 89.2 s |

*Times measured on an NVIDIA RTX 3060 GPU.*

![Tuning comparison](images/02_tuning_comparison.png)

**Best settings found**

| Setting | Random Search | Bayesian Optimization (used) |
|---|---|---|
| Optimizer | Adam | Adam |
| Learning rate | 0.0083 | 0.0035 |
| Hidden layers | 1 | 1 |
| Hidden units | 128 | 32 |
| Dropout | 0.3 | 0.0 |
| L2 weight decay | 0.000005 | 0.00003 |
| Embedding size | 16 | 16 |
| Batch size | 128 | 128 |

**What this shows**
- Bayesian Optimization found a better model, and found it sooner (try 15 vs try 23)
- It wasted fewer tries: Random Search spent 9 of 25 tries on SGD, and 7 of those barely learned anything (score about 0.07). Bayesian tried SGD once, then stuck with Adam
- It took longer overall because it kept choosing the smallest batch size (18 of 25 tries), and smaller batches mean more steps. The search logic itself adds very little time
- Both methods agree on the key choices: Adam, one hidden layer, batch size 128, the largest embedding size
- The gain is small (about 0.002), which suggests the inputs, not the settings, limit the score

**Cross-check with Optuna: all four methods**
- To check that the results are not tied to one tool, we repeated the search with Optuna, a second tuning library
  - **Optuna Grid Search:** every combination of optimizer (3) × learning rate (3) × batch size (3) = 27 tries, other settings fixed at middle values
  - **Optuna TPE:** a different Bayesian method, same search space and 25 tries as KerasTuner
- **Best score** = the highest validation PR-AUC each method found. It is not the test score: the tuners only see validation data, and the test set stays hidden until the final check

| Method | Best validation score | Best model on test | Average try | Total time |
|---|---|---|---|---|
| KerasTuner Random Search | 0.1919 | 0.1526 | 0.1447 | 19.7 min |
| KerasTuner Bayesian | **0.1936** | 0.1550 | **0.1727** | 37.9 min |
| Optuna Grid Search | 0.1911 | 0.1512 | 0.1628 | 26.1 min |
| Optuna TPE (Bayesian) | 0.1932 | **0.1598** | 0.1685 | **16.2 min** |

![Optuna comparison](images/02b_optuna_comparison.png)

- **Bayesian methods won in both libraries:** both beat Random and Grid Search on the validation set
- **All four land near 0.19, so time is what separates them**
- **TPE reached almost the best score in the least time:** 0.1932 in 16.2 min, less than half of KerasTuner Bayesian's time, because it mostly chose medium and large batches (shorter tries)
- **Fewer tries ≠ less time:** KerasTuner Bayesian picked batch size 128 in 18 of 25 tries; smaller batches mean more steps per round (89 s per try vs 47 s for Random)
- **Grid Search started strong but stalled:** its fixed middle settings were good from the first try (0.190) but also capped it at 0.1911
- **The grid shows that optimizer and learning rate depend on each other:** SGD scores 0.077 at learning rate 0.0001 but 0.190 at 0.01; Adam works well across the whole range
- **Different winners, same score:** TPE's best model is much bigger (2 layers of 256 units, dropout 0.5) than KerasTuner's (1 layer of 32 units), yet both score about 0.193
- **Final model stays KerasTuner Bayesian:** highest validation score. TPE's best model did better on test, but picking it for that reason would mean choosing with the test set, so it is reported only

**Why not a full grid search?** With 8 settings and 3 to 6 values each, a full grid would need thousands of runs. That is why the Optuna grid only covers the 3 settings that mattered most, and Random and Bayesian search cover all 8 in 25 tries.

**Why PR-AUC as the target?** Major delays are only about 6% of incidents. A model that always says "minor" would be 94% accurate but useless; PR-AUC only rewards catching the major ones (more in [5. Evaluation Metrics](#5-evaluation-metrics)).

### 3. Optimizer & Regularization Choices
| Setting | Value | What it does |
|---|---|---|
| Optimizer | From tuning | Decides how the model adjusts itself after each batch |
| Momentum | 0.9 (SGD only) | Keeps part of the last step, smoothing out noisy updates |
| Dropout | From tuning | Randomly turns off parts of the network while training so it cannot memorize |
| Weight decay (L2) | From tuning | Keeps the model's numbers small and simple |
| Learning rate schedule | Halve the learning rate when progress stalls for 2 rounds | Big steps first, small careful steps later |
| Early stopping | Stop after 6 rounds with no progress, keep the best round | Avoids overfitting and wasted time |

**Two kinds of choices**
- **Optimizer · pick one:** Adam, RMSProp or SGD + momentum. Only one can be used
- **Extras added to Adam · one at a time:** dropout + weight decay and the learning rate schedule. These are not alternatives to Adam; each was tested on top of the tuned Adam model

**Optimizer · pick one**

| Optimizer | Best validation score | Rounds to best | What it shows |
|---|---|---|---|
| **Adam (chosen)** | 0.1902 | 3 | Best in 3 rounds; picked by every tuner |
| RMSProp | 0.1766 | 8 | Lowest score |
| SGD + momentum | 0.1927 | 30 | Needed 30 rounds, overfit the most |

**Why Adam**
- Every tuning method picked it, and it was the optimizer in all top 5 tries of both KerasTuner searches
- It adjusts the step size for each part of the model on its own (adaptive step size); quiet stations with few incidents still get useful updates
- It reaches its best score in about 3 rounds of training, which matters when each tuning try is limited to 20 rounds

**Extras added to Adam · one at a time**

| Extra | Result | What it shows |
|---|---|---|
| Dropout + weight decay | 0.1887 without vs 0.1902 with | Almost no change: the model is small |
| Learning rate schedule | Same peak; 0.1855 vs 0.1800 at the last round | Steadier later rounds |

- **Takeaway:** early stopping and the date split did most of the work against overfitting
- The tuner itself chose no dropout (0.0) and a very small L2 (0.00003) for the final model

**Final model choice:** the best model from tuning (validation score 0.1938) beat the same settings trained again from scratch with the learning rate schedule (0.1903), so it was kept. Only the validation set was used to decide; the test set was never used for any choice.

**Effect of each choice (one change at a time)**

| Version | Best validation score | Best round | Overfitting gap | What it shows |
|---|---|---|---|---|
| Tuned (Adam) | 0.1902 | 3 | 0.0065 | Fast and stable |
| Adam, default learning rate | 0.1889 | 7 | 0.0039 | Slower, very stable |
| RMSProp | 0.1766 | 8 | 0.0110 | Gets stuck lowest |
| SGD + momentum | 0.1927 | 30 | 0.0248 | Slightly higher score, but 10x slower and overfits most |
| No dropout / L2 | 0.1887 | 3 | 0.0059 | Almost no change |
| No learning rate schedule | 0.1902 | 3 | 0.0065 | Same peak, then the score slips |

*Overfitting gap = validation loss minus training loss at the best round; bigger means more memorizing.*

![Optimizer and regularization](images/03_optimizer_regularization.png)

- **Momentum:** SGD with momentum was still improving after 30 rounds. This is why it failed during tuning, where tries stop at 20 rounds
- **Dropout and weight decay:** little effect. The final model has only about 2,600 numbers to learn and 70,000 training rows, so it has little room to memorize. Early stopping already handles overfitting
- **Learning rate schedule:** does not raise the peak (reached at round 3, before it kicks in) but keeps later rounds steady (0.1855 vs 0.1800 at the last round)

### 4. Training Process & Challenges
**Learning curves**

![Learning curves](images/04_learning_curves.png)

- The validation score peaks early (round 3), while training loss keeps dropping: extra rounds only memorize the training data
- Early stopping goes back to the best round, so extra rounds cost time but not quality

**Challenges found and how we handled them**

| Challenge | What we saw | What we did |
|---|---|---|
| Leaking columns | With "Min Gap", even logistic regression scores 0.61, four times the honest 0.15. When direction is missing, only 0.2% of delays are major (vs 10.8%) | Removed both columns |
| Rare major delays | Without extra weight, the model catches only 3% of major delays | Class weights: catches 62% at the same cut-off |
| Patterns change over time | Test months have fewer major delays (3.9% vs 6.9%), so test scores are lower than validation scores | Split by date so results stay honest; retraining over time is recommended |
| Messy locations | 11% of test incidents have a rare, new or non-station location | Grouped into one "other" value |
| Files locked during tuning | Cloud folder sync blocked the tuning tool from deleting old files | Tuning files now go to a local temporary folder and only the final results are saved in the project |

### 5. Evaluation Metrics
| Score | What it tells us | Why we use it |
|---|---|---|
| **PR-AUC (main)** | How well major delays are caught without many false alarms | Major delays are rare; this score focuses on them |
| ROC-AUC | How often a major delay is ranked above a minor one | Standard and easy to compare, but looks too good when one class is rare |
| Recall | Share of major delays caught | Missing a major delay is the costly mistake |
| Precision | Share of alerts that were real | Too many false alarms and people ignore alerts |
| F1 | Balance of precision and recall | One number for the alert cut-off actually used |
| Accuracy | Share of all predictions that are right | Reference only: always saying "minor" already scores high |

**What PR-AUC means**
- **PR = precision-recall.** Precision: of the delays flagged as major, how many really were. Recall: of all real major delays, how many were caught
- The model gives each incident a risk score; a cut-off turns it into an alert. A lower cut-off catches more (recall up) but raises more false alarms (precision down)
- The PR curve plots precision against recall for every cut-off, and **PR-AUC is the area under it**: one number for all cut-offs, from 0 to 1
- Random guessing scores the share of major delays (about 0.04 on the test months); a perfect model scores 1
- **Not the same as F1:** F1 is one point on the curve (one cut-off). PR-AUC scores the whole curve, so it compares tuning tries fairly before any cut-off is chosen

- **Baselines:** logistic regression (simple model) and an untuned neural network
- **Alert cut-off:** chosen on validation data (best F1), then kept as is on the test set

### 6. Explainability
| Method | What it shows | Why we chose it |
|---|---|---|
| **SHAP** (global and local) | Global: what drives the whole model. Also explains single incidents | Works with any model, including ours; each input's share adds up exactly to the prediction; uses readable inputs (station, cause, hour) |
| **LIME** (local) | One incident at a time: why it got its score | Quick and easy to read; an independent check on SHAP |

**Why SHAP + LIME**
- Both work with any model, including ours
- They explain readable inputs (cause, station, hour), not internal numbers
- They agree on what the model uses; that is not proof of what causes delays
- **Not used:** gradient-based methods (station and cause are IDs, so gradients mean nothing), Grad-CAM (made for images), permutation importance (overall view only)

**Global · SHAP · what drives the whole model** (the model leans on cause first, then station and hour)

![SHAP importance](images/07_shap_importance.png)

![SHAP summary](images/08_shap_summary.png)

- Each dot is one incident; right = pushes toward major. Cause has the widest spread, so it moves predictions the most, in both directions
- Colour only means something for number inputs: later hours (pink) push toward major

![SHAP by feature](images/09_shap_by_feature.png)

- **Cause matters most:** about 1.5 times as much as station, and 3 times as much as line or hour
- **Riskiest causes:** Person on Track, then Track / Power (within TTC control). **Safest:** Passenger Alarm
- **Stations:** Chester, Lawrence and York Mills push toward major; end-of-line stations (Finch, Kennedy, Vaughan) push toward minor, possibly because trains can turn back there
- **Time of day:** afternoons and evenings (about 3 pm to 11 pm) push toward major
- **Recent incidents:** none in the past hour lowers the risk; two or more raise it, so problems do pile up
- Month, day of week and time since the last incident matter little

**Local · LIME, checked with SHAP · one incident at a time**

| Incident | Result | Main reasons (LIME and SHAP agree) |
|---|---|---|
| Fire / Smoke, Islington | **Caught:** 46 min · score 0.97 | Cause alone carries it (LIME +0.37 · SHAP +0.55) |
| Door problem, Warden | **Missed:** 12 min · score 0.666 vs cut-off 0.6664 | Cause, station and evening hour pushed it up; no recent incidents pulled it down. Just missed |

| Caught: Fire / Smoke, Islington | Missed: Door problem, Warden |
|---|---|
| ![LIME correct](images/10_lime_correct.png) | ![LIME missed](images/12_lime_missed.png) |
| ![SHAP correct](images/11_shap_waterfall_correct.png) | ![SHAP missed](images/13_shap_waterfall_missed.png) |

- **Caught case:** both methods point to the cause, and little else. They differ on small inputs (Islington: LIME slightly down, SHAP +0.04), which is expected: the two methods measure in different ways
- **Missed case:** three moderate pushes, ending just under the cut-off. The order differs (LIME ranks Warden first, SHAP the cause)

**What this tells us about the optimized model**
- It relies on sensible signals (what happened, where, and when) rather than odd patterns
- SHAP and LIME agree on the top drivers, which makes the pattern more believable. It does not prove cause and effect: both describe what the model does, not what causes a delay
- The missed case shows how sensitive the result is to the cut-off; one example cannot prove the model has no blind spots
- The scores rank incidents by risk; they are not true chances (class weights push all scores up: the average is 0.37 while only 6% of delays are major)

## Results & Evaluation
**Tuning lifted the network above the baseline: PR-AUC 0.155**

- **Test set:** 15,001 incidents (May to Oct 2026), only used for the final check
- **Alert cut-off:** chosen on validation data, then kept as is

**Baseline vs optimized (test set)**

| Model | PR-AUC (main) | ROC-AUC | Recall | Precision | F1 | Accuracy |
|---|---|---|---|---|---|---|
| Logistic regression (baseline) | 0.1519 | 0.7367 | 0.261 | **0.191** | **0.221** | **0.927** |
| Untuned neural network | 0.1483 | 0.7344 | 0.289 | 0.179 | **0.221** | 0.920 |
| **Optimized neural network** | **0.1550** | **0.7534** | **0.316** | 0.160 | 0.213 | 0.908 |

*For comparison, random guessing would score a PR-AUC of about 0.04 (the share of major delays in the test months).*

- The optimized model ranks incidents best (highest PR-AUC and ROC-AUC) and catches the most major delays
- Logistic regression raises fewer false alarms, so its precision and accuracy are higher
- Tuning lifted the neural network from below the simple baseline (0.1483) to above it (0.1550)

**Caught vs missed (out of 591 major and 14,410 minor test incidents)**

| | Major delays caught | Major delays missed | False alarms |
|---|---|---|---|
| Logistic regression | 154 | 437 | 652 |
| Optimized neural network | **187** | **404** | 981 |

- **Trade-off:** 981 false alarms vs 652. It catches more by flagging more (33 more major delays caught)
- Both models still miss most major delays (404 and 437)

![Confusion matrices and curves](images/05_confusion_pr_roc.png)

**What the PR curve shows (main metric)**
- All three models are about 4× above the no-skill line (3.9% of test delays are major)
- Precision reaches about 0.4 only for the few top-ranked delays, then falls fast
- ROC-AUC tells the same story (0.753 vs 0.737 vs 0.734) but looks better, because minor delays are easy
- The curves nearly overlap: tuning helps a little, the inputs limit the rest

**Error analysis**

![Error analysis](images/06_error_analysis.png)

- Both models catch nearly every major delay from Person on Track, Fire / Smoke and Bomb Threat
- The optimized model also catches some Weather, Security and Doors delays, which the baseline almost never flags
- Most errors happen between midnight and 6 am and after 8 pm, when there are fewer incidents to learn from
- **Most confident false alarms:** fire, smoke and bomb threat calls that were cleared in 0 to 6 minutes
- **Most confident misses:** "Passenger Alarm, no trouble found" and "Miscellaneous" codes that still ran 10 to 65 minutes; the code says little about what really happened

**Run time** (NVIDIA RTX 3060 GPU)

| Part | Time |
|---|---|
| Random Search, 25 tries | 19.7 min |
| Bayesian Optimization, 25 tries | 37.9 min |
| Optuna Grid Search, 27 tries | 26.1 min |
| Optuna TPE, 25 tries | 16.2 min |
| Whole notebook, start to finish | 112.1 min |

## Conclusion & Future Work
**Bayesian search wins, but the data limits the gain**

| | 01 · Optimization method | 02 · Tuning time | 03 · Data quality |
|---|---|---|---|
| **Finding** | **Bayesian beats random** | **Fewer tries ≠ less time** | **Clean data beat tuning** |
| | Best score 0.1936 vs 0.1919 | Bayesian: 37.9 min vs Random 19.7 | Leaks inflated scores 4× (0.61 vs 0.15) |
| | Average try 0.173 vs 0.145 | It chose small batches: slower tries | Tuning added only 0.007 on test (0.148 → 0.155) |
| | Found its best 8 tries sooner | Optuna TPE: 0.1932 in just 16.2 min | Delay cause carries most of the signal |

**Other findings**
- Optuna confirmed the result in a second library: both Bayesian methods beat Random and Grid Search
- Adam was the clear optimizer choice; SGD with momentum can match it but needs far more training rounds
- Dropout and weight decay mattered little for this small model; early stopping and the date split did most of the work against overfitting
- The cause of an incident is by far the strongest warning sign, followed by station and time of day

**Recommendations**
- **For TTC:** treat Person on Track, Fire / Smoke, Bomb Threat and Track / Power reports as likely major from the first minute
- **For TTC:** use the model as an early-warning ranking (which incidents to watch first), not as a yes/no decision
- **For TTC:** record more detail for "Passenger Alarm" and "Miscellaneous" codes; these hide most of the missed major delays
- **For tuning:** use a Bayesian method (Optuna TPE was the best value for time here); keep grid search for small checks of 2 or 3 settings

**Limitations**
- **The gain is small:** test PR-AUC 0.1550 for the optimized network vs 0.1519 for logistic regression
- **One seed only:** every model was trained once with seed 42, with no confidence intervals. Differences in the third or fourth decimal (for example 0.1936 vs 0.1932) may not be real
- **Grid Search is not a like-for-like match:** it covers only 3 of the 8 settings, so it shows how settings interact rather than which method is most efficient
- **Patterns change over time:** the test months have fewer major delays (3.9% vs 6.9% in training)
- **Messy locations:** 11% of test incidents have a rare, new or non-station location, so the model knows little about them
- **Missing inputs:** no weather, events, ridership or maintenance data
- **Scores are risk rankings, not true chances:** class weights raise all scores

**Future work (next)**
- **Weather & event data:** add weather, events, ridership and maintenance schedules
- **Monthly retraining:** keep up with changes over time
- **Several random seeds:** re-run the best settings with several seeds and report the average with a confidence interval
- **Prune weak tries early:** try pruning and Optuna's Gaussian process sampler
- **Calibrated risk scores:** so the scores can be read as real chances
- Compare TPE and Gaussian process search with the same time budget, not the same number of tries
- Set the alert cut-off with TTC, based on the cost of a missed major delay against a false alarm
- Give SGD a longer training budget during tuning
- Try gradient-boosted trees as another baseline

## References
- City of Toronto. (2026). *TTC Subway Delay Data* [Data set]. Toronto Open Data. https://open.toronto.ca/dataset/ttc-subway-delay-data/
- Akiba, T., Sano, S., Yanase, T., Ohta, T., & Koyama, M. (2019). Optuna: A next-generation hyperparameter optimization framework. *Proceedings of the 25th ACM SIGKDD Conference*, 2623–2631.
- Bergstra, J., Bardenet, R., Bengio, Y., & Kégl, B. (2011). Algorithms for hyper-parameter optimization. *Advances in Neural Information Processing Systems, 24*.
- Bergstra, J., & Bengio, Y. (2012). Random search for hyper-parameter optimization. *Journal of Machine Learning Research, 13*, 281–305.
- Snoek, J., Larochelle, H., & Adams, R. P. (2012). Practical Bayesian optimization of machine learning algorithms. *Advances in Neural Information Processing Systems, 25*.
- O'Malley, T., Bursztein, E., Long, J., Chollet, F., Jin, H., Invernizzi, L., et al. (2019). *KerasTuner*. https://github.com/keras-team/keras-tuner
- Kingma, D. P., & Ba, J. (2015). Adam: A method for stochastic optimization. *International Conference on Learning Representations*.
- Tieleman, T., & Hinton, G. (2012). Lecture 6.5, RMSProp. *Neural Networks for Machine Learning*, Coursera.
- Sutskever, I., Martens, J., Dahl, G., & Hinton, G. (2013). On the importance of initialization and momentum in deep learning. *International Conference on Machine Learning*.
- Srivastava, N., Hinton, G., Krizhevsky, A., Sutskever, I., & Salakhutdinov, R. (2014). Dropout: A simple way to prevent neural networks from overfitting. *Journal of Machine Learning Research, 15*, 1929–1958.
- Guo, C., & Berkhahn, F. (2016). Entity embeddings of categorical variables. *arXiv:1604.06737*.
- Saito, T., & Rehmsmeier, M. (2015). The precision-recall plot is more informative than the ROC plot when evaluating binary classifiers on imbalanced datasets. *PLOS ONE, 10*(3), e0118432.
- Lundberg, S. M., & Lee, S.-I. (2017). A unified approach to interpreting model predictions. *Advances in Neural Information Processing Systems, 30*.
- Ribeiro, M. T., Singh, S., & Guestrin, C. (2016). "Why should I trust you?": Explaining the predictions of any classifier. *Proceedings of the 22nd ACM SIGKDD Conference*, 1135–1144.

## How to run
- Open `TTC_Major_Delay_Optimization.ipynb` in Jupyter or VS Code and run all cells
- Needs Python 3.12 with TensorFlow, Keras, KerasTuner, Optuna, scikit-learn, pandas, SHAP and LIME (the first cell installs the less common ones)
- Install the exact versions we used: `pip install -r requirements.txt` (for the GPU on Linux/WSL, use `tensorflow[and-cuda]`)
- The data in `data/` is used as is. It is only downloaded from Toronto Open Data if the folder is empty, because the 2025 file keeps changing
- Other machines should give the same results, but the last decimals of the neural network scores can differ slightly
- Full run takes about 2 hours on an NVIDIA RTX 3060 GPU, mostly for tuning (longer on a CPU)
- Tuning results are saved in `tuning/`: a table of every KerasTuner and Optuna try, and a summary
