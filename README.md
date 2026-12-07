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
    C --> D[Split by date<br/>70% train / 15% check / 15% test]
    D --> E1[KerasTuner<br/>Random Search]
    D --> E2[KerasTuner<br/>Bayesian]
    D --> E3[Optuna<br/>Grid Search]
    D --> E4[Optuna<br/>TPE]
    E1 --> F[Best settings<br/>on check set]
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
  - Station, cause and line each get an **embedding**: a short list of numbers the model learns for every value
  - These are joined with time and recent-incident inputs, then go through 1 to 3 hidden layers
  - Output: the chance that the incident becomes a major delay
- **Why this model:**
  - Handles 75 stations and 12 causes without hundreds of extra columns
  - Trains fast, so 50 tuning tries finish in a reasonable time
  - Has many settings that change the result, which is the focus of this course

### 1. Data Preprocessing
| Step | What we did | Why / effect on the model |
|---|---|---|
| Combine files | Stacked three years of files with different layouts and column names | One clean table to work from |
| Station names | Matched free-text locations (e.g. "DAVISVILLE BUILD UP") to the 75 real stations; 5.9% did not match and became "Other location" | Fewer, cleaner categories, so the model learns more from each |
| Cause groups | Turned 198 delay codes into 12 plain groups plus "Other" (Person on Track, Signals, Train Equipment, ...) and tagged each as within or outside TTC control | Easier to explain, still works when TTC adds new codes |
| Recent history | Added incidents on the same line in the past hour and minutes since the last one | Captures problems piling up |
| Time inputs | Hour, weekday and month drawn on a circle (11 pm sits next to midnight) plus rush-hour and weekend flags | Smooth inputs the model can use directly |
| Scaling | Long gaps squashed with a log; everything already in a small range, so no extra normalization | Stable training, safe to try higher learning rates |
| Encoding | Each category becomes one ID for the embedding layer; rare values share one "other" ID | Far fewer inputs and faster tuning |
| No augmentation | No made-up rows | Incidents are real events; fake rows would blur the time order |
| Leaks removed | Dropped "Min Gap" and "Bound", which are only filled in after the delay | Without this, scores look far better than real life |
| Time split | Train 70% (oldest), check 15%, test 15% (newest) | Tests on the future, like real use |
| Class weights | Major delays count more during training | Stops the model from always saying "minor" |

**The data after cleaning**

| | Incidents | Dates | Major delays |
|---|---|---|---|
| All | 100,002 | Jan 2023 to Oct 2026 | 6.3% |
| Train | 70,001 | Jan 2023 to Oct 2025 | 6.9% |
| Check (validation) | 15,000 | Oct 2025 to May 2026 | 6.3% |
| Test | 15,001 | May 2026 to Oct 2026 | 3.9% |

- About 65% of incidents cause no delay at all; only about 1 in 16 reaches 10 minutes
- Bomb threats (55%), fire / smoke (54%) and person on track (31%) are the causes most likely to become major

![Data overview](images/01_data_overview.png)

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

- **Methods compared**, same budget of 25 tries each:
  - **Random Search** (baseline): picks settings at random. Grid search was skipped because 8 settings would need thousands of runs
  - **Bayesian Optimization** (advanced): learns from earlier tries and picks the most promising next one (first 5 tries random)
- **Target score:** PR-AUC on the check set (see [5. Evaluation Metrics](#5-evaluation-metrics))

**Random Search vs Bayesian Optimization**

| | Random Search | Bayesian Optimization |
|---|---|---|
| Best check score (PR-AUC) | 0.1919 | **0.1936** |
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

**Cross-check with Optuna**
- To check that the results are not tied to one tool, we repeated the search with Optuna, a second tuning library
  - **Optuna Grid Search:** every combination of optimizer (3) x learning rate (3) x batch size (3) = 27 tries, other settings fixed at middle values
  - **Optuna TPE:** a different Bayesian method, same search space and 25 tries as KerasTuner

| Method | Best check score | Best model on test | Average try | Total time |
|---|---|---|---|---|
| KerasTuner Random Search | 0.1919 | 0.1526 | 0.1447 | 19.7 min |
| KerasTuner Bayesian | **0.1936** | 0.1550 | **0.1727** | 37.9 min |
| Optuna Grid Search | 0.1911 | 0.1512 | 0.1628 | 26.1 min |
| Optuna TPE (Bayesian) | 0.1932 | **0.1598** | 0.1685 | **16.2 min** |

![Optuna comparison](images/02b_optuna_comparison.png)

- **Bayesian methods won in both libraries:** both beat Random and Grid Search on the check set
- **Optuna TPE was the most efficient:** almost the same best score as KerasTuner Bayesian in less than half the time, because it mostly chose medium and large batches (shorter tries)
- **Grid Search started strong but stalled:** its fixed middle settings were good from the first try (0.190) but also capped it at 0.1911
- **The grid shows that optimizer and learning rate depend on each other:** SGD scores 0.077 at learning rate 0.0001 but 0.190 at 0.01; Adam works well across the whole range
- **Different winners, same score:** TPE's best model is much bigger (2 layers of 256 units, dropout 0.5) than KerasTuner's (1 layer of 32 units), yet both score about 0.193
- **Final model stays KerasTuner Bayesian:** highest check score. TPE's best model did better on test, but picking it for that reason would mean choosing with the test set, so it is reported only

**Why not a full grid search?** With 8 settings and 3 to 6 values each, a full grid would need thousands of runs. That is why the Optuna grid only covers the 3 settings that mattered most, and Random and Bayesian search cover all 8 in 25 tries.

**Why PR-AUC as the target?** Major delays are only about 6% of incidents. A model that always says "minor" would be 94% accurate but useless; PR-AUC only rewards catching the major ones.

### 3. Optimizer & Regularization Choices
| Setting | Value | What it does |
|---|---|---|
| Optimizer | From tuning | Decides how the model adjusts itself after each batch |
| Momentum | 0.9 (SGD only) | Keeps part of the last step, smoothing out noisy updates |
| Dropout | From tuning | Randomly turns off parts of the network while training so it cannot memorize |
| Weight decay (L2) | From tuning | Keeps the model's numbers small and simple |
| Learning rate schedule | Halve the learning rate when progress stalls for 2 rounds | Big steps first, small careful steps later |
| Early stopping | Stop after 6 rounds with no progress, keep the best round | Avoids overfitting and wasted time |

**Selected optimizer: Adam**
- Both tuners picked it, and it was the optimizer in all top 5 tries of both searches
- It adjusts the step size for each part of the model on its own; quiet stations with few incidents still get useful updates
- It reaches its best score in about 3 rounds of training, which matters when each tuning try is limited to 20 rounds

**Final model choice:** the best model from tuning (check score 0.1938) beat the same settings trained again from scratch (0.1903), so it was kept. Only the check set was used to decide; the test set was never used for any choice.

**Effect of each choice (one change at a time)**

| Version | Best check score | Best round | Overfitting gap | What it shows |
|---|---|---|---|---|
| Tuned (Adam) | 0.1902 | 3 | 0.0065 | Fast and stable |
| Adam, default learning rate | 0.1889 | 7 | 0.0039 | Slower, very stable |
| RMSProp | 0.1766 | 8 | 0.0110 | Gets stuck lowest |
| SGD + momentum | 0.1927 | 30 | 0.0248 | Slightly higher score, but 10x slower and overfits most |
| No dropout / L2 | 0.1887 | 3 | 0.0059 | Almost no change |
| No learning rate schedule | 0.1902 | 3 | 0.0065 | Same peak, then the score slips |

*Overfitting gap = check loss minus training loss at the best round; bigger means more memorizing.*

![Optimizer and regularization](images/03_optimizer_regularization.png)

- **Momentum:** SGD with momentum was still improving after 30 rounds. This is why it failed during tuning, where tries stop at 20 rounds
- **Dropout and weight decay:** little effect. The final model has only about 2,600 numbers to learn and 70,000 training rows, so it has little room to memorize. Early stopping already handles overfitting
- **Learning rate schedule:** does not raise the peak (reached at round 3, before it kicks in) but keeps later rounds steady (0.1855 vs 0.1800 at the last round)

### 4. Training Process & Challenges
**Learning curves**

![Learning curves](images/04_learning_curves.png)

- The check score peaks early (round 3), while training loss keeps dropping: extra rounds only memorize the training data
- Early stopping goes back to the best round, so extra rounds cost time but not quality

**Challenges found and how we handled them**

| Challenge | What we saw | What we did |
|---|---|---|
| Leaking columns | With "Min Gap", even logistic regression scores 0.61, four times the honest 0.15. When direction is missing, only 0.2% of delays are major (vs 10.8%) | Removed both columns |
| Rare major delays | Without extra weight, the model catches only 3% of major delays | Class weights: catches 62% at the same cut-off |
| Patterns change over time | Test months have fewer major delays (3.9% vs 6.9%), so test scores are lower than check scores | Split by date so results stay honest; retraining over time is recommended |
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

- **Baselines:** logistic regression (simple model) and an untuned neural network
- The alert cut-off for each model is picked on the check set, then used unchanged on the test set

### 6. Explainability
| Method | What it shows | Why we chose it |
|---|---|---|
| **SHAP** | Which inputs matter most overall, and for each incident | Works with any model, including ours; each input's share adds up exactly to the prediction; uses readable inputs (station, cause, hour) |
| **LIME** | Why one single incident got its prediction | Quick and easy to read; a second method to check SHAP's story |

- **Not used:** gradient-based methods (station and cause are IDs, so gradients mean nothing), Grad-CAM (made for images), permutation importance (overall view only)

**What SHAP shows across all incidents**

![SHAP importance](images/07_shap_importance.png)

![SHAP by feature](images/09_shap_by_feature.png)

- **Cause matters most:** about 1.5 times as much as station, and 3 times as much as line or hour
- **Riskiest causes:** Person on Track, then Track / Power (within TTC control). **Safest:** Passenger Alarm
- **Stations:** Chester, Lawrence and York Mills push toward major; end-of-line stations (Finch, Kennedy, Vaughan) push toward minor, possibly because trains can turn back there
- **Time of day:** afternoons and evenings (about 3 pm to 11 pm) push toward major
- **Recent incidents:** none in the past hour lowers the risk; two or more raise it, so problems do pile up
- Month, day of week and time since the last incident matter little

**What LIME and SHAP show for single incidents**

| Incident | Result | Main reasons (both methods agree) |
|---|---|---|
| Fire / smoke at Islington, 46 min | Correctly flagged (score 0.97) | Cause alone (SHAP +0.55, LIME +0.37) |
| Door problem at Warden, 12 min | Missed (score 0.666, cut-off 0.6664) | Cause, station and evening pushed it up; no recent incidents pulled it down. A borderline case |

| Correct major delay | Missed major delay |
|---|---|
| ![LIME correct](images/10_lime_correct.png) | ![LIME missed](images/12_lime_missed.png) |
| ![SHAP correct](images/11_shap_waterfall_correct.png) | ![SHAP missed](images/13_shap_waterfall_missed.png) |

**What this tells us about the optimized model**
- It relies on sensible signals (what happened, where, and when) rather than odd patterns
- SHAP and LIME agree, so the explanations can be trusted
- The scores rank incidents by risk; they are not true chances (class weights push all scores up: the average is 0.37 while only 6% of delays are major)

## Results & Evaluation
**Baseline vs optimized (test set, May to Oct 2026)**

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

![Confusion matrices and curves](images/05_confusion_pr_roc.png)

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
**Key findings**
- Bayesian Optimization beat Random Search with the same budget: a better model, a better average try, and it got there 8 tries sooner
- It still took longer overall (37.9 vs 19.7 min) because it chose small batches, so fewer tries does not always mean less time
- Optuna confirmed the result in a second library: TPE (Bayesian) matched the best score in 16.2 min, the fastest of all four methods, and its best model scored highest on test (0.1598)
- Adam was the clear optimizer choice; SGD with momentum can match it but needs far more training rounds
- Dropout and weight decay mattered little for this small model; early stopping and the date-based split did most of the work
- Removing leaking columns was the most important step: without it, every score would have looked four times better than reality
- The cause of an incident is by far the strongest warning sign, followed by station and time of day

**Recommendations**
- **For TTC:** treat Person on Track, Fire / Smoke, Bomb Threat and Track / Power reports as likely major from the first minute
- **For TTC:** use the model as an early-warning ranking (which incidents to watch first), not as a yes/no decision
- **For TTC:** record more detail for "Passenger Alarm" and "Miscellaneous" codes; these hide most of the missed major delays
- **For tuning:** use a Bayesian method (Optuna TPE was the best value for time here); keep grid search for small checks of 2 or 3 settings

**Future work**
- Add data the model does not have yet: weather, events, ridership and maintenance schedules
- Retrain regularly (for example monthly) to keep up with changes over time
- Try pruning (stopping weak tries early) and Optuna's Gaussian process sampler
- Give SGD a longer training budget during tuning
- Try gradient-boosted trees as another baseline
- Calibrate the scores so they can be read as real chances

## References
- City of Toronto. (2026). *TTC Subway Delay Data* [Data set]. Toronto Open Data. https://open.toronto.ca/dataset/ttc-subway-delay-data/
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
