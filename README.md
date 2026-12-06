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
    D --> E1[Random Search<br/>25 tries]
    D --> E2[Bayesian Optimization<br/>25 tries]
    E1 --> F[Best settings]
    E2 --> F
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
| Station names | Matched hundreds of spellings (e.g. "DAVISVILLE BUILD UP") to the 75 real stations | Fewer, cleaner categories, so the model learns more from each |
| Cause groups | Turned the delay codes into 12 plain groups (Person on Track, Signals, Train Equipment, ...) and tagged each as within or outside TTC control | Easier to explain, still works when TTC adds new codes |
| Recent history | Added incidents on the same line in the past hour and minutes since the last one | Captures problems piling up |
| Time inputs | Hour, weekday and month drawn on a circle (11 pm sits next to midnight) plus rush-hour and weekend flags | Smooth inputs the model can use directly |
| Scaling | Long gaps squashed with a log; everything already in a small range, so no extra normalization | Stable training, safe to try higher learning rates |
| Encoding | Each category becomes one ID for the embedding layer; rare values share one "other" ID | Far fewer inputs and faster tuning |
| No augmentation | No made-up rows | Incidents are real events; fake rows would blur the time order |
| Leaks removed | Dropped "Min Gap" and "Bound", which are only filled in after the delay | Without this, scores look far better than real life |
| Time split | Train 70% (oldest), check 15%, test 15% (newest) | Tests on the future, like real use |
| Class weights | Major delays count more during training | Stops the model from always saying "minor" |

<!-- PREP_FIGURES -->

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

<!-- HPO_RESULTS -->

### 3. Optimizer & Regularization Choices
| Setting | Value | What it does |
|---|---|---|
| Optimizer | From tuning | Decides how the model adjusts itself after each batch |
| Momentum | 0.9 (SGD only) | Keeps part of the last step, smoothing out noisy updates |
| Dropout | From tuning | Randomly turns off parts of the network while training so it cannot memorize |
| Weight decay (L2) | From tuning | Keeps the model's numbers small and simple |
| Learning rate schedule | Halve the learning rate when progress stalls for 2 rounds | Big steps first, small careful steps later |
| Early stopping | Stop after 6 rounds with no progress, keep the best round | Avoids overfitting and wasted time |

<!-- OPT_RESULTS -->

### 4. Training Process & Challenges
<!-- TRAINING_RESULTS -->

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

<!-- XAI_RESULTS -->

## Results & Evaluation
<!-- RESULTS -->

## Conclusion & Future Work
<!-- CONCLUSION -->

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
- Needs Python 3.12 with TensorFlow, Keras, KerasTuner, scikit-learn, pandas, SHAP and LIME (the first cell installs the less common ones)
- Full run takes about 1.5 to 2 hours, mostly for tuning
- Tuning results are saved in `tuning/`: a table of every try, a summary and the best models
