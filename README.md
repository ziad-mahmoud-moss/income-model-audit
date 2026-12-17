# Income Model Audit

A small decision tree for the UCI Adult income dataset, with feature explanations, group error analysis, and a validation-only threshold experiment.

## Run on Windows

1. Extract the folder to a normal local directory, such as `Desktop/elevvo/Income_Model_Audit`.
2. Run `setup.bat` once. It creates a local environment and installs the dependencies. Internet is needed for this first installation; the dataset is already included.
3. Open `income_model_audit.ipynb` in VS Code. Select **Python (Income Audit)** and use **Run All**.
4. Alternatively, use `run.bat` to repeat the experiment from the terminal, or `run_app.bat` to view the saved audit.

The launchers look for Python 3.11 at the development laptop's known installation path, then try the Windows `py -3.11` launcher. For another installation, create the environment manually:

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe train.py
.\.venv\Scripts\python.exe -m streamlit run app.py
```

The notebook and `train.py` run the same experiment. Run either one; running both is unnecessary. The app reads saved results and does not require a new training run. It is an audit viewer, not a live income-decision service.

## Method

- Preserve the supplied `adult.data` / `adult.test` assignment.
- Split the original training file into 26,045 training records and 6,516 validation records. Keep exact full-record duplicates together using `GroupShuffleSplit` with seed 42.
- Treat `?` as missing, ignore the test file's opening comment, and remove trailing periods from test labels.
- Use 10 predictors. Exclude `sex` and `race` from the model but keep them for auditing. Exclude the survey weight `fnlwgt` and the redundant text `education` column.
- Fit median/mode imputation and one-hot encoding on training only, inside a pipeline.
- Fit one `DecisionTreeClassifier(max_depth=4, min_samples_leaf=100, random_state=42)`. These are fixed readability choices; there is no large hyperparameter search.
- Compare the default threshold with a global threshold chosen by validation F1. No refitting or threshold selection uses test outcomes.
- Compute validation permutation importance and inspect actual decision paths for selected test predictions.
- Report group false-positive rates, false-negative rates, recall, and class counts for both thresholds.

## Included test results

Positive class: reported historical income **>50K**. Test set: **16,281 records**. Results are unweighted record-level estimates.

| Metric | Default threshold 0.50 | Validation-selected threshold 0.30 |
| --- | ---: | ---: |
| Accuracy | 84.48% | 76.40% |
| Precision | 75.53% | 50.03% |
| Recall | 50.73% | 86.90% |
| F1 | 60.69% | 63.50% |
| ROC-AUC | 0.8781 | 0.8781 |
| Average precision | 0.6703 | 0.6703 |

The lower threshold catches more positive cases but generates substantially more false positives. It is selected for validation F1, not because it improves every metric. ROC-AUC and average precision use scores, so changing a decision threshold does not change them. The `pr_auc` column in output files refers to average precision.

![Validation permutation importance](outputs/feature_importance.png)

![Test group errors at the validation-selected threshold](outputs/sex_error_rates.png)

See [the generated report](outputs/report.md) for selected prediction explanations, group comparisons, and data limitations. The full tree is saved in `outputs/decision_tree.png`; its majority-class labels use threshold 0.50.

## Files

| File | Purpose |
| --- | --- |
| `income_model_audit.ipynb` | Main experiment, with actual saved outputs |
| `train.py` | Terminal version of the notebook experiment |
| `audit.py` | Data loading, model construction, metrics, explanations, and plotting helpers |
| `app.py` | Small viewer for the saved audit |
| `NOTES_AR.md` | Arabic walkthrough and interview explanations |
| `data/` | Original UCI files, attribution, URLs, and hashes |
| `models/income_tree.joblib` | Fitted preprocessing and tree pipeline |
| `outputs/summary.json` | Parameters, threshold, test metrics, versions, and hashes |
| `outputs/` | Split records, predictions, group tables, figures, and report |

## Reproducibility and limitations

The bundled notebook cells were executed sequentially through IPython on Linux, Python 3.12.16, scikit-learn 1.8.0. Notebook schema validation, terminal execution, model reload, and headless Streamlit interaction checks are recorded in `outputs/verification.json`. The environment did not allow a separate Jupyter kernel service. The Windows launchers are supplied for the laptop and have not been executed on Windows here. Python 3.11 is supported by the pinned core dependencies; select the supplied environment in VS Code rather than a different project kernel.

The training file has 24 exact duplicate records, the test file has 5, and 23 test records also appear exactly in the supplied training file. The official train/test assignment is retained and this overlap is disclosed. There is no person identifier, so unique-person separation cannot be guaranteed.

Some groups have few actual positive records. Small denominators are flagged; the audit contains descriptive rates, without confidence intervals or intersectional analysis. Removing sex and race does not remove their proxies and is not a guarantee of fairness. Permutation importance is model-specific and non-causal. The shallow tree's leaf fractions are not calibrated individual probabilities. The dataset is historical and does not represent current incomes. These educational results do not justify real employment, lending, or eligibility decisions.

Saved scikit-learn models should be loaded using the matching dependency versions and only from a trusted source. Rerunning the experiment creates a fresh model and overwrites the generated outputs.

## Data attribution

Becker, B. & Kohavi, R. (1996). Adult [Dataset]. UCI Machine Learning Repository. https://doi.org/10.24432/C5XW20.

Dataset page: https://archive.ics.uci.edu/dataset/2/adult

The original files are included unchanged. Dataset license: [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Source URLs and SHA-256 hashes are in `data/source.json`.
