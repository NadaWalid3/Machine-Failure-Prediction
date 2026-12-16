# Machine Failure Monitor

An educational predictive-maintenance project using the AI4I 2020 dataset. It includes a structured notebook and a Streamlit interface for exploring binary machine-failure predictions. The app is decision support only; it is not a safety system or production-validated model.

## Project contents

- `Machine_Failure_Project.ipynb` — problem framing, cleaning, EDA, preprocessing, validation, evaluation, error analysis and model explanation.
- `app.py` — responsive Streamlit assessment interface.
- `train_model.py` — optional command-line training path for refreshing the same app artifact without running the notebook.
- `ai4i2020.csv` — project dataset copy.
- `artifacts/ai4i_failure_pipeline.joblib` — generated fitted pipeline (created by the training command).

## Run locally

Python 3.10 or newer is recommended. From this folder:

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate
# macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
# First run all notebook cells through “Save the complete pipeline” to create the app model.
python -m streamlit run app.py
```

On Windows PowerShell, `./run_app.ps1` sets conservative BLAS thread limits before starting Streamlit, which helps avoid memory errors on smaller machines. Open the local URL printed by Streamlit. The notebook is the main training workflow: it uses a stratified 80/20 holdout, tunes a small logistic-regression grid using 5-fold stratified CV on the development partition, and saves the complete preprocessing/model pipeline in the exact format used by the app. The optional `python train_model.py` command repeats that training path for a terminal-only refresh. The UI loads the saved artifact; rerun training after changing the data or training choices.

## GitHub / Streamlit Community Cloud

Push this folder to a GitHub repository, including `ai4i2020.csv`, `requirements.txt`, and the generated `artifacts/ai4i_failure_pipeline.joblib`. In Streamlit Community Cloud, select the repository and set the app file to `app.py`. Keep the training and inference environment versions compatible with the artifact. Do not publish secrets. Check the dataset's redistribution terms before sharing the CSV publicly.

## Modeling choices

The target is `Machine failure`. Inputs are air temperature, process temperature, rotational speed, torque, tool wear, and product type. `UDI` and `Product ID` are identifiers. `TWF`, `HDF`, `PWF`, `OSF`, and `RNF` are failure-mode labels and are excluded to prevent target leakage. Imputation, scaling, and encoding are kept inside the pipeline. Class weighting is used to account for the rare positive class; the displayed score is not guaranteed to be calibrated.

## Limitations

AI4I 2020 is synthetic. Random-split evaluation does not demonstrate generalization to future operating periods, new machines, sites, or changing sensors. Select alert thresholds with maintenance stakeholders and validate on representative operational data before any real use. The app does not control equipment.

