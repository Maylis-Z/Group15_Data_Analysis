# Group15_Data_Analysis — Part 1

## Project Overview

This project focuses on analyzing a precision agriculture dataset and building machine learning models to predict the environmental condition.

- **Target column:** `environmental_condition`
- **Input dataset:** `Data/raw/precision_agriculture_dataset.csv`
- **Models:** Decision Tree and Random Forest
- **Validation strategies:** Stratified K-Fold, Time Series Split, Group K-Fold by sensor, and Group K-Fold by field zone.

## Requirements

- Python
- Required Python libraries listed in `requirements.txt`
- A virtual environment (recommended)

Activate your virtual environment and run all commands from the project root directory.

## Execution Order

Run the scripts in the following order:

```bash
pip install -r requirements.txt

python Source_Code/01_inspect_clean.py
python Source_Code/02_exploration.py
python Source_Code/03_temporal_analysis.py
python Source_Code/04_spatial_analysis.py
python Source_Code/05_make_splits.py
python Source_Code/temporal_features.py
python Source_Code/06_cross_validation.py
python Source_Code/07_compare_results.py
python Source_Code/08_make_report.py
```

**Important notes:**
- Scripts `01` and `02` perform initial data inspection, cleaning, and exploration.
- Scripts `03` and `04` perform temporal and spatial analysis.
- Script `05` creates the data splits and performs leakage checks.
- `temporal_features.py` generates temporal features.
- Script `06` runs the cross-validation experiments. Run it again if necessary until all experiments are completed. The current expected completion message is `20 / 20`.
- Script `07` generates comparison tables and figures.
- Script `08` generates the report and requires `reportlab`.

The file `Source_Code/09_make_presentation.js` contains the code used to generate the presentation. It requires Node.js and the `pptxgenjs` package.

## Project Structure

- **Data/** — Raw and cleaned datasets, diagnostics, data splits, and experiment configurations.
- **Source_Code/** — Data preparation, analysis, feature engineering, model evaluation, and report-generation scripts.
- **Results/Tables/** — Cross-validation metrics, predictions, and model comparison tables.
- **Results/Figures/** — Visualizations and evaluation figures.
- **Report/** — Project report.
- **Presentation/** — Project presentation.

## Data Splitting and Final Test Set

The final test set (`Data/test_index.csv`) is reserved for Part 2 and is not used during Part 1 cross-validation experiments.

## Python Environment

The initial exploration scripts (`01_inspect_clean.py` and `02_exploration.py`) were executed using Python 3.13 with the pinned requirements.

Scripts `03` through `08` were executed using Python 3.12. The environment details are documented in:

`Data/environment_part1.txt`

Small numerical differences may occur when running the scripts with different Python versions or library environments.