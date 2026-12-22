# Group15_Data_Analysis (Part 1)

Target column: `environmental_condition`. Input: `Data/raw/precision_agriculture_dataset.csv`.

## Run order (from the project folder, venv active)
    pip install -r requirements.txt
    python Source_Code/01_inspect_clean.py
    python Source_Code/02_exploration.py
    python Source_Code/03_temporal_analysis.py     # Steps 1, 3, 4
    python Source_Code/04_spatial_analysis.py      # Step 2
    python Source_Code/05_make_splits.py           # Steps 5-8 and leakage checks
    python Source_Code/temporal_features.py        # Step 10
    python Source_Code/06_cross_validation.py      # Steps 9, 11 (repeat until it prints 40 / 40)
    python Source_Code/07_compare_results.py
    python Source_Code/08_make_report.py           # needs reportlab

`Source_Code/09_make_presentation.js` (Node, pptxgenjs) documents how the slides were built.

## Folders
- `Data/`: cleaned data, diagnostics, split files, JSON configurations
- `Results/Tables/`: fold metrics, predictions, comparisons; `Results/Figures/`: figures
- `Report/`, `Presentation/`

The final test set (`Data/test_index.csv`) is reserved for Part 2.
Exploration scripts 01-02 were run with Python 3.13 and the pinned requirements; scripts 03-08 were run with
Python 3.12 (see `Data/environment_part1.txt`). Small numeric differences are possible on another setup.
