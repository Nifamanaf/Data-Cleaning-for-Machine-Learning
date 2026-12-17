# Project - Data Cleaning for Machine Learning

# Data Cleaning for Machine Learning

A Python-based system that evaluates alternative data cleaning techniques and automatically selects the best-performing configuration using machine learning validation metrics.

## Features

- Dataset validation and data quality profiling
- Patient-aware dataset partitioning
- Baseline machine learning classification
- Adaptive data cleaning and automatic strategy selection
- Customisable cleaning configurations
- Efficiency and scalability evaluation
- Performance visualisation
- Functional and integration testing

## Dataset

Diabetes 130 US Hospitals for Years 1999–2008

Source: https://www.kaggle.com/datasets/brandao/diabetes

Supporting research: https://doi.org/10.1155/2014/781670

## Requirements

- Python 3.14.6
- pandas 3.0.3
- NumPy 2.4.6
- scikit-learn 1.9.0
- Matplotlib 3.11.0

Development environment: Spyder IDE.

## Installation

Download or clone the repository and install the dependencies using:

`python -m pip install -r requirements.txt`

## Execution

Open the project in Spyder and run the following scripts sequentially using F5.

1. `DatasetValidation.py`
2. `DataQualityProfiling.py`
3. `DataPreparation.py`
4. `BaselineModel.py`
5. `AdaptiveCleaning.py`
6. `ScalabilityEvaluation.py`
7. `FinalEvaluation.py`
8. `FunctionalTests.py`

`CleaningStrategies.py` is a supporting module and does not require separate execution.

## Configuration

Missing-value thresholds, imputation methods, rare-category grouping and selection metrics can be customised in `AdaptiveCleaning.py`.

## Project Directories

- `Dataset/` contains the source CSV file.
- `Outputs/` contains generated results and visualisations.

## Testing

All eight functional and integration tests passed with zero failures and zero errors.

## Project Links

- GitHub Repository: [INSERT GITHUB REPOSITORY URL]
- Video Demonstration: [INSERT VIDEO DEMONSTRATION URL]
