# Census Income Classification with FastAPI

## Project Repository

[GitHub Repository](https://github.com/JustAn0ther/Deploying-a-Scalable-ML-Pipeline-with-FastAPI)

## Project Overview

This project uses a Random Forest Classifier to predict whether
an individual's annual income exceeds $50,000 based on Census
Bureau data.

The machine learning pipeline processes the data, trains the
classifier, evaluates model performance and saves the trained
model and categorical encoder. Model performance is also
evaluated across eight categorical features.

A FastAPI application provides endpoints for a welcome message
and income classification predictions.

## Model Performance

| Metric | Score |
|--------|-------|
| Precision | 0.7932 |
| Recall | 0.5918 |
| F1 Score | 0.6779 |

## Project Documentation

- [Model Card](model_card.md)
- [Data Slice Performance](slice_output.txt)
- [Unit Test Results](screenshots/unit_test.png)
- [Local API Results](screenshots/local_api.png)
- [Continuous Integration](screenshots/continuous_integration.png)

---


Working in a command line environment is recommended for ease of use with git and dvc. If on Windows, WSL1 or 2 is recommended.

# Environment Set up (pip or conda)
* Option 1: use the supplied file `environment.yml` to create a new environment with conda
* Option 2: use the supplied file `requirements.txt` to create a new environment with pip
    
## Repositories
* Create a directory for the project and initialize git.
    * As you work on the code, continually commit changes. Trained models you want to use in production must be committed to GitHub.
* Connect your local git repo to GitHub.
* Setup GitHub Actions on your repo. You can use one of the pre-made GitHub Actions if at a minimum it runs pytest and flake8 on push and requires both to pass without error.
    * Make sure you set up the GitHub Action to have the same version of Python as you used in development.

# Data
* Download census.csv and commit it to dvc.
* This data is messy, try to open it in pandas and see what you get.
* To clean it, use your favorite text editor to remove all spaces.

# Model
* Using the starter code, write a machine learning model that trains on the clean data and saves the model. Complete any function that has been started.
* Write unit tests for at least 3 functions in the model code.
* Write a function that outputs the performance of the model on slices of the data.
    * Suggestion: for simplicity, the function can just output the performance on slices of just the categorical features.
* Write a model card using the provided template.

# API Creation
*  Create a RESTful API using FastAPI this must implement:
    * GET on the root giving a welcome message.
    * POST that does model inference.
