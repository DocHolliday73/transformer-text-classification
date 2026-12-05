
# IMDb Sentiment Classification

![Python](https://img.shields.io/badge/Python-3776AB?logo=python&logoColor=white)
![Scikit-learn](https://img.shields.io/badge/scikit--learn-F7931E?logo=scikitlearn&logoColor=white)
![Jupyter](https://img.shields.io/badge/Jupyter-F37626?logo=jupyter&logoColor=white)
![License](https://img.shields.io/badge/License-MIT-green)
![Status](https://img.shields.io/badge/Status-In%20Development-blue)

## Overview

A Natural Language Processing (NLP) project exploring
machine learning and transformer-based approaches to
binary sentiment classification.

The project currently implements a classical machine
learning baseline using TF-IDF feature extraction and
Logistic Regression, with future plans to evaluate
transformer-based models.

The objective is to classify IMDb movie reviews as
positive or negative and establish a measurable baseline
for comparison with more advanced NLP architectures.

## Results

The baseline model was evaluated on 25,000 independent
test reviews.

| Evaluation Metric | Score |
|-------------------|-------|
| Accuracy          | 89.47% |
| Precision         | 89.14% |
| Recall            | 89.89% |
| F1 Score          | 89.51% |

### Confusion Matrix

| Actual / Predicted | Negative | Positive |
|--------------------|---------:|---------:|
| Negative           | 11,131   | 1,369    |
| Positive           | 1,264    | 11,236   |

## Dataset

The project uses the
[Stanford IMDb dataset](https://huggingface.co/datasets/stanfordnlp/imdb)
through Hugging Face Datasets.

| Dataset Split | Samples |
|---------------|--------:|
| Training      | 25,000  |
| Testing       | 25,000  |
| Total labeled | 50,000  |

Both labeled splits contain an equal distribution of
positive and negative movie reviews.

### Exploratory Data Analysis

- Dataset structure and label distribution
- Review length statistics
- Review length distribution visualization
- Inspection of example reviews

The average training review contains approximately
234 words.

## Methodology

1. Load the IMDb dataset.
2. Explore the dataset and class distributions.
3. Extract text features using TF-IDF.
4. Train a Logistic Regression classifier.
5. Generate predictions on the independent test set.
6. Evaluate accuracy, precision, recall and F1 score.
7. Visualize the confusion matrix.

The TF-IDF vectorizer is fitted exclusively on the
training dataset and then applied to the test dataset
to prevent feature-extraction data leakage.

### Model Configuration

| Parameter | Value |
|-----------|-------|
| Maximum features | 20,000 |
| N-gram range | Unigrams and bigrams |
| Minimum document frequency | 2 |
| Maximum document frequency | 0.95 |
| Logistic Regression C | 1.0 |
| Maximum iterations | 1,000 |

## Repository Structure

    transformer-text-classification/
    ├── notebooks/
    │   ├── 01_data_exploration.ipynb
    │   └── 02_baseline_model.ipynb
    ├── tests/
    │   └── test_environment.py
    ├── .gitignore
    ├── LICENSE
    ├── README.md
    └── requirements.txt

## Technologies

- Python
- scikit-learn
- Hugging Face Datasets
- NumPy
- Matplotlib
- Jupyter Notebook

PyTorch and Hugging Face Transformers are included
in the development environment for future experiments.

## Getting Started

### Clone the repository

    git clone https://github.com/DocHolliday73/transformer-text-classification.git
    cd transformer-text-classification

### Create a virtual environment

    python3 -m venv .venv

Activate on macOS or Linux:

    source .venv/bin/activate

Activate on Windows PowerShell:

    .\.venv\Scripts\Activate.ps1

### Install dependencies

    python -m pip install --upgrade pip
    pip install -r requirements.txt

### Launch Jupyter Notebook

    jupyter notebook

Run the notebooks in the following order:

1. [Data Exploration](notebooks/01_data_exploration.ipynb)
2. [Baseline Model](notebooks/02_baseline_model.ipynb)

An internet connection is required for the initial
dataset download.

## Testing

An environment smoke test is included to verify that
PyTorch, Transformers and Datasets can be imported.

    pip install pytest
    python -m pytest tests/

## Roadmap

- [x] Dataset exploration
- [x] TF-IDF feature extraction
- [x] Logistic Regression baseline
- [x] Quantitative model evaluation
- [x] Confusion matrix visualization
- [ ] Improve dependency management
- [ ] Add model-specific automated tests
- [ ] Introduce a transformer-based classifier
- [ ] Compare classical and transformer-based models
- [ ] Explore model deployment

## Author

Sheldon Dias

Software Engineering (Co-op) Student
University of Guelph

[LinkedIn](https://www.linkedin.com/in/sheldondias73/)

## License

This project is licensed under the MIT License.
See [LICENSE](LICENSE) for details.
