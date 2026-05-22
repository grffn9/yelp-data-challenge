# Yelp Data Challenge

## Description
This project explores the Yelp dataset and builds predictive models around two tasks:

1. Predicting business attributes from aggregated review text using TF-IDF features and a neural network.
2. Predicting user elite status using sentiment analysis, network (PageRank) features, and traditional ML models.

The work is currently organized as research notebooks with exploratory analysis, feature engineering, and model evaluation.

## Installation
1. Create and activate a Python 3.10+ virtual environment.
2. Install dependencies:

```bash
pip install pandas numpy scikit-learn tensorflow nltk textblob networkx seaborn matplotlib
```

3. Download required NLTK resources:

```python
import nltk
nltk.download('punkt')
nltk.download('stopwords')
```

## Usage
- Open the notebooks in Jupyter or VS Code:
  - notebooks/Task_1.ipynb: business attribute prediction from reviews.
  - notebooks/Task_2.ipynb: elite user prediction with sentiment and graph features.
- Update the dataset path in the notebooks to point to your local data file (for example, data/raw/FinalDataWithUsers.csv).

## Project Structure
```
.
├── notebooks/
│   ├── Task_1.ipynb
│   └── Task_2.ipynb
├── reports/
│   ├── Presentation.pptx
│   └── Report.docx
├── data/
│   ├── raw/
│   └── processed/
└── README.md
```
