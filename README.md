# Yelp business attributes and Elite status

Two prediction tasks on the [Yelp Open Dataset](https://www.yelp.com/dataset), restricted to
New Jersey businesses with at least 50 reviews (123,487 reviews of 1,002 businesses):

1. **Business attributes from review text.** Can the combined text of a business's reviews
   predict 15 yes/no attributes such as "takes credit cards", "offers delivery" or "good for
   kids"? (Multi-label classification with TF-IDF features and a small neural network.)
2. **Elite status from user behavior.** Can engagement, review style, sentiment and a PageRank
   influence score predict which reviewers hold Yelp Elite status? (Logistic regression, random
   forest and gradient boosting.)

## Results

Numbers below are from the saved outputs in the notebooks.

### Task 1: business attributes (201 held-out businesses)

| Metric | Model | Majority-class baseline |
| --- | --- | --- |
| Hamming loss (lower is better) | **0.199** | 0.271 |

The baseline predicts each attribute's most common value; its loss is computed from the class
supports in the notebook's classification reports.

Per-attribute accuracy varies widely. Text carries a clear signal for some attributes and almost
none for others:

| Attribute | Accuracy | Note |
| --- | --- | --- |
| RestaurantsTakeOut | 0.96 | F1 0.98 on the positive class, 0.74 on the negative class |
| RestaurantsGoodForGroups | 0.92 | F1 0.95 / 0.75 |
| HappyHour | 0.89 | F1 0.67 on "has happy hour" |
| RestaurantsReservations | 0.81 | Balanced classes, F1 0.80 / 0.82 |
| OutdoorSeating | 0.74 | Balanced classes, F1 0.70 / 0.77 |
| GoodForKids | 0.81 | F1 0.42 on "not good for kids" |
| HasTV | 0.73 | |
| Caters | 0.69 | |
| RestaurantsTableService | 0.63 | |
| RestaurantsDelivery | 0.62 | |
| BusinessAcceptsCreditCards, BikeParking, DogsAllowed, WheelchairAccessible, BusinessAcceptsBitcoin | 0.62 to 1.00 | The model predicts the majority class almost every time, so accuracy equals the base rate |

### Task 2: Elite status (55,978 users, 11,196 held out, 7.9% Elite)

| Model | ROC AUC | Accuracy | Elite precision | Elite recall |
| --- | --- | --- | --- | --- |
| Gradient boosting | **0.901** | 0.931 | 0.66 | 0.26 |
| Random forest | 0.876 | 0.931 | 0.70 | 0.22 |
| Logistic regression (class-balanced) | 0.793 | 0.720 | 0.18 | 0.71 |

- Only 7.9% of test users are Elite, so always guessing "not Elite" already scores 92.1%
  accuracy. AUC and Elite recall are the useful measures here. Lowering the gradient boosting
  threshold to 0.20 raises Elite recall to 0.57 at precision 0.42 (F1 0.49).
- Feature ablation with gradient boosting: AUC 0.895 with neither added feature, 0.900 with
  PageRank, 0.899 with sentiment, and 0.901 with both. Most of the signal is in engagement and
  review features.
- Most important features in the final model: average star rating (0.39), "cool" votes per review
  (0.22) and PageRank score (0.15). Review sentiment contributed little (0.02).

The written report (`reports/Report.docx`) quotes some figures from a different run: Hamming loss
0.1934, 95% final accuracy and a 7.7% AUC gain from PageRank. The notebook outputs above are what
this code produced as saved.

### Caveats

- PageRank is computed on a graph of 1,000 sampled users (half Elite, half not; no random seed).
  Every other user gets a default score, and because Elite users are oversampled, having a
  non-default score is itself correlated with the label. The PageRank contribution should be read
  with that in mind.
- Features come from one row per user (the first review in the joined table), so
  `avg_review_length` is the length of that review, not an average.

## Method

**Data.** The team loaded the full Yelp dataset into Snowflake and joined businesses, reviews and
users with SQL, keeping New Jersey businesses with more than 50 reviews and more than 3
attributes. The result, `FinalDataWithUsers.csv` (123,487 rows, 39 columns), is what both
notebooks read. Neither the CSV nor the SQL is in this repo.

**Task 1** (`notebooks/Task_1.ipynb`). Parse each business's attribute JSON, keep the 15 most
common boolean attributes, and join all of a business's reviews into one document. Vectorize with
TF-IDF (5,000 features, English stop words removed, `min_df=5`), split 80/20, and train a Keras
network (Dense 128, Dropout 0.3, Dense 64, Dropout 0.2, 15 sigmoid outputs) with binary
cross-entropy and Adam for 10 epochs. Evaluate with Hamming loss and per-attribute
classification reports.

**Task 2** (`notebooks/Task_2.ipynb`). Clean review text with NLTK and score sentiment with
TextBlob. Build a directed NetworkX graph with user-to-business edges weighted by useful, funny
and cool votes and user-to-user friend edges weighted by fan count, then run PageRank. Engineer
per-user features (average stars, votes per review, review length, days on Yelp, average
sentiment, PageRank), split 80/20 stratified, and compare three scikit-learn pipelines by AUC,
followed by a feature ablation and a threshold sweep.

## Run it

Needs Python 3.10+ with a TensorFlow build for your platform.

```bash
git clone https://github.com/grffn9/yelp-data-challenge.git
cd yelp-data-challenge
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
jupyter lab
```

Put the joined table at `data/raw/FinalDataWithUsers.csv` (git-ignored), then run either notebook
from the `notebooks/` folder. Task 2 downloads the NLTK data it needs on first run. Because the
SQL that built the CSV is not included, reproducing it means rebuilding the join from the Yelp
Open Dataset as described above.

## Layout

```text
notebooks/   Task_1.ipynb (business attributes), Task_2.ipynb (Elite status)
reports/     Report.docx and Presentation.pptx
data/        raw/ (git-ignored; place FinalDataWithUsers.csv here)
```

## Team

Group 1 project for DS3010 by Elizabeth Mastrangelo, Maria Anastasia Masouti, Emma Paradis and
Griffin Munhall. From the report's contributions list:

- Elizabeth Mastrangelo: data preprocessing, presentation, Task 1 visualizations, model edits
- Maria Anastasia Masouti: sentiment analysis, presentation, Task 1 and 2 visualizations
- Emma Paradis: data engineering, PageRank, model tuning
- Griffin Munhall: multi-label classification, model evaluation for Tasks 1 and 2
