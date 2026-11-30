# Movie Recommendation with NADE (Deep Learning Project)

A collaborative-filtering recommender built with a Neural Autoregressive Density Estimator (NADE) in Keras and TensorFlow, trained on the MovieLens 1M ratings (`ratings.dat`, 6040 users, ratings 1 to 5).

## Notebooks

| Notebook | Purpose |
|---|---|
| `data_prep.ipynb` | Reads `ratings.dat` with PySpark and builds the user-item rating matrix |
| `indexes.ipynb` | Builds user and item index mappings (JSON) |
| `data_gen.ipynb` | `DataSet` batch generator (Keras `Callback`) that feeds users' ratings to the model |
| `nade.ipynb` | Custom Keras `NADE` layer |
| `test_module.ipynb` | Model definition, training and evaluation (rating prediction layer with a cumulative softmax over the 5 rating levels) |

## Data

`ratings.dat` is not included. Download MovieLens 1M from [GroupLens](https://grouplens.org/datasets/movielens/1m/); each line is `UserID::MovieID::Rating::Timestamp`.

## Setup

```bash
pip install tensorflow keras pyspark numpy scikit-learn nbimporter jupyter
```

Notebooks import each other through `nbimporter`, and some paths are hardcoded to the author's machine. Update them before running.
