# Spotify Track Genre Classification

This CS 171 project predicts a Spotify track's genre group from audio features such as danceability, energy, acousticness, and tempo. It compares four multiclass classifiers across ten genre groups.

## Run the project locally

From the repository root, create a Python environment and install the dependencies.

```sh
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

Download and prepare the data.

```sh
python "preprocessing_&_eda/preprocessing.py"
```

The script downloads the Spotify Tracks Dataset from Hugging Face, maps detailed genre labels to broader groups, drops missing rows and duplicate track IDs, and excludes the kids group. It writes stratified 80% training, 10% validation, and 10% test splits to `data/train.csv`, `data/validation.csv`, and `data/test.csv`.

Open the notebooks in an editor that supports Jupyter, select the `.venv` kernel, and run the cells from top to bottom.

## Notebooks

| Notebook | Purpose |
| --- | --- |
| [Exploratory data analysis](preprocessing_%26_eda/eda.ipynb) | Explore the track data and audio features. |
| [Logistic regression](models/logistic-regression.ipynb) | Compare a scaled baseline with expanded features and regularization settings. |
| [Random forest](models/random_forest.ipynb) | Train a tree ensemble and explore class weighting and hyperparameters. |
| [Random forest feature comparison](models/random_forest_feature_comparison.ipynb) | Compare ten baseline audio features with an expanded set that adds key, mode, and time signature. |
| [Multilayer perceptron](models/mlp.ipynb) | Compare neural network architectures, class weights, and feature sets. |
| [Recurrent neural network](models/rnn.ipynb) | Train a recurrent network over the ordered audio features for each track. |

## Evaluation

The model notebooks use the shared fixed split. The validation set supports choices such as hyperparameters and training checkpoints. The test set is reserved for final evaluation. Macro F1 gives each genre equal weight, which helps when genres have different numbers of tracks.

The [cross-validation notebook](https://github.com/surabhibage/cs-171-final-project/blob/one-vs-rest-cross-validation/models/one_vs_rest_cross_validation.ipynb) is on the `one-vs-rest-cross-validation` branch. It combines the three CSVs into a single pool and rotates ten shared folds through training, validation, and test roles. For each model and test fold, it treats each genre as positive in turn and computes average precision from that genre's predicted probability. The notebook reports the mean and standard deviation across folds for each genre.

## Saved models

The notebooks train models from the prepared CSVs using scikit-learn and PyTorch. The `surabhi` branch includes a serialized random forest at `models/saved_models/random_forest.joblib`. Running the notebooks does not require this file or an external pretrained model. The MLP restores its best checkpoint from memory during training.
