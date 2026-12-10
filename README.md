# Spotify Track Genre Classification

[GitHub repository](https://github.com/surabhibage/cs-171-final-project)

Music streaming platforms rely on genre labels to organize large catalogs and recommend songs, but labeling millions of tracks by hand takes time. We explored whether audio features alone can predict a track’s genre, without using track titles, artist names, or album information.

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

The script downloads the [Spotify Tracks Dataset](https://huggingface.co/datasets/maharshipandya/spotify-tracks-dataset) from Hugging Face, maps detailed genre labels to broader groups, drops missing rows and duplicate track IDs, and excludes the kids and world groups. It writes stratified 80% training, 10% validation, and 10% test splits to `data/train.csv`, `data/validation.csv`, and `data/test.csv`.

Open the notebooks in an editor that supports Jupyter, select the `.venv` kernel, and run the cells from top to bottom.

## Repository structure

| Path | Contents |
| --- | --- |
| [`preprocessing_&_eda/`](preprocessing_%26_eda/) | Dataset download and cleaning script, stratified split generation, and exploratory analysis notebook. |
| `data/` | Raw Spotify CSV and generated training, validation, and test CSVs. The preprocessing script creates this directory locally. |
| [`models/`](models/) | Training notebooks for the four classifiers, the random forest feature comparison, and ten-fold cross-validation. |
| [`models/analysis/`](models/analysis/) | Held-out test evaluation notebook and notes on metrics, tuning, class imbalance, loss, and runtimes. |
| [`models/saved_models/`](models/saved_models/) | Saved model weights and preprocessing artifacts used by the evaluation notebook. |
| [`requirements.txt`](requirements.txt) | Python dependencies for preprocessing, model training, and running the notebooks. |

## Notebooks

| Notebook | Purpose |
| --- | --- |
| [Exploratory data analysis](preprocessing_%26_eda/eda.ipynb) | Explore the track data and audio features. |
| [Logistic regression](models/logistic-regression.ipynb) | Compare a scaled baseline with expanded features and regularization settings. |
| [Random forest](models/random_forest.ipynb) | Train a tree ensemble and explore class weighting and hyperparameters. |
| [Random forest feature comparison](models/random_forest_feature_comparison.ipynb) | Compare ten baseline audio features with an expanded set that adds key, mode, and time signature. |
| [Multilayer perceptron](models/mlp.ipynb) | Compare neural network architectures, class weights, and feature sets. |
| [Recurrent neural network](models/rnn.ipynb) | Train a recurrent network over the ordered audio features for each track. |
| [One-vs-rest cross-validation](models/one_vs_rest_cross_validation.ipynb) | Evaluate the four classifiers on ten shared folds across nine genres. |

## Evaluation

The model notebooks use the shared fixed split. The validation set supports choices such as hyperparameters and training checkpoints. The test set is reserved for final evaluation. Macro F1 gives each genre equal weight, which helps when genres have different numbers of tracks.

## Saved models

The training notebooks use scikit-learn and PyTorch to fit models on the prepared CSVs. The [model evaluation notebook](models/analysis/model_evaluation.ipynb) loads project-trained logistic regression, MLP, and RNN artifacts from `models/saved_models/` and scores them on the test split. The evaluation notebook trains the 400-tree random forest from the training CSV using the ten core features and displays all confusion matrices inline. You can also export a fitted model from the [random forest training notebook](models/random_forest.ipynb). Git ignores that optional export because of its size.
