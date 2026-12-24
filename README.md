# Natural Language Processing with Disaster Tweets

Classifying tweets as real disasters or not ([Kaggle competition](https://www.kaggle.com/competitions/nlp-getting-started)).
This course deep-learning project compares two models on one leakage-controlled split:

- **BiLSTM + GloVe**: a bidirectional LSTM over frozen GloVe Twitter 200d embeddings.
- **BERTweet**: `vinai/bertweet-base` fine-tuned end to end.

## Results

Test split (1,066 tweets), mean ± std over 3 seeds.

| Metric | BiLSTM + GloVe | BERTweet |
|---|---|---|
| F1 | 0.7725 ± 0.0064 | **0.8237 ± 0.0009** |
| Precision | 0.7947 | **0.8263** |
| Recall | 0.7516 | **0.8211** |
| Accuracy | 0.8027 | **0.8433** |
| PR-AUC | 0.8739 | **0.9119** |
| ROC-AUC | 0.8728 | **0.9046** |

- **BERTweet wins.** A paired bootstrap (1,000 resamples) gives an F1 difference of +0.051 (95% CI 0.027 to 0.074), so the gap is unlikely to be chance. It is better in every slice examined.
- **Cost.** BERTweet has about 362 times more trainable parameters (134.3M vs 0.37M) and takes about 12 times longer to train.
- **Class weighting** (`pos_weight` = 1.58, BiLSTM only) raised recall (0.752 to 0.771) but lowered precision, and F1 did not improve (0.772 to 0.771). It did not meet the adoption rule set in advance, so the main comparison uses the plain BiLSTM.

### Training and validation

Validation split (1,105 tweets) was used for tuning and early stopping; the test split was not. Mean ± std over 3 seeds.

| | BiLSTM + GloVe | BERTweet |
|---|---|---|
| Validation F1 | 0.8254 ± 0.0046 | **0.8709 ± 0.0033** |
| Validation F1 per seed (42 / 1 / 2) | 0.8206 / 0.8260 / 0.8297 | 0.8673 / 0.8717 / 0.8736 |
| Best epoch per seed | 4 / 8 / 5 | 2 / 2 / 3 |
| Chosen settings | lr 3e-4, hidden 128, dropout 0.5 | lr 2e-5, dropout 0.1 |
| Tuning trials | 4 (val F1 0.8206 to 0.8267) | 3 learning rates (val F1 0.8580 to 0.8673) |
| Training time per seed | 17.9 ± 3.2 s | 218.6 ± 1.6 s (T4) |
| Trainable parameters | 370,817 | 134,310,145 |

Validation to test drop: about 0.053 F1 for the BiLSTM and 0.047 for BERTweet.

Learning curves at the best epoch (seed 42, loss on training vs validation):

| | Train loss | Validation loss |
|---|---|---|
| BiLSTM (epoch 4) | 0.427 | 0.380 |
| BERTweet (epoch 2) | 0.366 | 0.327 |

Both models were stopped on validation F1 because training loss keeps falling after the validation score stops improving (BERTweet reaches 0.236 train loss by epoch 4 while validation loss rises).

### Confusion matrices

Average over the 3 seeds, threshold 0.5.

<img src="Results/comparison/fig_confusion.png" alt="Confusion matrices for BiLSTM and BERTweet" width="450">

### Paired bootstrap of the F1 difference

Distribution of BERTweet F1 minus BiLSTM F1 over 1,000 resamples of the test set.

<img src="Results/comparison/fig_bootstrap_f1.png" alt="Bootstrap distribution of the F1 difference" width="380">

### Optional: class-weighted loss (`pos_weight`)

The BiLSTM can be trained with a class-weighted loss to push recall up. It is an option, not the default: the training set is 38.7% disaster, so `pos_weight` = (1 − 0.387) / 0.387 = 1.58 makes a missed disaster count 1.58 times as much as a false alarm. It affects the training loss only.

- **Enable it** in `Notebooks/02_BiLSTM_GloVe.ipynb` by passing `pos_weight=1.58` to `train_model` (the comparison is in the class-weighting step, and step 10b scores the weighted model on the test split separately). The default is `pos_weight=None`.
- **Adoption rule, fixed before running:** use weighting only if mean validation F1 rises by at least 0.005.
- **Outcome:** validation F1 rose by only 0.0007 (0.8254 to 0.8261), so the rule was not met and the main results use the plain BiLSTM. Predictions of the weighted model are in `Results/results_bilstm_weighted/`.

| 3 seeds | Val F1 | Val precision | Val recall | Test F1 | Test precision | Test recall | Test accuracy | Test PR-AUC |
|---|---|---|---|---|---|---|---|---|
| BiLSTM (plain) | 0.8254 | 0.8332 | 0.8178 | 0.7725 | 0.7947 | 0.7516 | 0.8027 | 0.8739 |
| BiLSTM + `pos_weight` 1.58 | 0.8261 | 0.8171 | 0.8357 | 0.7706 | 0.7709 | 0.7705 | 0.7955 | 0.8803 |

Weighting moved the operating point toward recall (+0.019 on test) at the cost of precision (−0.024), without improving F1. It also does not close the gap to BERTweet: the best weighted seed's recall (0.783) is below BERTweet's lowest (0.817). Only the BiLSTM was weighted.

Details, tables and discussion are in [Docs/DL_Report_final.pdf](Docs/DL_Report_final.pdf).

## Repository layout

| Path | Contents |
|---|---|
| `Notebooks/01_shared_preprocessing.ipynb` | Data audit, near-duplicate grouping, train/validation/test split |
| `Notebooks/02_BiLSTM_GloVe.ipynb` | BiLSTM + GloVe: tuning, 3 seeds, class-weighted variant |
| `Notebooks/03_BERTweet.ipynb` | BERTweet fine-tuning, learning-rate grid, 3 seeds |
| `Notebooks/04_Model_Comparison.ipynb` | Metrics, bootstrap, confusion matrices, slices, cost profile, class weighting |
| `Shared Preprocessed Data/` | The split files used by every notebook |
| `Results/` | Saved test predictions and metrics: `results_bilstm_dedup/`, `results_bilstm_weighted/`, `BERTweet/` |
| `Docs/` | `plan.md` (project plan) and the final report |

## Method in brief

- **Split.** 70/15/15 with `StratifiedGroupKFold` (seed 42). Tweets with a char n-gram TF-IDF cosine of at least 0.8 are put in one group so near-duplicates never straddle splits. Groups with conflicting labels are dropped, leaving 7,043 of 7,613 tweets (4,872 train / 1,105 validation / 1,066 test).
- **BiLSTM training set.** One tweet per near-duplicate group (4,333 tweets), which shifts the disaster rate from 0.423 to 0.387.
- **BiLSTM.** One BiLSTM layer (128 units per direction), masked max+mean pooling, Dense(64), dropout. Adam, early stopping on validation F1. Seeds 42, 1, 2.
- **BERTweet.** CLS token, dropout 0.1, linear head. AdamW with warmup, 4 epochs, learning rate 2e-5 chosen from {2e-5, 3e-5, 5e-5}, max length 64.
- **Evaluation.** Fixed threshold 0.5, same test tweets in the same order for both models, 3 seeds each.

## Running it

The notebooks are written for Google Colab with data on Google Drive at `MyDrive/Disaster_tweets` (`train.csv`, `test.csv`, and a `processed/` folder). Run them in order:

1. `01` writes the split files (copies are in `Shared Preprocessed Data/`).
2. `02` needs the GloVe Twitter 200d vectors in the same Drive folder.
3. `03` needs a GPU and downloads `vinai/bertweet-base` from Hugging Face.
4. `04` only reads the saved predictions in `Results/`, so it runs without retraining. It uses a GPU for the cost-profile section and clones this repository if it cannot find `Results/`.

