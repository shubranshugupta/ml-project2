# PCA, K-Means and Gaussian Mixture Models

Notebook: [`notebooks/14_pca_and_clustering.ipynb`](../notebooks/14_pca_and_clustering.ipynb)

## What it does

The project statement asks us to try dimensionality reduction and unsupervised techniques "where meaningful", and to explain why a method is or is not applicable.

**Unsupervised** means the method looks only at the input features and never sees the target `charges`.

The notebook tests three techniques as helpers for the regression task:

| Technique | What it does | How we test it |
|---|---|---|
| **PCA** | Replaces the features with fewer new ones (components) | Linear regression on the components |
| **K-Means** | Groups similar people into clusters | Adds each row's distance to every cluster centre as extra features |
| **GMM** | Groups people with probabilities | Adds each row's cluster probabilities as extra features |

## What we found

**None of the three helps on this dataset.** All numbers are outputs of the notebook. The baseline is linear regression on the basic features.

| Method | R² | RMSE |
|---|---|---|
| Baseline: linear regression, basic features | 0.722 | 6,297 |
| PCA, 6 of 8 components (94.5% of the variance) | 0.109 | 11,322 |
| PCA, 7 of 8 components | 0.721 | 6,310 |
| K-Means distances (best: 2 clusters) | 0.722 | 6,298 |
| GMM probabilities (best: 6 clusters) | 0.724 | 6,275 |
| For comparison: linear regression with our hand-made features | 0.849 | 4,602 |

The spread of RMSE between folds is about 600 dollars, so a change of 22 dollars means nothing.

### PCA

- The first three components hold 28%, 25% and 23% of the variance. No small set dominates, because the features are almost uncorrelated.
- The smoker column sits almost alone in component 7, which holds only 4% of the variance.
- **With 6 components, R² is 0.109. Adding component 7 lifts it to 0.721.** Six components hold 94.5% of the variance and almost none of the predictive power.
- With all 8 components the score equals plain linear regression. Keeping every component only rotates the data.
- On the 12 features with our new ones, 10 components are needed to get close to the score without PCA.

**Why:** PCA ranks directions by how spread out the data is, not by how useful they are for predicting `charges`. Smoking is the best predictor, but a 0/1 column where one person in five has a 1 has little spread. So PCA puts it nearly last.

### K-Means

- There is no elbow in the inertia curve, and the silhouette scores are low (0.16 to 0.22). The data has no natural, separate groups.
- With 4 clusters, the groups are formed by age and BMI. Every cluster has about the same share of smokers (18% to 23%).
- The cluster features do not improve the regression (RMSE 6,298 to 6,329).

**Why:** K-Means groups rows by distance, and distance is dominated by the features with the most spread. The groups that matter for cost are defined by smoking, which K-Means cannot see without the target.

### GMM

- The cluster probabilities change RMSE by 22 dollars at best.

**Why:** the same reason as K-Means. More flexible cluster shapes do not help when the important structure is not in the inputs.

### The shared lesson

All three techniques look only at the inputs. In this data, the structure that drives cost (smoking, and smoking with a high BMI) is visible only when you look at `charges`.

The EDA did look at `charges`, found the three cost groups, and led to the features `smoker_bmi` and `smoker_bmi_30_or_more`. Those raised R² from 0.722 to 0.849. Supervised feature engineering did the job that unsupervised methods could not.

**Variance is not the same as usefulness.** A feature can vary little and still be the best predictor.

## When these methods would be useful

This is worth saying in the viva: the methods are not bad, they do not fit this data.

- **PCA** helps with many features that are strongly correlated, such as hundreds of sensor readings. We have 8 nearly independent ones.
- **Clustering** helps when the rows fall into clear natural groups in feature space, such as customer segments. Ours form one continuous cloud.

## Why it is done this way

### Tested on the basic features

- **Why:** the question is whether these techniques can discover useful structure by themselves. Giving them our hand-made features would hide the answer.
- PCA is also tested on the 12 features with the new ones, to show the conclusion holds there too.

### Everything is fitted inside the folds

- **Why:** PCA and clustering learn from the data (component directions, cluster centres). If they were fitted on all the training rows first, each fold's validation part would have influenced them. That is a leak.
- **PCA** is placed inside a scikit-learn `Pipeline`, which handles this automatically.
- **K-Means and GMM** are done in a hand-written loop over the folds (`score_with_clusters`).

### A hand-written loop for the clusters

- **Why:** GMM has no `transform` method, so it cannot be dropped into a `Pipeline` to add features. The alternative was to write a custom transformer class. A plain loop is easier to read and explain.

### Distances for K-Means, probabilities for GMM

- **Why distances:** the distance to every centre says more than a single cluster label. It tells the model how close a person is to each group.
- **Why probabilities:** soft membership is the thing that separates a GMM from K-Means, so it is what we test.

### `charges` appears in the cluster description

In section 3.2 the mean charge of each cluster is shown. This only *describes* the clusters after they were made. `charges` was not used to make them.

### Which results are saved

One result per technique goes to the `results` folder, marked `"kind": "supporting"`:

- PCA with 7 components, the smallest number that keeps the smoker information.
- K-Means and GMM with the number of clusters that gave the lowest RMSE.

### The `OMP_NUM_THREADS` line

On Windows, K-Means prints a long harmless warning about threads. Setting this before the imports stops it. It does not change any result.

## How it works

| Section | Steps |
|---|---|
| 1 | Loads `train.csv` and preprocesses it with the basic pipeline. |
| 2.1 | Fits PCA, shows the variance of each component and the loadings. |
| 2.2 | Linear regression on 1 to 8 components, with cross-validation. |
| 2.3 | The same on the 12 features with the new ones. |
| 2.4 | Scatter plot of the first two components, coloured by smoker and by charges. |
| 3.1 | K-Means with 2 to 8 clusters: inertia and silhouette score. |
| 3.2 | Describes the 4 clusters. |
| 3.3 | Cross-validation with K-Means distances as extra features. |
| 4 | Cross-validation with GMM probabilities as extra features. |
| 5 to 7 | Verdict, saved results, learnings. |

## How to run it

1. Run `02_eda.ipynb` first, so that `data/train.csv` exists.
2. Open `notebooks/14_pca_and_clustering.ipynb` in VS Code.
3. Select the `idk_ml` conda environment as the kernel.
4. Choose **Run All**. It takes under a minute.
