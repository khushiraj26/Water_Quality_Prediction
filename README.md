# Water Quality Prediction and Analysis

<a id="section1"></a>

## 1. Project Title and Overview

**A Machine Learning Approach to Water Potability Classification**

This project explores whether a water sample is labelled potable or non potable using nine measured water quality attributes. It applies exploratory data analysis, leakage aware preprocessing and three supervised classification algorithms to a structured dataset containing 3,276 observations.

The notebook compares Logistic Regression, Decision Tree and Random Forest models on the same stratified holdout set. Model selection prioritizes the F1 score of the potable class with potable recall and precision used as tie breakers. The selected pipeline is saved with Joblib so that preprocessing and prediction can be reused consistently.

**Important scope:** This is an educational and analytical screening project. A model prediction is not a drinking water safety certification and must not replace laboratory testing or applicable regulatory standards.

## 2. Table of Contents

1. [Project Title and Overview](#section1)
2. [Problem Statement](#section2)
3. [Project Objectives](#section3)
4. [Dataset Description](#section4)
5. [Technology Stack](#section5)
6. [Exploratory Data Analysis](#section6)
7. [Data Preprocessing and Feature Engineering](#section7)
8. [Machine Learning Methodology](#section8)
9. [Model Performance and Evaluation](#section9)
10. [Key Findings and Insights](#section10)
11. [Project Architecture and Directory Structure](#section11)
12. [Installation and Execution](#section12)
13. [Reproducibility](#section13)
14. [Limitations](#section14)
15. [Future Improvements](#section15)
16. [Conclusion](#section16)
17. [References and Acknowledgements](#section17)

## 3. Problem Statement

Water quality is a public health concern because the physical and chemical characteristics of water influence its suitability for consumption. Assessing a sample involves examining multiple measurements rather than relying on a single attribute. Manual or laboratory assessment remains essential but structured historical measurements can also be analyzed to identify patterns associated with previously assigned potability labels.

This project frames water potability assessment as a supervised binary classification problem. Given nine numerical measurements, the models learn patterns associated with the dataset target:

1. `0` represents a non potable sample.
2. `1` represents a potable sample.

The analytical challenge is not simply to maximize overall accuracy. The target classes are unevenly represented and incorrectly classifying a non potable sample as potable may create a serious safety concern. For that reason, the evaluation emphasizes precision, recall and F1 score for the potable class alongside accuracy.

## 4. Project Objectives

1. Inspect the dataset structure, data types, summary statistics and target distribution.
2. Quantify missing observations and check for exact duplicate records.
3. Explore measurement distributions, potential outliers and pairwise correlations.
4. Prepare model inputs using median imputation fitted only on training data.
5. Compare a linear classifier with two tree based classifiers.
6. Evaluate each model on the same stratified test set.
7. Select a model using potable class F1 score with recall and precision as tie breakers.
8. Examine tree based feature importance without interpreting it as causation.
9. Save and reload the complete fitted pipeline for repeatable predictions.

## 5. Dataset Description

### 5.1 Dataset overview

The notebook reads a CSV file named `water_potability.csv` through the Google Colab upload interface.

<table>
<thead><tr><th>Property</th><th>Value</th></tr></thead>
<tbody>
<tr><td>Observations</td><td>3,276</td></tr>
<tr><td>Columns</td><td>10</td></tr>
<tr><td>Predictor features</td><td>9</td></tr>
<tr><td>Target</td><td><code>Potability</code></td></tr>
<tr><td>Data format</td><td>Structured numerical CSV</td></tr>
<tr><td>Exact duplicate rows</td><td>0 found in the inspected dataset</td></tr>
<tr><td>Non potable samples</td><td>1,998</td></tr>
<tr><td>Potable samples</td><td>1,278</td></tr>
</tbody>
</table>


### 5.2 Feature dictionary

<table>
<thead><tr><th>Feature</th><th>Meaning</th><th>Notebook data type</th></tr></thead>
<tbody>
<tr><td><code>ph</code></td><td>Acidity or alkalinity measurement</td><td>Float</td></tr>
<tr><td><code>Hardness</code></td><td>Mineral content, mainly calcium and magnesium</td><td>Float</td></tr>
<tr><td><code>Solids</code></td><td>Total dissolved solids</td><td>Float</td></tr>
<tr><td><code>Chloramines</code></td><td>Chloramine concentration</td><td>Float</td></tr>
<tr><td><code>Sulfate</code></td><td>Sulfate concentration</td><td>Float</td></tr>
<tr><td><code>Conductivity</code></td><td>Electrical conductivity</td><td>Float</td></tr>
<tr><td><code>Organic_carbon</code></td><td>Organic carbon measurement</td><td>Float</td></tr>
<tr><td><code>Trihalomethanes</code></td><td>Trihalomethanes concentration</td><td>Float</td></tr>
<tr><td><code>Turbidity</code></td><td>Water cloudiness measurement</td><td>Float</td></tr>
<tr><td><code>Potability</code></td><td>Target label: 0 non potable, 1 potable</td><td>Integer</td></tr>
</tbody>
</table>

### 5.3 Missing data and class distribution

The inspected dataset contains missing values in three predictor columns.

<table>
<thead><tr><th>Column</th><th>Missing observations</th><th>Approximate share</th></tr></thead>
<tbody>
<tr><td><code>ph</code></td><td>491</td><td>14.99%</td></tr>
<tr><td><code>Sulfate</code></td><td>781</td><td>23.84%</td></tr>
<tr><td><code>Trihalomethanes</code></td><td>162</td><td>4.95%</td></tr>
</tbody>
</table>

The target distribution is imbalanced: 1,998 observations belong to class 0 and 1,278 belong to class 1. This imbalance motivates stratified splitting and the use of class weights during model fitting.

### 5.4 Dataset assumptions and constraints

1. The target labels are treated as the reference classification supplied by the dataset.
2. The nine predictor columns are treated as numerical measurements.
3. Missing predictor values are imputed from training data rather than removed.
4. The dataset is assumed to be suitable for demonstrating a classification workflow, not for certifying real world drinking water safety.
5. The notebook does not document the dataset collection protocol, geographic coverage, measurement dates or label validation process.

## 6. Technology Stack

<table>
<thead><tr><th>Technology</th><th>Role in this project</th></tr></thead>
<tbody>
<tr><td>Python</td><td>Core language for data processing, analysis and model development</td></tr>
<tr><td>Google Colab</td><td>Notebook execution environment and CSV upload interface</td></tr>
<tr><td>Jupyter Notebook</td><td>Interactive notebook format used to organize code, outputs and explanations</td></tr>
<tr><td>Pandas</td><td>CSV loading, tabular manipulation, missing value inspection and descriptive statistics</td></tr>
<tr><td>NumPy</td><td>Numerical operations and reproducibility checks</td></tr>
<tr><td>Matplotlib</td><td>Plot creation and figure export</td></tr>
<tr><td>Seaborn</td><td>Statistical plots, box plots and correlation heatmap</td></tr>
<tr><td>Scikit Learn</td><td>Preprocessing pipelines, train and test splitting, classifiers and evaluation metrics</td></tr>
<tr><td>Joblib</td><td>Persistence and reloading of the selected fitted pipeline</td></tr>
</tbody>
</table>

## 7. Exploratory Data Analysis

The notebook performs exploratory analysis before model fitting. The purpose is to understand data quality, feature ranges and the target distribution.

### 7.1 Dataset inspection

The initial inspection reports the dataset shape, previews sample records, checks column types, counts missing values, checks exact duplicates and calculates descriptive statistics. The supplied file contains 3,276 rows and 10 columns. No exact duplicate rows were found.

### 7.2 Target distribution

The class count plot shows 1,998 non potable observations and 1,278 potable observations. The class proportions are therefore not equal. Accuracy alone could hide weak detection of the less represented potable class.

### 7.3 Feature distributions

Histograms are generated for all nine numerical predictors. Their ranges and distribution shapes differ, which supports scaling the inputs to Logistic Regression. Tree based models are not scaled because their split decisions do not depend on comparable feature magnitudes in the same way.

### 7.4 Outlier investigation

Box plots are used to inspect the numerical columns. The notebook applies the interquartile range rule as a descriptive flag. Flagged values are retained because an unusual measurement is not automatically an invalid measurement. No automatic outlier removal or clipping is performed.

### 7.5 Correlation analysis

A correlation heatmap is generated for the numerical columns and target. Correlation describes pairwise linear association. It does not establish causality and a weak individual correlation does not rule out useful multivariable patterns.

### 7.6 Measurements by target class

The notebook compares pH, Sulfate and Trihalomethanes across the two potability labels. The plotted class distributions overlap, so none of these individual measurements perfectly separates the target classes in the inspected data.

### 7.7 Generated visualizations

The notebook saves the following figures under the `visualizations` directory when the relevant cells are executed:

1. `class_distribution.png`
2. `correlation_heatmap.png`
3. `model_comparison.png`
4. `feature_importance.png`

Histograms, box plots, selected feature comparisons and confusion matrix plots are displayed in the notebook. The supplied code does not save each of those plots as a separate image file.

## 8. Data Preprocessing and Feature Engineering

The preprocessing workflow is deliberately placed inside Scikit Learn pipelines so that imputation and scaling are fitted using training data only.

### 8.1 Duplicate handling

The notebook calls `drop_duplicates` before separating predictors and target. The initial inspection found no exact duplicate records, so this step does not reduce the observed row count.

### 8.2 Feature and target separation

The `Potability` column is assigned as the target variable `y`. The remaining nine columns form the predictor matrix `X`.

### 8.3 Train and test split

The data is split into 80 percent training observations and 20 percent test observations. The split uses stratification on the target and `random_state=42`.

The resulting held out test set contains 656 observations. The test set is kept separate from model fitting and preprocessing.

### 8.4 Missing value imputation

`SimpleImputer(strategy="median")` is used for numerical predictors. Median imputation is less sensitive to extreme values than mean imputation. Since the imputer is part of each model pipeline, its statistics are learned from the training partition and then applied to the test partition.

### 8.5 Feature scaling

`StandardScaler` is included only in the Logistic Regression pipeline. This places features on comparable scales and supports the optimization of a scale sensitive linear model. Decision Tree and Random Forest pipelines use median imputation without feature scaling.

### 8.6 Class imbalance

Each classifier is configured with `class_weight="balanced"`. This adjusts the training penalty according to class frequency. It does not change the test set distribution or guarantee improved minority class performance.

### 8.7 Outlier treatment

The interquartile range rule is used to flag potential outliers for inspection. Flagged observations are retained. No feature selection or additional feature engineering transformation is implemented in the supplied notebook.

## 9. Machine Learning Methodology

All three classifiers use the same stratified training and test partitions. Each fitted estimator is evaluated on the same held out test observations.

### 9.1 Logistic Regression

Logistic Regression is used as a linear classification baseline. It estimates class probabilities from a weighted combination of input features. The pipeline includes median imputation, standard scaling and a Logistic Regression classifier.

Configured parameters include balanced class weights, `max_iter=2000` and `random_state=42`.

### 9.2 Decision Tree

The Decision Tree classifier learns a sequence of feature based splits. It can represent nonlinear decision boundaries and interactions without requiring feature scaling.

The implementation uses balanced class weights, `min_samples_leaf=5` and `random_state=42`.

### 9.3 Random Forest

Random Forest combines predictions from an ensemble of decision trees. It can model nonlinear relationships and reduce dependence on a single tree structure.

The implementation uses 300 estimators, balanced class weights, `min_samples_leaf=2`, `random_state=42` and `n_jobs` configured to use all available cores.

### 9.4 Model selection

The notebook ranks models by potable class F1 score. Potable class recall and precision are used as tie breakers. This selection rule makes the evaluation more sensitive to the model's ability to identify potable samples while retaining attention to false positive predictions.

### 9.5 Tuning and validation

The supplied notebook does not implement a hyperparameter search or cross validation. The reported results come from one stratified 80:20 holdout split. The selected model should therefore be treated as the best among the three tested configurations on this particular split, not as a universally optimal model.

## 10. Model Performance and Evaluation

The following values are taken from the classification reports printed by the supplied notebook. The reports display scores rounded to two decimal places.

### 10.1 Test set comparison

<table>
<thead><tr><th>Model</th><th>Accuracy</th><th>Potable precision</th><th>Potable recall</th><th>Potable F1</th></tr></thead>
<tbody>
<tr><td>Logistic Regression</td><td>0.52</td><td>0.41</td><td>0.53</td><td>0.47</td></tr>
<tr><td>Decision Tree</td><td>0.60</td><td>0.48</td><td>0.52</td><td>0.50</td></tr>
<tr><td>Random Forest</td><td>0.66</td><td>0.63</td><td>0.34</td><td>0.44</td></tr>
</tbody>
</table>

### 10.2 Interpretation

1. **Logistic Regression** identifies approximately 53 percent of the potable test samples, but its potable precision is 0.41. A substantial share of samples predicted as potable are therefore not potable according to the test labels.
2. **Decision Tree** achieves the highest potable class F1 score at approximately 0.50. Its potable recall is 0.52 and its potable precision is 0.48. It provides the strongest balance of these two metrics among the tested configurations.
3. **Random Forest** achieves the highest accuracy at 0.66 and potable precision at 0.63. However, its potable recall is 0.34, meaning it identifies a smaller share of the actual potable samples.
4. Accuracy alone would select Random Forest while the stated potable class F1 selection rule selects Decision Tree. This illustrates why metric selection should reflect the project's evaluation objective.

### 10.3 Selected model

The Decision Tree is selected because it has the highest potable class F1 score on the recorded test split. The notebook reports a potable class F1 of 0.503, recall of 0.523 and precision of 0.484.

This is a relative selection among the three implemented configurations. The result is not evidence that the model is sufficiently reliable for real world drinking water decisions. In particular, its potable precision indicates that false positive predictions remain a concern.

### 10.4 Metrics not reported

The supplied notebook does not calculate ROC AUC. It does not report regression metrics such as MAE, MSE, RMSE or R squared because this is a classification task. Confusion matrix plots are displayed but the numerical confusion matrix counts are not printed as a table in the supplied notebook.

## 11. Key Findings and Insights

1. The dataset contains missing values in pH, Sulfate and Trihalomethanes. Sulfate has the largest number of missing observations at 781.
2. The target is imbalanced, with 1,998 non potable samples compared with 1,278 potable samples.
3. No exact duplicate rows were found in the inspected dataset.
4. The IQR analysis flags potential outliers but these observations are retained rather than assumed to be data errors.
5. The distributions of selected measurements overlap across the target classes. A single measurement does not perfectly distinguish the labels in the visual comparisons.
6. Random Forest assigns its largest feature importance to pH, with an importance value of approximately 0.134. Decision Tree also assigns its largest feature importance to pH, at approximately 0.172.
7. The feature importance values describe how the fitted tree models use the inputs. They do not establish scientific causation or prove that changing a feature will change water potability.
8. Decision Tree has the highest potable class F1 on the evaluated split while Random Forest has the highest overall accuracy. The difference reinforces the importance of choosing metrics based on the intended error trade off.

## 12. Project Architecture and Directory Structure

Water Quality Prediction/
|
|___ Water_Quality_Prediction.ipynb
|
|___ dataset/
|    |___ water_potability.csv
|
|___ visualizations/
|    |___ class_distribution.png
|    |___ correlation_heatmap.png
|    |___ model_comparison.png
|    |___ feature_importance.png
|
|___ Water_Quality_Prediction.pptx
|
|___ water_potability_model.pkl
|
|___ README.md


## 13. Installation and Execution

### 13.1 Run in Google Colab

1. Open Google Colab.
2. Upload `Water_Quality_Prediction.ipynb`.
3. Open the notebook.
4. Run the cells from top to bottom.
5. When the upload prompt appears, select the dataset CSV file named `water_potability.csv`.
6. Allow the notebook to complete data inspection, analysis, model training and evaluation.
7. Review the generated plots and model comparison output.
8. Retrieve the saved model file `water_potability_model.pkl` from the Colab working directory if you need to reuse it.

### 13.2 Python environment

The notebook imports Python packages including Pandas, NumPy, Matplotlib, Seaborn, Scikit Learn and Joblib. Google Colab generally provides these packages in its standard environment. For a local environment, install compatible versions of the imported packages before running the notebook.


### 13.3 Dataset input

The notebook uses `google.colab.files.upload()` to select a CSV interactively. It automatically chooses the first uploaded CSV file. Ensure that the selected file contains the expected nine feature columns and the `Potability` target column.

## 14. Reproducibility

1. The train and test split uses `random_state=42`.
2. The Logistic Regression, Decision Tree and Random Forest configurations also specify `random_state=42`.
3. The split is stratified to preserve the target class proportions in both partitions.
4. Imputation is fitted within each pipeline using training data only. This prevents the held out test observations from influencing the imputation statistics.
5. All three models are evaluated on the same test partition.
6. The complete selected pipeline is persisted with Joblib. Saving the pipeline preserves the fitted imputer and classifier, as well as the scaler when applicable.
7. The notebook reloads the saved pipeline and checks that its predictions for the first two test observations match those of the selected in memory pipeline.

For exact reproduction, use the same dataset version and compatible library versions. The notebook does not pin package versions, so small differences may occur across software environments.

## 15. Limitations

1. The notebook records no original dataset source URL, collection protocol, geographic coverage or licensing information.
2. The class labels are accepted as supplied. The notebook does not independently validate them against laboratory measurements or regulatory standards.
3. A single 80:20 holdout split provides only one estimate of generalization performance.
4. No cross validation or systematic hyperparameter tuning is performed.
5. The potable class F1 score of the selected Decision Tree is approximately 0.50 and its potable precision is approximately 0.48. These results leave substantial room for improvement.
6. The Random Forest has higher accuracy but lower potable recall. This is an important trade off for a screening use case.
7. Feature importance is model specific and should not be interpreted as causal evidence.
8. The dataset may not represent all water sources, locations, seasons or measurement conditions.
9. The notebook demonstrates a reusable saved model pipeline but does not implement a deployed application, live sensor integration or production monitoring.
10. Predictions must not be used as the sole basis for deciding whether water is safe to drink.

## 16. Future Improvements

1. **Dataset provenance and validation:** Record the original dataset source, license, collection details and label definitions. Evaluate the model on independently collected and laboratory verified samples.
2. **Cross validation:** Use stratified cross validation to estimate performance variability across multiple data partitions.
3. **Hyperparameter optimization:** Compare carefully selected parameter configurations using a validation strategy that avoids test set leakage.
4. **Threshold analysis:** Evaluate probability thresholds and their effect on false positive and false negative rates. Select thresholds according to a documented risk policy.
5. **Additional metrics:** Calculate ROC AUC, precision recall curves, class specific confusion matrix counts and confidence intervals where appropriate.
6. **Calibration analysis:** Assess whether predicted probabilities correspond to observed frequencies before presenting them as risk estimates.
7. **Model interpretation:** Add permutation importance or SHAP based analysis and compare results across validation folds.
8. **External validation:** Test generalization across independent water sources and measurement conditions.
9. **Application interface:** Develop a simple interface for entering measurements and viewing model outputs with clear safety disclaimers.
10. **Deployment and monitoring:** Only after external validation, consider a deployment workflow with input validation, model versioning and ongoing performance monitoring.

## 17. Conclusion

This project demonstrates an end to end supervised learning workflow for exploring water potability labels from numerical water quality measurements. It combines dataset inspection, exploratory analysis, median imputation, stratified splitting, class weighted model training and evaluation on a held out test set.

Three classifiers were compared using accuracy and potable class precision, recall and F1 score. Random Forest achieved the highest accuracy while Decision Tree achieved the highest F1 score for the potable class and was selected under the project's stated selection rule. The results also reveal that higher overall accuracy does not necessarily correspond to better detection of the class of interest.

The notebook saves and reloads the selected fitted pipeline, providing a reproducible starting point for further experimentation. Stronger validation, documented dataset provenance and testing on independent samples are necessary before considering any real world use. The project is intended for learning and preliminary analysis, not for certifying drinking water safety.

## 18. References and Acknowledgements

1. **Pandas documentation:** https://pandas.pydata.org/docs/
2. **NumPy documentation:** https://numpy.org/doc/
3. **Matplotlib documentation:** https://matplotlib.org/stable/
4. **Seaborn documentation:** https://seaborn.pydata.org/
5. **Scikit Learn documentation:** Scikit Learn official documentation
6. **Joblib documentation:** https://joblib.readthedocs.io/
The project uses these open source Python libraries for data preparation, visualization, model development and persistence.
