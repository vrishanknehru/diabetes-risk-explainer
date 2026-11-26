# Plain-English Diabetes Risk Explainer

**A web application that estimates diabetes risk from a few health numbers and explains why**

Submitted by: [Name] ([Roll No])

Guide: [Guide]

[College]

<!-- pagebreak -->

## Abstract

Health numbers such as glucose, body mass index (BMI) and insulin mean little to people without medical training, and a bare risk score does not say what is causing it. This project builds a web application that takes a few such numbers and returns a diabetes risk estimate, a Low, Moderate or High band, and the effect of each input in percentage points, written in plain English. Nine models, including a no-skill baseline, were compared on the Pima Indians Diabetes dataset (768 women) using pipelines in which missing values are filled using training folds only. Logistic regression was selected by a rule fixed before the test set was scored, and its probabilities were calibrated. On 154 held-out people it reached a ROC-AUC of 0.800 (95% interval 0.725 to 0.862) and flagged 78% of those with diabetes. A check on 10,625 adults from the US National Health and Nutrition Examination Survey (NHANES) showed that the ranking of people carried over well (ROC-AUC 0.905) but the predicted percentages did not. Explanations use SHAP values on the final probability, and the application is built with Streamlit. It is an educational project and not a medical device.

<!-- pagebreak -->

## Chapter 1: Introduction

### 1.1 Background

Diabetes is a long-term condition in which blood sugar stays too high. According to the World Health Organization (WHO), the number of people living with diabetes rose from 200 million in 1990 to 830 million in 2022, and 14% of adults aged 18 and above had diabetes in 2022, up from 7% in 1990. In 2023 diabetes was the direct cause of 2.0 million deaths [1]. It can lead to blindness, kidney failure, heart attacks, stroke and lower limb amputation. Symptoms of type 2 diabetes can be mild and may take years to be noticed, while healthy diet, physical activity, normal body weight and avoiding tobacco can prevent or delay it [1].

Screening depends on a handful of measurements. A person may receive a report showing glucose, BMI, blood pressure and sometimes insulin, without knowing which of these matters or how far each one is from a healthy range.

### 1.2 Motivation

Machine learning can combine several measurements into one probability. That alone is not very helpful to the person concerned. "62%" does not say what is driving the figure, whether anything can be done about it, or how much to trust it. A useful tool should answer four questions:

1. How high is my risk?
2. Which of my numbers pushed it up or down, and by how much?
3. What can I look at next?
4. How far can I trust this estimate?

### 1.3 Problem statement

Health data such as glucose, BMI and insulin levels means nothing to most people, and a risk score on its own is a black box. The task is to build a web application that takes a few health numbers and tells the user their diabetes risk in plain English, including why, so that anyone can understand it without a medical background.

### 1.4 Scope

The application is a screening-style educational aid. It does not diagnose diabetes, replace a blood test or advise on treatment. The model learned from adult women of Pima Native American heritage [2, 3], so its numbers should not be assumed to hold for other groups. "Glucose" always means the 2-hour value from an oral glucose tolerance test, not fasting sugar and not HbA1c.

### 1.5 Organisation of the report

Chapter 2 surveys earlier work. Chapter 3 states the research gaps and objectives. Chapter 4 describes the data, cleaning, parameter selection, models, tuning, explanation method and application. Chapter 5 presents and discusses the results. References follow.

<!-- pagebreak -->

## Chapter 2: Literature Survey

### 2.1 The Pima dataset and early work

Smith et al. [2] applied ADAP, an early neural network algorithm, to forecast the onset of diabetes in a high-risk population of Pima women, reporting a sensitivity and specificity of 0.76 at the point where the two are equal. The data, collected near Phoenix, Arizona, by the US National Institute of Diabetes and Digestive and Kidney Diseases, became a standard benchmark. All records belong to women aged 21 or older of Pima Indian heritage [3].

### 2.2 Machine learning for diabetes prediction

Kavakiotis et al. [4] reviewed machine learning and data mining in diabetes research. Prediction and diagnosis was the most popular topic, 85% of the methods used were supervised, support vector machines were reported as the most successful and widely used algorithm, and the datasets were mainly clinical.

Several studies compare classifiers on the Pima data. Maniruzzaman et al. [5] compared Gaussian process classification, using linear, polynomial and radial kernels, with linear discriminant analysis, quadratic discriminant analysis and Naive Bayes, and reported 81.97% accuracy for the Gaussian process model with 91.79% sensitivity and 63.33% specificity. Sisodia and Sisodia [6] compared a decision tree, a support vector machine and Naive Bayes, and found Naive Bayes most accurate at 76.30%. Hasan et al. [7] combined outlier rejection, missing value filling, standardisation, feature selection and K-fold cross-validation with several classifiers, and reported an AUC of 0.950 for a weighted ensemble. Chang et al. [8], writing about e-diagnosis in the Internet of Medical Things, compared Naive Bayes, random forest and J48 decision tree models, motivated partly by mistrust of machine learning systems that are not transparent. They found Naive Bayes worked well with carefully selected features while random forest did better with more features.

### 2.3 Explaining predictions

Lundberg and Lee [11] proposed SHAP (SHapley Additive exPlanations), which gives each input an importance value for one particular prediction. It unified six earlier methods and showed that within the class of additive explanations there is a unique solution with a set of desirable properties. Tasin et al. [9] used the Pima data together with 203 samples collected from a textile factory in Bangladesh, predicted missing insulin values with a semi-supervised XGBoost model, handled class imbalance with SMOTE and ADASYN, explained predictions with LIME and SHAP, and built a website and an Android application. Their best model reached 81% accuracy and an AUC of 0.84.

### 2.4 Larger population data

Dinh et al. [10] used NHANES with logistic regression, support vector machines, random forest, gradient boosting and a weighted ensemble. For diabetes, XGBoost reached an AUC of 86.2% without laboratory results and 95.7% with them. The strongest predictors included waist size, age, self-reported weight, leg length and sodium intake.

### 2.5 Reliability of reported results

Kapoor and Narayanan [12] found data leakage (information from outside the training data influencing a model) in 17 research fields, affecting 294 papers, and described eight types of it. In one case study on civil war prediction, once leakage was fixed the complex models were not substantively better than logistic regression.

A probability is useful only if it matches how often the event happens. Niculescu-Mizil and Caruana [13] showed that some algorithms distort probabilities (boosted trees push them away from 0 and 1, Naive Bayes pushes them towards 0 and 1) and that Platt scaling and isotonic regression can correct this. Van Calster et al. [14] argued that calibration receives too little attention, that poorly calibrated predictions can mislead and harm, and that calibration should be checked whenever a model is validated. The TRIPOD+AI statement [15] gives a 27-item checklist for reporting clinical prediction models built with regression or machine learning.

### 2.6 Summary of related work

*Table 2.1: Summary of related work*

| Study | Data | Methods | Reported result | What this project takes from it |
|---|---|---|---|---|
| Smith et al., 1988 [2] | Pima | ADAP neural network | Sensitivity and specificity 0.76 | Source of the benchmark data |
| Maniruzzaman et al., 2017 [5] | Pima | Gaussian process, LDA, QDA, Naive Bayes | Accuracy 81.97% | Compare several model families |
| Sisodia and Sisodia, 2018 [6] | Pima | Decision tree, SVM, Naive Bayes | Accuracy 76.30% | Simple models are competitive |
| Hasan et al., 2020 [7] | Pima | Preprocessing plus weighted ensemble | AUC 0.950 | Preprocessing choices matter |
| Chang et al., 2023 [8] | Pima | Naive Bayes, random forest, J48 | Depends on feature set | Study feature selection and transparency |
| Tasin et al., 2023 [9] | Pima and Bangladesh samples | XGBoost with LIME and SHAP, web and Android app | AUC 0.84 | Explanations inside a usable app |
| Dinh et al., 2019 [10] | NHANES | Five model types | Diabetes AUC 86.2% to 95.7% | NHANES as a larger population source |
| Kapoor and Narayanan, 2023 [12] | Many fields | Review of leakage | 294 affected papers | Fit all preprocessing inside the training folds |

The reported figures come from different data splits and protocols, so they cannot be ranked against each other or against this project.

<!-- pagebreak -->

## Chapter 3: Research Gaps and Objectives

### 3.1 Research gaps

The gaps below are drawn from the studies surveyed in Chapter 2, as far as their published descriptions show. They are not a claim about all research on the subject.

**Gap 1: Scores without plain-language reasons for the individual.** Most of the surveyed comparisons report which algorithm scores highest. Where explanations are used [9], the output is a technical chart. A person without medical training also needs sentences, units, reference ranges and next steps.

**Gap 2: Evaluation that stops at accuracy.** Several surveyed comparisons lead with accuracy. Leakage is a known cause of over-optimistic results [12], and calibration, which decides whether "62%" means about 62 in 100, receives little attention [14].

**Gap 3: Little testing outside the training dataset.** Most surveyed Pima studies train and test on parts of the same small dataset, which comes from one narrow group of people. This says little about how a model behaves elsewhere.

### 3.2 Objectives

*Table 3.1: Objectives, the gap each addresses and the success check*

| No. | Objective | Addresses | How success is checked |
|---|---|---|---|
| O1 | Build a web app that gives each user a risk estimate with per-input reasons in plain English | Gap 1 | Contributions add up to the shown risk; low, high, missing-input and out-of-range cases behave correctly |
| O2 | Compare several models with leakage-safe tuning and report calibrated probabilities with uncertainty | Gap 2 | All preprocessing inside pipelines; calibration measured by Brier score; 95% intervals on test results |
| O3 | Test the approach on an independent population (NHANES) and report where it fails | Gap 3 | Discrimination and calibration reported separately for NHANES women and all adults |

<!-- pagebreak -->

## Chapter 4: Methodology

### 4.1 Overview

The work runs as a sequence of scripts, each of which saves its output so that every figure and number in this report can be traced to a file.

```
download_data -> preprocess -> eda -> train -> evaluate -> external_validation -> app
```

### 4.2 Data collection

Two public sources were used.

1. **Pima Indians Diabetes** (training and testing): downloaded as an ARFF file from OpenML, dataset 37 [3]. It has 768 records, 8 inputs and 1 outcome.
2. **NHANES 2005 to 2016** (outside check only): six survey cycles downloaded from the US Centers for Disease Control and Prevention [22]. Seven files per cycle were used, 42 in total: demographics, body measures, blood pressure, oral glucose tolerance test, glycohaemoglobin (HbA1c), diabetes questionnaire and reproductive health.

The download script records the address, size and SHA-256 checksum of every file in a manifest, so anyone can confirm they have the same data.

### 4.3 Description of the Pima data

The outcome shows whether the person had signs of diabetes by WHO criteria, such as a 2-hour glucose of at least 200 mg/dL at a survey examination or a diagnosis during routine care [3]. Of the 768 people, 268 (34.9%) are positive.

![Figure 4.1: Class balance in the Pima data](../reports/figures/eda_class_balance.png){width=3.4}

*Table 4.1: Summary statistics of the Pima data after marking missing values*

| Column | Values present | Mean | Std. dev. | Minimum | Median | Maximum |
|---|---|---|---|---|---|---|
| Pregnancies | 768 | 3.85 | 3.37 | 0 | 3 | 17 |
| 2-hour glucose | 763 | 121.69 | 30.54 | 44 | 117 | 199 |
| Diastolic blood pressure | 733 | 72.41 | 12.38 | 24 | 72 | 122 |
| Skin fold thickness | 541 | 29.15 | 10.48 | 7 | 29 | 99 |
| 2-hour insulin | 394 | 155.55 | 118.78 | 14 | 125 | 846 |
| BMI | 757 | 32.46 | 6.92 | 18.2 | 32.3 | 67.1 |
| Diabetes pedigree function | 768 | 0.47 | 0.33 | 0.08 | 0.37 | 2.42 |
| Age | 768 | 33.24 | 11.76 | 21 | 29 | 81 |

### 4.4 Data cleaning

**Impossible zeros.** The dataset notes say there are no missing values [3]. However, a living person cannot have zero glucose, blood pressure, skin fold thickness, insulin or BMI. These zeros are placeholders for missing measurements and were replaced with "missing". Zero pregnancies is a real value and was kept. There were no duplicate rows.

*Table 4.2: Missing values by column*

| Column | Missing rows (of 768) | Percent |
|---|---|---|
| 2-hour glucose | 5 | 0.7% |
| Diastolic blood pressure | 35 | 4.6% |
| Skin fold thickness | 227 | 29.6% |
| 2-hour insulin | 374 | 48.7% |
| BMI | 11 | 1.4% |

![Figure 4.2: Share of values missing in each column](../reports/figures/eda_missing.png){width=5.2}

**Splitting.** The data was divided once into 614 training rows (80%) and 154 test rows (20%), keeping the same proportion of positive cases in both, with random seed 42. The test rows were not used for any choice.

**Preventing leakage.** Filling missing values and scaling are steps inside each scikit-learn pipeline [18]. They are therefore learned from the training part of every cross-validation fold and then applied to the validation part. Each pipeline fills missing values, standardises the columns and then fits the model; for nearest-neighbour filling the scaling step comes first, because distances depend on scale.

**Choosing how to fill gaps.** Three methods were compared by cross-validated ROC-AUC using two untuned reference models. The rule, fixed in advance, was to keep the simplest method (the median) unless another beat it by more than 0.005 on average. None did, so the median was used.

*Table 4.3: Cross-validated ROC-AUC for three filling methods*

| Method | Logistic regression | Random forest | Average |
|---|---|---|---|
| Median | 0.8417 | 0.8336 | 0.8376 |
| k-nearest neighbours | 0.8424 | 0.8383 | 0.8404 |
| Iterative | 0.8425 | 0.8328 | 0.8377 |

**What leakage would have done.** As a demonstration, missing values were filled with the median of each outcome class using all training rows before cross-validation. This lets the answer slip into the inputs. The random forest score jumped from 0.834 to 0.940, an improvement that is entirely false and would disappear for a new person whose outcome is unknown. This shortcut was not used anywhere in the final model.

### 4.5 Exploratory data analysis

![Figure 4.3: Distribution of each measurement for people with and without diabetes](../reports/figures/eda_distributions.png){width=6.3}

*Table 4.4: Median value of each column by outcome*

| Column | Without diabetes | With diabetes |
|---|---|---|
| Pregnancies | 2 | 4 |
| 2-hour glucose | 107 | 140 |
| Diastolic blood pressure | 70 | 74.5 |
| Skin fold thickness | 27 | 32 |
| 2-hour insulin | 102.5 | 169.5 |
| BMI | 30.1 | 34.3 |
| Diabetes pedigree function | 0.34 | 0.45 |
| Age | 27 | 36 |

![Figure 4.4: Correlation between the columns](../reports/figures/eda_correlation.png){width=4.6}

Glucose has the strongest correlation with the outcome (0.48), followed by insulin (0.38), BMI (0.31) and age (0.31). Some inputs move together: skin fold thickness with BMI (0.69), glucose with insulin (0.66), and age with pregnancies (0.61). Where two inputs carry similar information, a model may give most of the weight to one of them.

### 4.6 Parameter selection

#### 4.6.1 Input parameters and why each was chosen

*Table 4.5: Input parameters*

| Input | Unit | Required | Why it is included |
|---|---|---|---|
| 2-hour glucose | mg/dL | Yes | The most informative input in every ranking method; it is also what a glucose tolerance test measures |
| Body mass index | kg/m² | Yes | Second most informative; computed from height and weight; can change over time |
| Age | years | Yes | Third most informative; known to everyone |
| Number of pregnancies | count | No | Small but positive contribution; known without a test |
| Diastolic blood pressure | mm Hg | No | Commonly measured and meaningful to the user, although it adds very little to this model |
| 2-hour insulin | µU/mL | No | Related to the outcome, but missing for almost half the training rows and rarely available to users |

Two Pima columns were left out. **Skin fold thickness** needs calipers and a trained person, is missing in 29.6% of rows, overlaps with BMI and did not help the reference models. **Diabetes pedigree function** is a family history score that an ordinary user has no practical way to calculate.

#### 4.6.2 Output parameters and why each is given

*Table 4.6: Output parameters*

| Output | Why |
|---|---|
| Probability of diabetes, shown as "about N in 100" | Natural frequencies are easier to understand than decimals |
| Band: Low, Moderate or High | Tells the user what to do without reading a number |
| Effect of each input in percentage points | Answers "why"; the effects add up from a typical starting point to the result |
| One sentence per input, with a published reference range | Puts each number in context |
| Suggested next steps | Separates things that can change from things that cannot |
| Warnings | Flags very high glucose, values outside the training data and inputs left blank |

#### 4.6.3 Ranking the inputs

Three methods were used on the training rows: mutual information (how much knowing the input tells us about the outcome), permutation importance (how much ROC-AUC falls on held-out folds when the input is shuffled) and ablation (how much cross-validated ROC-AUC falls when the input is removed). The last two are averaged over the two reference models.

*Table 4.7: Importance of each input on the training data*

| Input | Mutual information | Permutation importance | ROC-AUC lost when removed |
|---|---|---|---|
| 2-hour glucose | 0.118 | 0.1756 | 0.0703 |
| BMI | 0.094 | 0.0473 | 0.0149 |
| Age | 0.062 | 0.0136 | 0.0068 |
| Pregnancies | 0.038 | 0.0119 | 0.0029 |
| Diabetes pedigree function | 0.006 | 0.0084 | 0.0053 |
| 2-hour insulin | 0.043 | 0.0049 | 0.0000 |
| Diastolic blood pressure | 0.021 | -0.0016 | -0.0008 |
| Skin fold thickness | 0.034 | -0.0017 | -0.0019 |

#### 4.6.4 Choosing the input set

The rule was written into the settings before the results were seen: use the six inputs a person can realistically obtain if their cross-validated ROC-AUC is within 0.01 of all eight.

*Table 4.8: Cross-validated ROC-AUC for different input sets*

| Input set | Inputs | Logistic regression | Random forest |
|---|---|---|---|
| All 8 features | 8 | 0.8417 | 0.8336 |
| Friendly 6 (no skin fold, no pedigree) | 6 | 0.8366 | 0.8306 |
| Friendly 6 + pedigree | 7 | 0.8429 | 0.8362 |
| Shared with NHANES (5) | 5 | 0.8381 | 0.8315 |
| Glucose, BMI, Age | 3 | 0.8364 | 0.8286 |
| Glucose only | 1 | 0.7982 | 0.7422 |

Comparing the best reference model for each set, the six friendly inputs lose 0.0051, which is within the limit, so they were chosen. Adding the pedigree score back would recover this small amount, but the user could not supply it. Glucose alone is clearly weaker than any combination.

### 4.7 Models compared

*Table 4.9: Models compared*

| Model | Why it was included |
|---|---|
| Dummy (always predicts the larger class) | Floor that any useful model must beat |
| Logistic regression | Simple, readable weights, usually well calibrated |
| Naive Bayes | Very simple probabilistic model, common in earlier Pima work |
| Decision tree | Rules a person can follow |
| k-nearest neighbours | Decides from similar people |
| Support vector machine (RBF kernel) | Flexible boundary, widely used in diabetes research [4] |
| Random forest [16] | Many trees averaged, handles interactions |
| Gradient boosting | Trees built one after another to fix earlier errors |
| XGBoost [17] | Regularised and widely used form of gradient boosting |

### 4.8 Hyperparameter tuning

Settings that are not learned from data (hyperparameters) were tuned by randomised search: a fixed number of random combinations is tried and the best is kept. Each combination was scored by ROC-AUC with stratified 5-fold cross-validation repeated 5 times (25 fits) on the training rows only.

*Table 4.10: Hyperparameter search ranges*

| Model | Search ranges | Combinations tried |
|---|---|---|
| Logistic regression | C from 0.001 to 100 (log scale); class weight none or balanced | 40 |
| Naive Bayes | variance smoothing from 1e-10 to 0.1 | 25 |
| Decision tree | depth 2 to 8; minimum leaf 5 to 59; gini or entropy; class weight | 60 |
| k-nearest neighbours | neighbours 5 to 60; uniform or distance weights; p = 1 or 2 | 50 |
| SVM (RBF) | C from 0.01 to 100; gamma from 0.0001 to 1; class weight | 50 |
| Random forest | trees 150 to 499; depth 3 to 11; minimum leaf 2 to 24; features per split; class weight | 30 |
| Gradient boosting | learning rate 0.005 to 0.2; iterations 50 to 299; depth 2 to 5; minimum leaf 10 to 59; L2 0.001 to 10; class weight | 40 |
| XGBoost | trees 50 to 349; depth 2 to 5; learning rate; row and column sampling 0.6 to 1.0; child weight 1 to 11; lambda 0.01 to 20; positive class weight 1 or 1.87 | 50 |

**Choosing the winner.** Picking the single highest score rewards noise. Instead, the one-standard-error rule was used: take the best mean score, subtract one standard error (its standard deviation divided by the square root of 5), and choose the simplest model that still reaches that line. The order from simplest to most complex was logistic regression, Naive Bayes, decision tree, k-nearest neighbours, SVM, random forest, gradient boosting, XGBoost.

### 4.9 Probability calibration and threshold

The chosen pipeline was compared without calibration, with sigmoid (Platt) calibration and with isotonic calibration [13], using cross-validated predictions. The method with the lowest Brier score (mean squared error of the probability) was chosen, preferring the simpler sigmoid when the difference was below 0.001.

Missing a person with diabetes is more costly in screening than a false alarm, so the flagging threshold was set to the highest value that still catches at least 80% of positive cases in the cross-validated training predictions. This gave 0.287. The bands are: Low below 0.287, Moderate from 0.287 to below 0.60, and High from 0.60. The 0.60 line is a presentation choice made for this project, not a clinical standard.

### 4.10 Evaluation measures

TP, FP, TN and FN stand for true positives, false positives, true negatives and false negatives.

*Table 4.11: Evaluation measures*

| Measure | Meaning |
|---|---|
| Accuracy | (TP + TN) / all: share of correct answers |
| Precision | TP / (TP + FP): share of flagged people who had diabetes |
| Recall (sensitivity) | TP / (TP + FN): share of people with diabetes who were flagged |
| Specificity | TN / (TN + FP): share of people without diabetes who were not flagged |
| F1 | Harmonic mean of precision and recall |
| ROC-AUC | Chance that a random positive case is ranked above a random negative one; 0.5 is guessing |
| PR-AUC | Summary of precision across all recall levels; useful when positives are rare |
| Brier score | Mean squared difference between probability and outcome; lower is better |

Test-set intervals are 95% percentile intervals from 2,000 bootstrap resamples (500 for NHANES).

### 4.11 Model explanation

#### 4.11.1 Method

SHAP [11] treats the inputs as members of a team and shares out the difference between a typical prediction and this person's prediction fairly among them. For input i, its contribution is its average effect on the prediction over all possible groups of the other inputs:

```
phi_i = sum over subsets S without i of  |S|! (n - |S| - 1)! / n!  x  [ f(S plus i) - f(S) ]
```

Because there are at most six inputs, every subset can be evaluated, so the values are computed exactly. SHAP is applied to the final calibrated probability, which means each contribution is in percentage points and:

```
typical risk + sum of contributions = your risk
```

The typical risk is the average prediction over a fixed sample of 100 training rows. Inputs left blank are filled by the pipeline with the training median, take no part in the calculation and are never listed as a reason. Because of this, the typical starting point can differ slightly depending on which boxes were filled.

#### 4.11.2 From numbers to plain English

Fixed rules turn the values into text. Each reason states the input, the value with its unit, whether it raised or lowered the risk and by how many points. Effects under one point are described as making almost no difference. The training median is shown next to the value as a familiar reference; the points themselves are measured from the typical risk described above. No text is generated by a language model, so the same inputs always give the same wording.

*Table 4.12: Reference ranges used in the explanations*

| Input | Reference ranges used | Source |
|---|---|---|
| 2-hour glucose | 140 to 199 mg/dL prediabetes; 200 or more diabetes range | American Diabetes Association [19] |
| BMI | under 18.5 underweight; 25 to 29.9 overweight; 30 or more obesity | WHO [21] |
| Diastolic blood pressure | 80 to 89 mm Hg stage 1; 90 or more stage 2 | ACC/AHA guideline [20] |
| Insulin | none used | No range was invented |

A single reading cannot diagnose any of these conditions, and the blood pressure categories also depend on the upper number and on repeated readings [20]. The app says so in its advice.

### 4.12 External check on NHANES

The Pima model cannot be applied to NHANES unchanged, because NHANES insulin is a fasting value rather than a 2-hour one. A second model with the same settings was therefore trained on the Pima training rows using five shared inputs (pregnancies, glucose, diastolic blood pressure, BMI and age), calibrated the same way, with its own threshold (0.285).

- **People:** adults aged 21 or older with a 2-hour glucose result and a usable outcome, excluding those currently pregnant. Women form the main comparison; all adults are a secondary one.
- **Outcome:** HbA1c of 6.5% or more, or a doctor having told the person they have diabetes. The 2-hour glucose is not part of the outcome, because it is a model input and using it would be leakage.
- **Cleaning:** diastolic pressure is the average of up to four readings, ignoring zeros; refused or unknown pregnancy counts are treated as missing; men and women who were never pregnant are given zero.

This gave 10,625 adults, of whom 5,351 are women.

![Figure 4.5: How the Pima women differ from NHANES women](../reports/figures/eda_pima_vs_nhanes.png){width=6.3}

### 4.13 Application

The application is written in Python with Streamlit. It has a form with units and help text, a helper that works out BMI from height and weight, checks that reject impossible values, the result with band and bar, a contribution chart with sentences, next steps, and a "what-if" slider that shows how the model reacts when one number is changed. Nothing the user types is stored.

*Table 4.13: Main application files*

| File | Role |
|---|---|
| `src/explain.py` | Computes the risk and the SHAP contributions |
| `src/plain_english.py` | Validates inputs and writes the sentences, ranges and warnings |
| `app/streamlit_app.py` | Screens and charts |
| `models/model.joblib` | Saved pipeline, calibration and settings |

### 4.14 Tools and reproducibility

Python 3.12 with NumPy, pandas, SciPy, scikit-learn [18], XGBoost [17], SHAP [11], Matplotlib, seaborn and Streamlit. Package versions are pinned, the random seed is 42, and 47 automated tests cover cleaning, leakage, explanations, text rules and the app.

<!-- pagebreak -->

## Chapter 5: Results and Discussion

### 5.1 How the results were obtained

All choices (filling method, inputs, hyperparameters, winning model, calibration and threshold) were made with cross-validation on the 614 training rows. The 154 test rows were then scored by a separate script. The NHANES check came last and changed nothing in the Pima model.

### 5.2 Hyperparameter tuning

*Table 5.1: Cross-validated ROC-AUC before and after tuning*

| Model | Default settings | Tuned | Std. dev. (tuned) | Combinations |
|---|---|---|---|---|
| Dummy (majority class) | 0.500 | 0.500 | 0.000 | 1 |
| Logistic Regression | 0.837 | 0.838 | 0.032 | 40 |
| Naive Bayes | 0.827 | 0.827 | 0.032 | 25 |
| Decision Tree | 0.684 | 0.816 | 0.036 | 60 |
| K-Nearest Neighbours | 0.798 | 0.836 | 0.035 | 50 |
| SVM (RBF) | 0.820 | 0.840 | 0.031 | 50 |
| Random Forest | 0.816 | 0.836 | 0.036 | 30 |
| Gradient Boosting | 0.801 | 0.835 | 0.034 | 40 |
| XGBoost | 0.787 | 0.839 | 0.036 | 50 |

*Table 5.2: Best settings found*

| Model | Best settings |
|---|---|
| Logistic Regression | C = 0.0746; class_weight = none |
| Naive Bayes | var_smoothing = 0.036 |
| Decision Tree | class_weight = none; criterion = entropy; max_depth = 5; min_samples_leaf = 34 |
| K-Nearest Neighbours | n_neighbors = 22; p = 2; weights = distance |
| SVM (RBF) | C = 78.5; class_weight = none; gamma = 0.00667 |
| Random Forest | class_weight = none; max_depth = 5; max_features = sqrt; min_samples_leaf = 6; n_estimators = 367 |
| Gradient Boosting | class_weight = balanced; l2_regularization = 2.83; learning_rate = 0.0498; max_depth = 3; max_iter = 82; min_samples_leaf = 57 |
| XGBoost | colsample_bytree = 0.755; learning_rate = 0.0136; max_depth = 2; min_child_weight = 8; n_estimators = 266; reg_lambda = 0.0846; scale_pos_weight = 1.87; subsample = 0.71 |

Tuning mattered most for the flexible models: the decision tree rose from 0.684 to 0.816, k-nearest neighbours from 0.798 to 0.836 and XGBoost from 0.787 to 0.839. Logistic regression barely changed. These tuned scores are slightly optimistic, because the same folds were used to pick the settings and to report the score; the held-out test is the cleaner check.

The SVM had the highest mean score (0.840). One standard error below it is 0.826, and logistic regression, the simplest model, scores 0.838. It was therefore selected.

### 5.3 Comparison of models

![Figure 5.1: Cross-validation and test ROC-AUC for each tuned model](../reports/figures/results_model_comparison.png){width=5.8}

*Table 5.3: Test-set results for every tuned model at its default decision rule*

| Model | Accuracy | Precision | Recall | Specificity | F1 | ROC-AUC | PR-AUC |
|---|---|---|---|---|---|---|---|
| Dummy (majority class) | 0.649 | 0.000 | 0.000 | 1.000 | 0.000 | 0.500 | 0.351 |
| Logistic Regression | 0.701 | 0.587 | 0.500 | 0.810 | 0.540 | 0.801 | 0.635 |
| Naive Bayes | 0.675 | 0.534 | 0.574 | 0.730 | 0.554 | 0.758 | 0.580 |
| Decision Tree | 0.740 | 0.652 | 0.556 | 0.840 | 0.600 | 0.821 | 0.643 |
| K-Nearest Neighbours | 0.760 | 0.681 | 0.593 | 0.850 | 0.634 | 0.808 | 0.649 |
| SVM (RBF) | 0.721 | 0.641 | 0.463 | 0.860 | 0.538 | 0.813 | 0.683 |
| Random Forest | 0.753 | 0.682 | 0.556 | 0.860 | 0.612 | 0.816 | 0.662 |
| Gradient Boosting | 0.760 | 0.620 | 0.815 | 0.730 | 0.704 | 0.819 | 0.675 |
| XGBoost | 0.740 | 0.597 | 0.796 | 0.710 | 0.683 | 0.820 | 0.688 |

Here every model uses its own default decision rule (probability 0.5, or the margin for the SVM), so these figures differ from the screening results in section 5.5.

On the test set, several models score a little higher than logistic regression, for example XGBoost (0.820), gradient boosting (0.819) and the decision tree (0.821) against 0.801. The test set is small: the 95% interval for the final model is 0.725 to 0.862, far wider than these differences. Switching to whichever model happens to top the test table would turn the test set into a tool for selection and make its score unreliable, so the choice made on cross-validation was kept. Every model clearly beats the dummy baseline, whose 64.9% accuracy shows why accuracy alone is misleading: it never finds a single case.

![Figure 5.2: ROC and precision-recall curves on the test set](../reports/figures/results_roc_pr.png){width=6.3}

### 5.4 Calibration

*Table 5.4: Calibration methods on cross-validated predictions*

| Method | Brier score | Log loss | ROC-AUC |
|---|---|---|---|
| None | 0.1526 | 0.4671 | 0.8412 |
| Sigmoid | 0.1523 | 0.4652 | 0.8411 |
| Isotonic | 0.1542 | 0.6794 | 0.8356 |

Sigmoid calibration gave the lowest Brier score, by a very small margin over no calibration, since logistic regression is already well behaved. Isotonic calibration was worse, particularly in log loss, which is expected to be less stable on small data.

![Figure 5.3: Predicted risk against the share of people who had diabetes](../reports/figures/results_calibration.png){width=3.8}

### 5.5 Final model performance

The final model is logistic regression with sigmoid calibration, flagging people at a risk of 0.287 or more.

*Table 5.5: Final model on the 154 test rows*

| Measure | Threshold 0.287 | 95% interval | Threshold 0.5 |
|---|---|---|---|
| Accuracy | 0.708 | 0.636 to 0.773 | 0.721 |
| Precision | 0.560 | 0.447 to 0.671 | 0.608 |
| Recall | 0.778 | 0.667 to 0.889 | 0.574 |
| Specificity | 0.670 | 0.574 to 0.755 | 0.800 |
| F1 | 0.651 | 0.552 to 0.742 | 0.590 |
| ROC-AUC | 0.800 | 0.725 to 0.862 | 0.800 |
| PR-AUC | 0.633 | 0.500 to 0.762 | 0.633 |
| Brier score | 0.180 | 0.145 to 0.218 | 0.180 |
| TP / FP / TN / FN | 42 / 33 / 67 / 12 |  | 31 / 20 / 80 / 23 |

![Figure 5.4: Test confusion matrix](../reports/figures/results_confusion_matrix.png){width=3.2}

On the test set the model flagged 42 of 54 people with diabetes and missed 12, while raising 33 false alarms among 100 people without it. Using 0.5 instead would raise accuracy slightly (72.1% against 70.8%) but miss 23 cases instead of 12. For screening, the lower threshold is the better trade.

Test results are lower than the cross-validated training results (ROC-AUC 0.800 against 0.841). Both are within what the interval allows. The training recall of 80% holds by construction, because the threshold was chosen on those predictions.

**Risk bands.** The share of people with diabetes rises from band to band, which is what the bands are meant to show.

*Table 5.6: Share of people with diabetes in each risk band*

| Data | Band | People | With diabetes | Share |
|---|---|---|---|---|
| Training (cross-validated) | Low | 316 | 42 | 13.3% |
| Training (cross-validated) | Moderate | 167 | 69 | 41.3% |
| Training (cross-validated) | High | 131 | 103 | 78.6% |
| Test | Low | 79 | 12 | 15.2% |
| Test | Moderate | 39 | 18 | 46.2% |
| Test | High | 36 | 24 | 66.7% |

### 5.6 What drives the model

![Figure 5.5: Average size of each input's effect on the predicted risk](../reports/figures/results_shap_importance.png){width=5.0}

![Figure 5.6: Effect of each input for every test person](../reports/figures/results_shap_summary.png){width=5.6}

*Table 5.7: Size of each input's influence*

| Input | Average effect on risk (points) | Standardised weight |
|---|---|---|
| 2-hour glucose | 16.28 | 0.943 |
| BMI | 8.98 | 0.585 |
| Pregnancies | 4.75 | 0.282 |
| Age | 2.55 | 0.170 |
| 2-hour insulin | 0.63 | 0.048 |
| Diastolic blood pressure | 0.05 | 0.007 |

Glucose dominates, moving the risk by 16.3 points on average, followed by BMI (9.0), pregnancies (4.7) and age (2.6). Insulin (0.6) and blood pressure (0.1) add almost nothing once the others are known. This does not mean blood pressure is unimportant for health; it means that this model, on this data, learns little extra from it. The standardised weights of the logistic regression tell the same story. In Figure 5.6 gaps were filled with training medians for the drawing.

One result may surprise users: a BMI of 28, which WHO classes as overweight, can lower the shown risk. The explanation compares against the study group, whose median BMI is 32.4. The app therefore shows both the effect on the estimate and the WHO range.

### 5.7 External check on NHANES

*Table 5.8: Shared-input model on three groups*

| Group | People | With diabetes | Average predicted | ROC-AUC (95% interval) | Recall | Specificity | Precision | Brier |
|---|---|---|---|---|---|---|---|---|
| Pima held-out test | 154 | 35.1% | 35.8% | 0.802 (0.731 to 0.863) | 0.759 | 0.680 | 0.562 | 0.179 |
| NHANES women 21+ | 5,351 | 3.7% | 32.2% | 0.898 (0.873 to 0.922) | 0.919 | 0.614 | 0.084 | 0.171 |
| NHANES all adults 21+ | 10,625 | 4.0% | 29.6% | 0.905 (0.884 to 0.923) | 0.911 | 0.655 | 0.100 | 0.149 |

![Figure 5.7: Discrimination and calibration on NHANES](../reports/figures/results_external_validation.png){width=6.3}

- **Ranking carried over.** ROC-AUC was 0.898 for NHANES women and 0.905 for all adults.
- **Percentages did not.** Only 3.7% of NHANES women had diabetes, yet the average predicted risk was 32.2%. The model learned in a group where about 35% had diabetes, so its probabilities are far too high elsewhere.
- **Many false alarms.** Recall stayed above 90%, but precision was only 8% to 10%.
- **The higher ROC-AUC is not proof of a better model.** The NHANES outcome uses HbA1c, which moves closely with glucose. Glucose alone already reaches 0.878 for NHANES women and 0.891 for all adults. The populations and outcome definitions differ as well.

The lesson is that a model must be recalibrated on local data before its percentages are shown to a different population. No recalibration was applied here, and the app states that its percentage describes the study group.

### 5.8 Comparison with published work

Test ROC-AUC (0.800) and cross-validated ROC-AUC (0.841) are in the same region as the 0.84 reported by Tasin et al. [9] and below the 0.950 reported by Hasan et al. [7]. Accuracy figures of 76% to 82% appear in other Pima studies [5, 6]. These numbers are not directly comparable: the studies use different splits, preprocessing, validation schemes and, in one case, extra data. The leakage demonstration in section 4.4 shows that a single preprocessing mistake can move a score from about 0.83 to 0.94, so any comparison should start with how missing values were handled. No claim is made that any cited study contains such a mistake.

### 5.9 Application showcase

![Figure 5.8: Input form](../reports/figures/app_form.png){width=4.6}

![Figure 5.9: High-risk result with reasons](../reports/figures/app_result_high.png){width=4.6}

![Figure 5.10: Next steps and the what-if slider](../reports/figures/app_actions.png){width=4.6}

![Figure 5.11: Result when optional boxes are left blank](../reports/figures/app_result_blank.png){width=4.6}

![Figure 5.12: Urgent notice and out-of-range warnings](../reports/figures/app_result_urgent.png){width=4.6}

*Table 5.9: Application test cases*

| Test case | Inputs | Result shown | Main reasons |
|---|---|---|---|
| High | Glucose 165, age 48, BP 86, BMI 34.5, 4 pregnancies | High, 75 in 100 (typical 34) | Glucose +34, age +4, BMI +3 |
| Low | Glucose 90, age 24, BP 70, BMI 22, 0 pregnancies | Low, 3 in 100 | Glucose -13, BMI -11, pregnancies -4, age -2 |
| Optional boxes blank | Glucose 140, age 35, BMI 28 | Moderate, 33 in 100 (typical 31) | Glucose +12, BMI -10 |
| Extreme values | Glucose 250, age 90, BMI 38.3, BP 95 | High, 99 in 100, urgent notice and two warnings | Glucose +54, age +9, BMI +5 |

In the what-if slider, lowering glucose from 140 to 56 in the blank-box case moved the estimate to 3 in 100, and lowering BMI from 38.3 to 18.2 in the extreme case moved it from 99 to 95.

### 5.10 Objectives achieved

*Table 5.10: Objectives achieved*

| Objective | Outcome |
|---|---|
| O1 | Met. The app shows risk, band, per-input points, sentences, ranges and next steps; automated tests confirm the points add up to the risk. It has not been tested with real users, so how easily people understand it is not measured. |
| O2 | Met. Nine models compared with preprocessing inside pipelines; probabilities calibrated; intervals reported. |
| O3 | Met as a test, with a negative finding. Ranking transferred to NHANES but probabilities did not. |

### 5.11 Limitations

1. The training set is small (614 rows) and comes from one narrow group: adult women of Pima Indian heritage.
2. Almost half the insulin values are missing.
3. The 2-hour glucose test is not something most people have on hand.
4. The Pima study was framed as forecasting the onset of diabetes [2], while the NHANES outcome is current status, so "risk" does not mean exactly the same thing in both.
5. The NHANES outcome differs from Pima's, relies partly on self-report and HbA1c, and people already on diabetes medication mostly do not take the glucose test. Survey weights were not used, so the NHANES figures describe the sample, not the US population.
6. SHAP explains the model, not the body. The what-if slider does not show cause and effect.
7. No clinician reviewed the wording and no user study was carried out.

### 5.12 Conclusion and future work

A simple calibrated logistic regression matched more complex models within the limits of this data, and its behaviour can be explained to a user in a few sentences. The most important finding is about trust: scores that look good inside one dataset can rank people well elsewhere while stating badly wrong percentages. Future work could recalibrate or retrain on a broader and larger population, offer inputs that people have more often (fasting glucose or HbA1c), test the wording with users and clinicians, and extend the report to follow the TRIPOD+AI checklist [15] fully.

<!-- pagebreak -->

## References

1. World Health Organization. Diabetes (fact sheet). https://www.who.int/news-room/fact-sheets/detail/diabetes (accessed 26 November 2026).
2. Smith JW, Everhart JE, Dickson WC, Knowler WC, Johannes RS. Using the ADAP learning algorithm to forecast the onset of diabetes mellitus. Proceedings of the Annual Symposium on Computer Application in Medical Care, 1988, 261-265. PMC2245318.
3. Pima Indians Diabetes Database, OpenML dataset 37. Original owner: National Institute of Diabetes and Digestive and Kidney Diseases; donor: V. Sigillito, 1990. https://www.openml.org/d/37
4. Kavakiotis I, Tsave O, Salifoglou A, Maglaveras N, Vlahavas I, Chouvarda I. Machine learning and data mining methods in diabetes research. Computational and Structural Biotechnology Journal, 2017, 15:104-116. https://doi.org/10.1016/j.csbj.2016.12.005
5. Maniruzzaman M, Kumar N, Menhazul Abedin M, Shaykhul Islam M, Suri HS, El-Baz AS, Suri JS. Comparative approaches for classification of diabetes mellitus data: machine learning paradigm. Computer Methods and Programs in Biomedicine, 2017, 152:23-34. https://doi.org/10.1016/j.cmpb.2017.09.004
6. Sisodia D, Sisodia DS. Prediction of diabetes using classification algorithms. Procedia Computer Science, 2018, 132:1578-1585. https://doi.org/10.1016/j.procs.2018.05.122
7. Hasan MK, Alam MA, Das D, Hossain E, Hasan M. Diabetes prediction using ensembling of different machine learning classifiers. IEEE Access, 2020, 8:76516-76531. https://doi.org/10.1109/ACCESS.2020.2989857
8. Chang V, Bailey J, Xu QA, Sun Z. Pima Indians diabetes mellitus classification based on machine learning (ML) algorithms. Neural Computing and Applications, 2023, 35(22):16157-16173. https://doi.org/10.1007/s00521-022-07049-z
9. Tasin I, Nabil TU, Islam S, Khan R. Diabetes prediction using machine learning and explainable AI techniques. Healthcare Technology Letters, 2023, 10(1-2):1-10. https://doi.org/10.1049/htl2.12039
10. Dinh A, Miertschin S, Young A, Mohanty SD. A data-driven approach to predicting diabetes and cardiovascular disease with machine learning. BMC Medical Informatics and Decision Making, 2019, 19:211. https://doi.org/10.1186/s12911-019-0918-5
11. Lundberg SM, Lee S-I. A unified approach to interpreting model predictions. Advances in Neural Information Processing Systems (NIPS), 2017. https://arxiv.org/abs/1705.07874
12. Kapoor S, Narayanan A. Leakage and the reproducibility crisis in machine-learning-based science. Patterns, 2023, 4(9):100804. https://doi.org/10.1016/j.patter.2023.100804
13. Niculescu-Mizil A, Caruana R. Predicting good probabilities with supervised learning. Proceedings of the 22nd International Conference on Machine Learning, 2005, 625-632. https://doi.org/10.1145/1102351.1102430
14. Van Calster B, McLernon DJ, van Smeden M, Wynants L, Steyerberg EW. Calibration: the Achilles heel of predictive analytics. BMC Medicine, 2019, 17:230. https://doi.org/10.1186/s12916-019-1466-7
15. Collins GS, Moons KGM, Dhiman P, et al. TRIPOD+AI statement: updated guidance for reporting clinical prediction models that use regression or machine learning methods. BMJ, 2024, 385:e078378. https://doi.org/10.1136/bmj-2023-078378
16. Breiman L. Random forests. Machine Learning, 2001, 45(1):5-32. https://doi.org/10.1023/A:1010933404324
17. Chen T, Guestrin C. XGBoost: a scalable tree boosting system. Proceedings of the 22nd ACM SIGKDD Conference, 2016, 785-794. https://doi.org/10.1145/2939672.2939785
18. Pedregosa F, Varoquaux G, Gramfort A, et al. Scikit-learn: machine learning in Python. Journal of Machine Learning Research, 2011, 12:2825-2830. https://jmlr.org/papers/v12/pedregosa11a.html
19. American Diabetes Association. 2. Classification and diagnosis of diabetes: Standards of Medical Care in Diabetes 2021. Diabetes Care, 2021, 44(Supplement 1):S15-S33. https://doi.org/10.2337/dc21-S002
20. Whelton PK, Carey RM, Aronow WS, et al. 2017 ACC/AHA guideline for the prevention, detection, evaluation, and management of high blood pressure in adults. Hypertension, 2018, 71(6):e13-e115. https://doi.org/10.1161/HYP.0000000000000065
21. World Health Organization. Obesity and overweight (fact sheet). https://www.who.int/news-room/fact-sheets/detail/obesity-and-overweight
22. Centers for Disease Control and Prevention, National Center for Health Statistics. NHANES questionnaires, datasets, and related documentation. https://wwwn.cdc.gov/nchs/nhanes/
