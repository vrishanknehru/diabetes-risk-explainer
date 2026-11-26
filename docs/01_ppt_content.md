# Slide content

This file is the source of the slide deck. Edit it, then run `python scripts/build_pptx.py` to
rebuild `deliverables/Diabetes_Risk_PPT.pptx`. Each `## Slide` heading is one slide; the text after
`Notes:` goes into the speaker notes. A line starting with `>` becomes the highlighted takeaway.

## Slide 1: Plain-English Diabetes Risk Explainer

<!-- title -->

A few health numbers in, your diabetes risk out, with the reasons

[Name] ([Roll No])

Guide: [Guide]

[College]

Notes:
Good morning. My project is a web app that takes a few health numbers and tells a person their diabetes risk in plain English, including why.

## Slide 2: Motive

- 830 million people were living with diabetes in 2022, up from 200 million in 1990 (WHO)
- 14% of adults aged 18+ had diabetes in 2022, twice the 7% of 1990
- Type 2 symptoms can be mild and take years to be noticed
- Healthy diet, activity and normal weight can prevent or delay type 2 diabetes

> Early awareness matters, but most people cannot read their own numbers.

Notes:
Diabetes is common and often silent. The numbers that signal it, such as glucose and BMI, are on many health reports, but most people do not know what they mean.

## Slide 3: The problem

- Glucose, BMI and insulin mean little without medical training
- A bare score is a black box: "62%" does not say what is causing it
- A useful tool should answer four questions
    - How high is my risk?
    - Which numbers pushed it up or down?
    - What can I look at next?
    - How far can I trust this?

Notes:
The gap is not only prediction. It is explanation. These four questions shaped every design choice.

## Slide 4: Research gaps and objectives

| Gap seen in the surveyed work | Objective |
|---|---|
| Scores without plain-language reasons for the individual | O1: web app with risk and per-input reasons in plain English |
| Evaluation that stops at accuracy; leakage and calibration risks | O2: leakage-safe tuning and calibrated probabilities with intervals |
| Little testing outside the training dataset | O3: check the approach on NHANES and report where it fails |

Notes:
Three gaps, one objective for each. These come from the studies I surveyed, so I do not claim nobody has ever addressed them.

## Slide 5: Dataset

- Training and testing: Pima Indians Diabetes (OpenML 37)
    - 768 women aged 21+ of Pima Indian heritage, 8 inputs, 1 outcome
    - 268 (34.9%) had signs of diabetes by WHO criteria
    - Split 614 train and 154 test, same class mix, seed 42
- Outside check: NHANES 2005 to 2016 (US CDC)
    - 42 files across six survey cycles
    - 10,625 adults, 5,351 of them women

![Class balance](../reports/figures/eda_class_balance.png)

Notes:
Pima is a well known benchmark but small and from one narrow group. That is why I added NHANES as an independent check.

## Slide 6: Input parameters and why

| Input | Required | Why this one |
|---|---|---|
| 2-hour glucose (mg/dL) | Yes | Strongest input in all three ranking methods |
| BMI (kg/m²) | Yes | Second strongest; can change over time |
| Age (years) | Yes | Third strongest; everyone knows it |
| Pregnancies | No | Small useful signal; no test needed |
| Diastolic blood pressure (mm Hg) | No | Commonly measured; adds very little here |
| 2-hour insulin (µU/mL) | No | Related to outcome but often unavailable |

> Left out: skin fold thickness (needs calipers, 29.6% missing) and pedigree score (unknown to users).

Notes:
Two rules guided the choice: the input should carry signal, and an ordinary person should be able to provide it. Glucose here means the 2-hour value from a glucose tolerance test, not fasting sugar.

## Slide 7: Output parameters and why

| Output | Why |
|---|---|
| Risk as "about N in 100" | Easier to picture than a decimal |
| Low, Moderate or High band | Says what to do without reading a number |
| Points added or removed by each input | Answers "why" |
| One sentence per input with reference range | Puts each number in context |
| Suggested next steps | Separates what can change from what cannot |
| Warnings | Very high glucose, unusual values, blank boxes |

> Bands: Low below 28.7%, Moderate 28.7% to below 60%, High from 60%.

Notes:
The model gives only a probability. Everything else is built around it so that a person can act on it. The 60 percent line is my presentation choice, not a clinical standard.

## Slide 8: How the choice of inputs was tested

| Input set (cross-validated ROC-AUC) | Logistic regression | Random forest |
|---|---|---|
| All 8 inputs | 0.842 | 0.834 |
| 6 user-friendly inputs (chosen) | 0.837 | 0.831 |
| 5 inputs shared with NHANES | 0.838 | 0.832 |
| Glucose, BMI, age | 0.836 | 0.829 |
| Glucose only | 0.798 | 0.742 |

> Rule set in advance: use the 6 friendly inputs if they lose no more than 0.01. They lose 0.005.

Notes:
I ranked inputs using mutual information, permutation importance and removal of one input at a time, then compared whole sets. The rule was fixed before seeing the result.

## Slide 9: Data cleaning

- Zeros in glucose, BP, skin fold, insulin and BMI are impossible, so they are missing values
- Missing: insulin 48.7%, skin fold 29.6%, BP 4.6%, BMI 1.4%, glucose 0.7%
- Median, k-nearest neighbour and iterative filling compared: gain under 0.005, so median kept
- Filling and scaling happen inside the pipeline, learned from training folds only

![Missing values](../reports/figures/eda_missing.png)

Notes:
The dataset notes say there are no missing values, but a person cannot have zero blood pressure. Treating those zeros as real would mislead the model.

## Slide 10: Why leakage matters

- Wrong way: fill gaps with the median of each outcome class before splitting
- This lets the answer slip into the inputs

| Practice (random forest) | Cross-validated ROC-AUC |
|---|---|
| Filling inside the pipeline (correct) | 0.834 |
| Class-wise median before splitting (leaky) | 0.940 |

> A big jump that is completely false: for a new person the outcome is unknown.

Notes:
This was a demonstration only. It shows why a very high score on this dataset should be questioned before it is admired.

## Slide 11: What the data shows

![Distributions](../reports/figures/eda_distributions.png)

> Median glucose is 140 with diabetes and 107 without; median BMI is 34.3 and 30.1.

Notes:
People with diabetes tend to have higher glucose, BMI and age, but the groups overlap, so no single number can separate them.

## Slide 12: Implementation

1. Download data and record checksums
2. Mark missing values and split 80/20
3. Explore the data
4. Compare filling methods and input sets
5. Tune 9 models with repeated 5-fold cross-validation
6. Pick the winner, calibrate, set the threshold
7. Score the untouched test set
8. Check on NHANES
9. Explain with SHAP and serve with Streamlit

> Python, scikit-learn, XGBoost, SHAP, Streamlit; 47 automated tests.

Notes:
Every step is a script that saves its output, so every number in my report can be traced to a file.

## Slide 13: Models and hyperparameter tuning

| Model | Default | Tuned | Combinations tried |
|---|---|---|---|
| Logistic Regression | 0.837 | 0.838 | 40 |
| Naive Bayes | 0.827 | 0.827 | 25 |
| Decision Tree | 0.684 | 0.816 | 60 |
| K-Nearest Neighbours | 0.798 | 0.836 | 50 |
| SVM (RBF) | 0.820 | 0.840 | 50 |
| Random Forest | 0.816 | 0.836 | 30 |
| Gradient Boosting | 0.801 | 0.835 | 40 |
| XGBoost | 0.787 | 0.839 | 50 |

> Randomised search, scored by ROC-AUC with 5-fold cross-validation repeated 5 times. A dummy baseline scores 0.5.

Notes:
Tuning matters a lot for flexible models such as the decision tree. After tuning, the top models are very close together.

## Slide 14: Choosing the winner

- Highest mean score: SVM, 0.840
- One standard error below it: 0.826
- Simplest model above that line: logistic regression, 0.838

![Model comparison](../reports/figures/results_model_comparison.png)

> When models are within noise of each other, take the simpler one.

Notes:
This is the one-standard-error rule. On the test set some other models score slightly higher, but the test set is small and I did not use it to choose.

## Slide 15: Test set comparison

| Model | Accuracy | Recall | F1 | ROC-AUC |
|---|---|---|---|---|
| Dummy | 0.649 | 0.000 | 0.000 | 0.500 |
| Logistic Regression | 0.701 | 0.500 | 0.540 | 0.801 |
| Naive Bayes | 0.675 | 0.574 | 0.554 | 0.758 |
| Decision Tree | 0.740 | 0.556 | 0.600 | 0.821 |
| K-Nearest Neighbours | 0.760 | 0.593 | 0.634 | 0.808 |
| SVM (RBF) | 0.721 | 0.463 | 0.538 | 0.813 |
| Random Forest | 0.753 | 0.556 | 0.612 | 0.816 |
| Gradient Boosting | 0.760 | 0.815 | 0.704 | 0.819 |
| XGBoost | 0.740 | 0.796 | 0.683 | 0.820 |

> Default decision rules. The final model's 95% interval (0.725 to 0.862) is far wider than the gaps between the top models.

Notes:
I report this honestly. Logistic regression is not the highest on test. Gradient boosting and XGBoost show higher recall here partly because they were tuned with extra weight on the positive class.

## Slide 16: Final model

- Logistic regression with sigmoid calibration
- Flag at 28.7% risk, chosen to catch at least 80% in training
- Test: ROC-AUC 0.800, recall 77.8%, specificity 67.0%, accuracy 70.8%
- Caught 42 of 54 people with diabetes; 33 false alarms among 100 without

![Confusion matrix](../reports/figures/results_confusion_matrix.png)

> For screening, missing a case costs more than a false alarm.

Notes:
At a 50 percent threshold accuracy would be a little higher, 72.1 percent, but 23 cases would be missed instead of 12.

## Slide 17: Can the percentage be trusted?

![Calibration](../reports/figures/results_calibration.png)

| Band (test set) | People | Had diabetes |
|---|---|---|
| Low | 79 | 15.2% |
| Moderate | 39 | 46.2% |
| High | 36 | 66.7% |

> Calibration means that among people told "30%", about 30 in 100 should have diabetes.

Notes:
Sigmoid calibration had the lowest Brier score, only slightly better than no calibration. The share of people with diabetes rises clearly from the low band to the high band.

## Slide 18: Explaining each result

- SHAP shares the gap between a typical risk and your risk fairly among your inputs
- All input combinations are checked, so the values are exact
- Typical risk + all contributions = your risk
- Blank boxes are never listed as a reason
- Fixed rules turn numbers into sentences, with ADA, WHO and ACC/AHA ranges

![SHAP importance](../reports/figures/results_shap_importance.png)

> Average effect: glucose 16.3 points, BMI 9.0, pregnancies 4.7, age 2.6.

Notes:
For example, a person with typical risk 34 percent and glucose adding 34 points, age 4 and BMI 3, ends at about 75 percent.

## Slide 19: Check on NHANES

| Group | People | ROC-AUC | Had diabetes | Average predicted | Precision |
|---|---|---|---|---|---|
| Pima test | 154 | 0.802 | 35.1% | 35.8% | 56.2% |
| NHANES women | 5,351 | 0.898 | 3.7% | 32.2% | 8.4% |
| NHANES adults | 10,625 | 0.905 | 4.0% | 29.6% | 10.0% |

> Ranking transferred well. Percentages did not: they were far too high.

Notes:
This model uses five shared inputs. The NHANES outcome uses HbA1c, which tracks glucose closely, so the higher score is not proof of a better model. Before real use on another population the model must be recalibrated.

## Slide 20: App showcase

![Input form](../reports/figures/app_form.png)

![High risk result](../reports/figures/app_result_high.png)

> Enter numbers, get the risk, the band and the reasons.

Notes:
I will now run the app live. If that fails, these screenshots show the same flow.

## Slide 21: App showcase: next steps and safety

![Next steps and what-if](../reports/figures/app_actions.png)

![Urgent notice](../reports/figures/app_result_urgent.png)

> Next steps, a what-if slider, an urgent notice and warnings for unusual values.

Notes:
The app tells the user what to look at, and it warns them when a value is outside what the model learned from. Nothing they type is saved.

## Slide 22: Limitations and future work

- Small training set from one narrow group of women
- Almost half the insulin values are missing
- The 2-hour glucose test is not something most people have
- Explanations describe the model, not cause and effect in the body
- No clinician review or user study yet
- Next: recalibrate on broader data, accept fasting glucose or HbA1c, test wording with users

Notes:
This is an educational project and not a medical device.

## Slide 23: Conclusion

- O1 met: risk and reasons in plain English, not yet tested with users
- O2 met: 9 models, leakage-safe, calibrated, with intervals
- O3 tested: ranking transferred, percentages did not
- A simple model was as good as complex ones within the limits of this data

> A score is useful only when people can understand it and know how far to trust it.

Notes:
The main lesson is about trust. A model can rank people well and still state wrong percentages for a different population.

## Slide 24: References

<!-- references -->

- Smith et al. Using the ADAP learning algorithm to forecast the onset of diabetes mellitus. Proc. Symp. Comput. Appl. Med. Care, 1988
- Pima Indians Diabetes, OpenML dataset 37
- CDC NCHS. National Health and Nutrition Examination Survey data
- World Health Organization. Diabetes, and Obesity and overweight (fact sheets)
- Maniruzzaman et al. Computer Methods and Programs in Biomedicine, 2017
- Sisodia and Sisodia. Procedia Computer Science, 2018
- Hasan et al. IEEE Access, 2020
- Dinh et al. BMC Medical Informatics and Decision Making, 2019
- Tasin et al. Healthcare Technology Letters, 2023
- Lundberg and Lee. A unified approach to interpreting model predictions. NIPS, 2017
- Kapoor and Narayanan. Patterns, 2023
- Niculescu-Mizil and Caruana. ICML, 2005
- Van Calster et al. BMC Medicine, 2019
- Pedregosa et al. Scikit-learn. Journal of Machine Learning Research, 2011
- American Diabetes Association. Standards of Care, section 2. Diabetes Care, 2021
- Whelton et al. 2017 ACC/AHA blood pressure guideline. Hypertension, 2018

Notes:
The full reference list with links is in the report.

## Slide 25: Thank you

<!-- title -->

Questions?

Notes:
Thank you. I am happy to take questions.
