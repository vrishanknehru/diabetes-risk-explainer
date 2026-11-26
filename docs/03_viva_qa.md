# Viva questions and answers

Cover the answer, say yours aloud, then compare. Short answers are better than long ones.

## The idea

**1. What does your project do?**
It takes a few health numbers and gives a diabetes risk in plain English, with how much each number
raised or lowered it.

**2. What is new here? Diabetes prediction has been done many times.**
I do not claim a new algorithm. The focus is on per-person explanations in plain language, an honest
evaluation (no leakage, calibration, intervals) and an outside check that reports where the model
fails.

**3. Is it a medical device? Can it diagnose?**
No. It is an educational project. Diagnosis needs proper tests and a doctor.

## Data

**4. Which data did you use and why?**
The Pima Indians Diabetes dataset (768 women, 8 inputs) for training and testing, because it is
public, well studied and has the measurements I need. NHANES 2005 to 2016 as an independent check.

**5. What are the weaknesses of the Pima data?**
It is small, has only adult women from one community, has many missing values, and is old.

**6. How did you find missing values if the notes say there are none?**
Zero glucose, blood pressure, skin thickness, insulin or BMI is impossible for a living person, so
those zeros stand for "not measured".

**7. Why not delete rows with missing values?**
Insulin alone is missing in 48.7% of rows. Deleting them would throw away about half the data.

**8. Why median filling?**
It is simple and robust to extreme values. KNN and iterative filling improved the average ROC-AUC by
less than 0.005, my limit for choosing something more complex.

**9. Why standardise the inputs?**
They have very different scales. Standardising helps logistic regression, SVM and KNN treat them
fairly.

**10. What is data leakage? Give your example.**
Information that would not be available at prediction time influences training. Filling gaps with the
median of each outcome class pushed the random forest from 0.834 to 0.940, which is false.

**11. How did you prevent it?**
Filling and scaling sit inside the pipeline, so they are learned from each training fold only. The
test set was not used for any choice.

## Parameters

**12. What are the inputs and why those?**
Glucose, BMI and age (required); pregnancies, diastolic blood pressure and insulin (optional). They
are measurements a person can realistically obtain, and together they lose only 0.005 ROC-AUC
compared with all eight.

**13. Why drop skin thickness and pedigree function?**
Skin thickness needs calipers and is 29.6% missing. A user cannot calculate the pedigree score.

**14. Blood pressure barely matters. Why keep it?**
You are right that it adds almost nothing here (about 0.05 points on average). It was part of the
fixed friendly set and is a familiar number, but removing it would be a reasonable simplification.
This does not mean blood pressure is unimportant for health.

**15. How did you rank the inputs?**
Mutual information, permutation importance and removing one input at a time. All three put glucose
first.

**16. What are the outputs?**
Probability, band, points per input, one sentence per input, next steps and warnings.

## Models and tuning

**17. Which models did you compare?**
Dummy baseline, logistic regression, Naive Bayes, decision tree, KNN, SVM, random forest, gradient
boosting and XGBoost.

**18. How does logistic regression work?**
It adds up the standardised inputs with weights and squeezes the total into 0 to 1:
p = 1 / (1 + exp(-(b0 + b1 x1 + ... + bn xn))). Glucose has the largest weight (0.94), then BMI
(0.59).

**19. What is the difference between random forest and gradient boosting?**
A random forest builds many trees independently on random samples and averages them. Boosting builds
trees one after another, each correcting the errors of the ones before.

**20. How did you tune hyperparameters?**
Randomised search scored by ROC-AUC with stratified 5-fold cross-validation repeated 5 times.

**21. What did tuning find for logistic regression?**
C = 0.075 and no class weighting. C below 1 means stronger regularisation, which keeps weights small
and reduces overfitting.

**22. Why logistic regression when SVM scored higher?**
SVM was 0.840 and logistic regression 0.838. The difference is smaller than one standard error, so I
took the simpler model, which is easier to explain.

**23. XGBoost and others beat it on the test set. Why not use them?**
Choosing by test score would make the test score unfair. The test set has only 154 people and the
interval (0.725 to 0.862) is much wider than the differences.

**24. Are your cross-validation scores biased?**
Slightly optimistic, because the same folds chose the settings and reported the score. Nested
cross-validation would remove that. The untouched test set is my cleaner check.

## Evaluation

**25. Why ROC-AUC and not accuracy?**
Predicting "no diabetes" for everyone already gives 64.9% accuracy while catching nobody. ROC-AUC
judges ranking across all thresholds.

**26. Your accuracy is only 70.8%. Is that good?**
I lowered the threshold to catch more cases, which costs some accuracy. At 0.5 it is 72.1% but misses
23 cases instead of 12.

**27. How did you choose 0.287?**
It is the highest threshold that still caught at least 80% of positive cases in cross-validated
training predictions. On test it caught 77.8%.

**28. What is calibration and why did you do it?**
It makes predicted probabilities match observed frequencies, so a stated percentage can be believed.
I used sigmoid (Platt) calibration, which had the lowest Brier score, though only just.

**29. Did you overfit?**
Cross-validated ROC-AUC was 0.841 and test 0.800. The training figure falls inside the test interval,
so there is no clear sign of serious overfitting, but the test set is too small to rule it out.

**30. What is a bootstrap confidence interval?**
Resample the test people with replacement many times (2,000), recompute the score each time and take
the middle 95%.

## Explanation

**31. What is SHAP?**
A method from game theory that splits the difference between a typical prediction and yours into a fair
share for each input.

**32. Do the numbers add up?**
Yes: typical risk plus all contributions equals your risk. An automated test checks it.

**33. Why does an overweight BMI of 28 lower the risk?**
The comparison is with the study group, whose median BMI is 32.4. Relative to them, 28 is low. The app
also shows that WHO calls 28 overweight.

**34. Is the explanation written by a language model?**
No. Fixed rules turn the numbers into sentences, so the same input gives the same text.

**35. What happens if a box is left blank?**
The pipeline fills it with the training median, and it is never listed as a reason.

## NHANES

**36. Why is ROC-AUC higher on NHANES than on Pima?**
Probably because the groups and outcomes differ. The NHANES outcome uses HbA1c, which moves closely
with glucose, and glucose alone already scores 0.878 there for women. It is not proof of a better
model.

**37. Why is precision so low there?**
Only 3.7% of NHANES women had diabetes, so even a modest false alarm rate swamps the true cases.

**38. Why were the percentages so wrong?**
The model learned where about 35% had diabetes. On a group with 3.7% it still predicts about 32% on
average. It needs recalibration on local data.

**39. Why a second model with five inputs? Why is its threshold 0.285?**
NHANES insulin is fasting, not 2-hour, so I could not use it. The five-input model is a separate
model with its own threshold, 0.285; the app's six-input model uses 0.287.

**40. Why not use 2-hour glucose in the NHANES outcome?**
It is also a model input. Using it to define the answer would be leakage.

## App and wrap-up

**41. Why Streamlit?**
It builds a working web interface in Python, so the same code that made the model serves it.

**42. What about privacy?**
The app does not save anything the user types.

**43. What are the main limitations?**
Small narrow training data, missing insulin, a glucose test most people do not have, explanations
that are not causal, and no clinician or user testing.

**44. What would you do next?**
Train or recalibrate on a broader population, accept fasting glucose or HbA1c, test the wording with
users and clinicians, and use nested cross-validation.

**45. How can someone reproduce your results?**
Pinned package versions, a fixed seed (42), a download script with checksums and one command per
step, listed in the README.
