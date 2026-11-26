# Preparation guide

Start here. It tells you what to submit, what to understand and how to demo it.

## 1. What the brief asks and where it is

| Brief asks for | Where it is |
|---|---|
| PPT: motive, objective, implementation | Slides 2, 4 and 8 to 18 |
| PPT: input and output parameters, and why those | Slides 6, 7 and 8 |
| Report chapter 1: introduction | `02_report.md`, Chapter 1 |
| Report chapter 2: literature survey | Chapter 2 |
| Report chapter 3: objectives and research gaps (not more than 3) | Chapter 3, three gaps and three objectives |
| Report chapter 4: data collection, cleaning, parameter selection, tuning, explanation | Chapter 4 |
| Report chapter 5: how results were obtained, model comparison, app showcase | Chapter 5 |
| References | End of the report |
| Soft copies | `deliverables/` |

## 2. Before you submit

1. **Make it yours.** The brief says to build it yourself, in your own way. Treat the report and
   slides as drafts: rewrite them in your own words, and change anything you would not say.
2. **Understand every number you present.** If you cannot explain it, read section 4 below or cut it.
3. Fill in `[Name]`, `[Roll No]`, `[College]` and `[Guide]`.
4. Edit the markdown files first, then rebuild. Rebuilding **overwrites** the files in
   `deliverables/`, so edits made directly in Word or PowerPoint would be lost.

```bash
python scripts/build_docx.py
```

```bash
python scripts/build_pptx.py
```

5. Open both files and flip through every page. The report already has page numbers and a Contents
   page. In Word, right-click the table of contents and choose **Update Field** to fill in its page
   numbers.
6. Check whether your college has rules on declaring AI help, and follow them.

## 3. The project in simple words

**One minute.** Health numbers like glucose and BMI are hard to understand, and a risk score alone
does not say why. I built a web app where you type a few numbers and it tells you your diabetes risk
as "about N in 100", a Low, Moderate or High band, and how many points each number added or removed.
I compared nine models fairly, picked logistic regression, made its percentages honest through
calibration, and tested the idea on a much larger US survey. There it still ranked people well, but
the percentages were far too high, which shows a model must be adjusted before use on new people.

**The story in order.**

1. Got 768 records of Pima women with 8 measurements and a yes/no outcome.
2. Found impossible zeros (for example zero blood pressure) and treated them as missing.
3. Kept 154 people aside as a final exam. Did all choosing on the other 614.
4. Picked 6 inputs a person can realistically get.
5. Tuned 9 models using cross-validation.
6. Chose the simplest model that was as good as the best, within noise.
7. Calibrated it and chose a threshold that catches about 80% of cases.
8. Scored the 154 once: ROC-AUC 0.800, caught 78%.
9. Explained each prediction with SHAP and wrote it in sentences.
10. Checked on NHANES and reported the failure honestly.

## 4. Ideas you must be able to explain

| Idea | Plain meaning |
|---|---|
| Missing value | A measurement that was never taken. Here it was written as 0 |
| Imputation | Filling a gap with a sensible guess, here the training median |
| Pipeline | The steps (fill, scale, model) bundled so they are learned from training data only |
| Data leakage | Information the model should not have slips into training and fakes a high score |
| Train/test split | Learn on one part, examine on a part never seen |
| Cross-validation | Split training data into 5 parts, train on 4, check on the 5th, rotate, repeat |
| Hyperparameter | A setting chosen before training, such as tree depth |
| Randomised search | Try a set number of random settings and keep the best |
| ROC-AUC | Pick one person with and one without diabetes: how often is the first ranked higher? |
| Recall | Of those with diabetes, how many were caught |
| Specificity | Of those without it, how many were correctly left alone |
| Precision | Of those flagged, how many really had it |
| Threshold | The risk above which someone is flagged |
| Calibration | Making "30%" mean about 30 people in 100 |
| Brier score | Average squared error of the probability; lower is better |
| SHAP | A fair way to split one prediction into a share for each input |
| Confidence interval | The range a score could plausibly take with a different sample of people |
| External validation | Testing on data from a different source |

## 5. Numbers to remember

| Item | Value |
|---|---|
| Records | 768 (268 positive, 34.9%) |
| Train / test | 614 / 154 |
| Insulin missing | 48.7% |
| Inputs used | 6 of 8 |
| Models compared | 9, including a dummy baseline |
| Final model | Logistic regression, sigmoid calibration |
| Cross-validated ROC-AUC (final model, out-of-fold) | 0.841 |
| Test ROC-AUC | 0.800 (0.725 to 0.862) |
| Test recall / specificity / accuracy | 77.8% / 67.0% / 70.8% |
| Threshold | 0.287 |
| NHANES ROC-AUC, women / all adults | 0.898 / 0.905 |
| NHANES women: real rate / predicted | 3.7% / 32.2% |

Two similar-looking numbers: logistic regression scores 0.838 in the tuning table (average over 25
cross-validation folds) and 0.841 for the calibrated model's combined out-of-fold predictions. They
measure slightly different things.

## 6. Order of preparation

1. Run the app and try it (30 minutes).
2. Read section 3 and 4 of this guide until you can say them without looking.
3. Read the report once, Chapter 4 twice.
4. Rewrite the report in your own words.
5. Rebuild the slides, then practise aloud with the speaker notes (aim for 8 to 10 minutes).
6. Go through `03_viva_qa.md` and answer each question before reading the answer.

## 7. Demo script

Start the app from the project folder:

```bash
.venv/bin/streamlit run app/streamlit_app.py --server.address localhost
```

| Step | Type in | You should see | Say |
|---|---|---|---|
| 1 | Glucose 165, BMI 34.5, age 48, pregnancies 4, BP 86 | High, 75 in 100 | Glucose adds about 34 points; it is the main reason |
| 2 | Glucose 90, BMI 22, age 24, pregnancies 0, BP 70 | Low, 3 in 100 | Low glucose and BMI pull the risk down |
| 3 | Glucose 140, BMI 28, age 35, other boxes empty | Moderate, 33 in 100 | Blank boxes are filled with typical values and never blamed |
| 4 | Glucose 250, BMI 38.3, age 90, BP 95 | High, 99 in 100, urgent notice, warnings | The app says when it is outside what it learned |
| 5 | In the what-if box, move the glucose slider | The estimate changes | This shows model behaviour, not proven cause |

Reload the page between cases so old values are cleared. In case 3, BMI 28 **lowers** the risk even
though it is "overweight": the comparison is with the study group, whose median BMI is 32.4.

If the live demo fails, use slides 20 and 21 or the screenshots in `reports/figures/`.

## 8. Do not claim

- That the app diagnoses diabetes. It does not.
- That it predicts diabetes "within so many years". No time window was verified for this project.
- That it works for everyone. It learned from one narrow group of women.
- That NHANES shows the model is better. The outcome and population differ.
- That the explanations are medical causes. They describe the model.
- That users find it easy to understand. No user study was done.
- That the tuned cross-validation scores are unbiased. They are slightly optimistic.

## 9. Final checklist

- [ ] Placeholders filled
- [ ] Report and slides rewritten in your own words
- [ ] Both files rebuilt, opened and checked page by page
- [ ] App runs on the laptop you will present from
- [ ] All five demo cases tried
- [ ] Viva questions practised
- [ ] Soft copies named the way your college wants
