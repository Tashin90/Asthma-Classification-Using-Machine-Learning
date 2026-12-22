# Asthma Classification Using Machine Learning

How can a classifier reach **94.78% accuracy** and still miss every asthma case? We compared three models in R on the same 479 test records. Two models predicted “No Asthma” for every record. The third flagged 19 records, all false positives.

## Research paper

**A Comparative Study of Machine Learning Models for Asthma Classification Under Class Imbalance**

We wrote an IEEE-style research paper covering related studies, preprocessing, exploratory analysis, model training and evaluation. The paper also examines how well the models rank positive records before classification.

**Request a copy** — Please send [Tashin90](https://github.com/Tashin90) a private message (inbox) through a contact channel listed on the profile or contact any author directly. We will share the full paper on request.

## Dataset and preparation

[Asthma Disease Dataset](https://doi.org/10.34740/KAGGLE/DSV/8669080) by R. El Kharoua, Kaggle, 2024.

The [CSV](asthma_disease_data.csv) contains 2,392 records and 29 columns. The target is the recorded diagnosis, coded as 0 for No Asthma and 1 for Asthma. The 26 predictors include demographics, lifestyle, environmental exposures, family history, symptoms and lung function.

| Split | No Asthma | Asthma | Total |
|---|---:|---:|---:|
| Training | 1,814 | 99 | 1,913 |
| Testing | 454 | 25 | 479 |
| Total | 2,268 | 124 | 2,392 |

The [R script](Asthma.R) checks for missing values and duplicates, removes incomplete and duplicate rows, drops `PatientID` and `DoctorInCharge`, and converts the diagnosis to a factor. It explores class counts, age, gender, BMI and correlations. The stratified 80/20 split preserves the positive class proportion of about 5.2%. Logistic regression and the neural network use training means and standard deviations to scale both partitions.

## Models and diagrams

### 1. Logistic regression

A binomial generalized linear model combines all 26 predictors into a score. The sigmoid curve converts that score to a probability. The script predicts asthma at probabilities of 0.50 or higher.

![Logistic response curve with the decision threshold at 0.50](figures/lr.png)

### 2. Multi-layer perceptron

The network has 26 inputs, one hidden layer of five neurons and one output. We trained it with R's `nnet` package using seed 123, weight decay 0.01 and a maximum of 500 iterations. Blue connections indicate positive weights and red connections indicate negative weights. Line thickness represents weight magnitude.

![Trained neural network with 26 labeled inputs, five hidden units and bias connections](figures/net.png)

### 3. Naive Bayes

The classifier combines class frequencies with evidence from each predictor under a conditional independence assumption. It uses Gaussian densities for numeric features and category frequencies with Laplace smoothing of 1 for coded features. The script treats predictors with at most five distinct training values as categorical.

![Naive Bayes model combining numeric and categorical evidence](figures/bayes.png)

## Test results

Asthma is the positive class. TN and TP count correct negative and positive predictions. FP counts false alarms and FN counts missed asthma cases.

| Model | TN | FP | FN | TP | Accuracy | Recall | F1 |
|---|---:|---:|---:|---:|---:|---:|---:|
| Logistic regression | 454 | 0 | 25 | 0 | 94.78% | 0% | 0% |
| Multi-layer perceptron | 435 | 19 | 25 | 0 | 90.81% | 0% | 0% |
| Naive Bayes | 454 | 0 | 25 | 0 | 94.78% | 0% | 0% |

Always predicting the majority class gets 454 of 479 records right. Logistic regression and Naive Bayes matched that baseline. Their precision is undefined because they made no positive predictions. The script displays zero in this case. The perceptron's precision was 0 out of 19.

**Limitations.** This experiment used one split with only 25 positive test records. None of the models identified a positive case at the evaluated decision rules. These results do not support clinical use.

## Run in RStudio

1. Download the repository and open `Asthma.R` in RStudio.
2. Set the working directory to the project folder. The script installs missing packages on the first run, which requires internet access.
3. Run the script and select `asthma_disease_data.csv` when prompted. Run the plot and table expressions interactively to inspect each result.
4. Find `Updated_Asthma_Dataset.csv` in the working directory. Review the model diagrams and comparison table in **Plots** and the confusion matrices in **Console**.

## Authors

Md. Naimul Haque Tashin · Rahul Roy · Argho Dey · MD Woasi Afzal Tonmoy

Department of Computer Science, American International University-Bangladesh (AIUB)  
Course instructor — Supta Richard Philip
