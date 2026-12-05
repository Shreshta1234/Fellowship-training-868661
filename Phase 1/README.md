# Phase 1



ML FUNDAMENTALS FOR AGRICULTURE: DATA SPLITS, REGRESSION, CLASSIFICATION AND REGULARISATION

Hands on Google Colab exercises on crop and soil data. They start with splitting data and basic statistics in pure NumPy, then build linear regression from scratch with gradient descent, then train a logistic regression classifier, and finally control overfitting with L2 regularisation and cross validation.

ENVIRONMENT

Platform: Google Colab
Hardware: A free CPU runtime is enough for these days.
Language: Python 3

DAYS COVERED

Day 1 Foundations of ML and math essentials
Day 2 Regression models and optimization
Day 3 Classification fundamentals
Day 4 Model evaluation and regularization


LIBRARIES USED DAYWISE

Day 1 Foundations of ML and Math Essentials
numpy shuffles the rows with a random permutation, splits the data 80 and 20 in pure NumPy, and computes the mean, variance and standard deviation.
pandas reads the Kaggle Crop Yield Prediction CSV file and picks the rainfall and yield columns.

Day 2 Regression Models and Optimization
numpy builds linear regression from scratch with the manual gradient descent loop and the mean squared error.
matplotlib plots the loss curve and the fitted line.
pandas reads the Kaggle Crop Yield Prediction CSV file.

Day 3 Classification Fundamentals
sklearn LogisticRegression trains the Needs Water classifier.
sklearn confusion matrix shows the correct and wrong predictions for each class.
sklearn roc auc score measures how well the model ranks dry fields above wet fields.
sklearn train test split splits the data into train and test sets.
sklearn StandardScaler scales the features.
pandas reads the Kaggle Crop Recommendation CSV file.
numpy creates the Needs Water label from the soil and weather columns.

Day 4 Model Evaluation and Regularization
numpy adds the manual L2 penalty to the Day 2 gradient descent model.
sklearn Ridge is linear regression with an L2 penalty.
sklearn GridSearchCV tries the candidate alpha values with cross validation and picks the best one.
sklearn train test split keeps the final test set separate from the tuning.
sklearn metrics, such as F1 score, judge the models.
matplotlib plots how the error changes with alpha.
pandas reads the Kaggle Crop Yield Prediction CSV file.


DATASETS USED

Day 1: Kaggle Crop Yield Prediction, with rainfall, fertiliser and year as features and yield in tonnes per hectare as the label. Purpose is to split 80 and 20 and compute the mean, variance and standard deviation.
Day 2: Kaggle Crop Yield Prediction, using nitrogen in kilograms per hectare against yield. Purpose is to fit a straight line with gradient descent.
Day 3: Kaggle Crop Recommendation with N, P, K, pH and rainfall. Purpose is to predict a Yes or No label called Needs Water.
Day 4: Kaggle Crop Yield Prediction with added noise in the weather data. Purpose is to find the best alpha for Ridge.


DAY 1: FOUNDATIONS OF ML AND MATH ESSENTIALS

Concept: Supervised learning learns a mapping from inputs, called features, to known answers, called labels. We hold data back for validation and testing so the score reflects unseen seasons, not memorised ones. Variance and standard deviation show how spread out the yields are.

Agriculture example: Features are rainfall, fertiliser and year, and the label is yield in tonnes per hectare. Shuffle 200 farm season rows, train on 160, test on 40, and report the mean yield with its standard deviation.

Important commands:
1. np.random.default rng of 0 and permutation. Shuffles the row numbers with a fixed seed, so the split is the same every time.
2. cut equals int of 0.8 times the length. Finds where the 80 percent training part ends.
3. tr and te equal the shuffled indices before and after the cut. The training and test row numbers.
4. y of tr mean. The average yield of the training data.
5. y of tr var. The variance, which is how spread out the yields are.
6. y of tr std. The standard deviation, which is the square root of the variance and has the same unit as yield.

Watch out: If you predict future seasons, split by year instead of shuffling blindly.


DAY 2: REGRESSION MODELS AND OPTIMIZATION

Concept: Linear regression fits a line, y equals w times x plus b. Mean squared error measures how far the predictions sit from reality. Gradient descent nudges w and b downhill on the error surface, and the learning rate is the size of each nudge.

Agriculture example: Nitrogen in kilograms per hectare against yield. If the learned slope is 0.02 tonnes per hectare for each kilogram, adding 50 kilograms of nitrogen is expected to add about 1 tonne per hectare, within the range of your data.

Important commands:
1. w and b set to 0.0 and lr set to 0.01. The starting values and the learning rate.
2. err equals w times x plus b minus y. The error of every prediction.
3. w minus equals lr times 2 times the mean of err times x. The gradient step for w.
4. b minus equals lr times 2 times the mean of err. The gradient step for b.
5. loss equals the mean of err squared. The mean squared error, stored in a list every epoch.
6. A for loop of 500 epochs. Repeats the update again and again.
7. plt.plot of the loss list. The loss curve, which should go down and flatten.
8. Scaling x first. Keeps the gradient steps stable.

Watch out: Too high a learning rate makes the loss bounce or explode, and too low a rate crawls. Scale features first.


DAY 3: CLASSIFICATION FUNDAMENTALS

Concept: Logistic regression turns a weighted sum of features into a probability with the sigmoid, then a threshold, 0.5 by default, makes the Yes or No call. Cross entropy punishes confident wrong answers heavily.

Agriculture example: Soil moisture 18 percent, 34 degrees Celsius and 40 percent humidity give a probability of needing water of 0.87, so irrigate. Lowering the threshold catches more dry fields at the cost of extra watering.

Important commands:
1. LogisticRegression fit of Xtr and ytr. Trains the classifier.
2. predict of Xte. Gives the Yes or No call for each test row.
3. confusion matrix of yte and the predictions. Shows true negatives, false positives, false negatives and true positives.
4. predict proba of Xte, column 1. The probability of the Yes class, which is Needs Water.
5. roc auc score of yte and the probabilities. A score of 1 is perfect and 0.5 is no better than guessing.
6. Changing the threshold from 0.5. Trades missed dry fields against extra watering.

Watch out: Accuracy alone misleads. Read the confusion matrix and the ROC AUC.


DAY 4: MODEL EVALUATION AND REGULARIZATION

Concept: Overfitting means memorising noise, and underfitting means missing the pattern. L2 shrinks all weights smoothly, while L1 can zero some out. F1 combines precision and recall. GridSearchCV tries candidate alpha values with cross validation.

Agriculture example: One odd drought year drags an unregularised yield model around. Ridge with alpha chosen by GridSearchCV gives steadier predictions on the next season.

Important commands:
1. Adding an L2 term to the Day 2 gradient. The step for w becomes the usual gradient plus 2 times lambda times w, which pulls w towards zero.
2. Ridge. Linear regression with an L2 penalty.
3. GridSearchCV with Ridge and a dictionary of alpha values 0.01, 0.1, 1, 10 and 100. Tries each alpha.
4. cv equals 5. Splits the training data into 5 folds and tests each alpha on every fold.
5. fit of Xtr and ytr. Runs the search on the training data only.
6. best params. Shows the alpha that scored best.
7. Scoring the final model on the test set once. Gives an honest result.

Watch out: Tune on validation folds, never on the final test set.


HOW THE DAYS CONNECT

Day 1 shows how to split data and measure spread, which every later day depends on. Day 2 builds the first model, linear regression, with gradient descent by hand. Day 3 moves from predicting a number to predicting a Yes or No class. Day 4 fixes overfitting in the Day 2 model with L2 regularisation and picks alpha with cross validation. The PyTorch days then start in Day 5 with tensors and autograd, which replace the hand written gradients from Day 2.


HOW TO RUN

1. Open Google Colab. A free CPU runtime is enough, so no GPU setting is needed.
2. Run each day's code in order.
3. Download the Kaggle Crop Yield Prediction CSV for Days 1, 2 and 4, and the Crop Recommendation CSV for Day 3, upload them to Colab and load them with pandas.
4. If you use simulated data instead, make sure the rainfall, nitrogen and yield columns are numbers.


SKILLS PRACTISED

Supervised learning, train and test splits in pure NumPy, mean, variance and standard deviation, linear regression from scratch, gradient descent and learning rate, mean squared error, loss curves, logistic regression, sigmoid and threshold, confusion matrix and ROC AUC, overfitting and underfitting, L1 and L2 regularisation, Ridge regression, F1 score, and GridSearchCV with cross validation
