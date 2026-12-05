# Phase 2


DEEP LEARNING FOR AGRICULTURE: TENSORS, MLPs, REGULARISATION AND DATA LOADING

Hands on Google Colab exercises on tabular farm data. They start with PyTorch tensors and autograd on a nitrogen and yield regression, then build a Multi Layer Perceptron on simulated soil data, make training steadier with Dropout and Batch Normalisation, and finally feed data in mini batches with a custom Dataset and DataLoader.

ENVIRONMENT

Platform: Google Colab
Hardware: T4 GPU. Set it with Runtime, then Change runtime type, then T4 GPU.
Language: Python 3

DAYS COVERED

Day 5 Tensors and autograd, porting the Day 2 regression to PyTorch
Day 6 Multi Layer Perceptron for soil type classification
Day 7 Adam, Dropout and Batch Normalisation
Day 8 Custom Dataset and DataLoader


LIBRARIES USED DAYWISE

Day 5 Tensors and Autograd
torch is the main library. It makes tensors, moves them to the GPU, records operations with autograd and fills gradients with loss backward.
numpy holds the original nitrogen and yield arrays from Day 2 before they are converted to tensors.
matplotlib plots the data and the fitted line, and the loss curve.
pandas reads the Kaggle Crop Yield Prediction CSV file when real data is used.

Day 6 Multi Layer Perceptron for Soil Type Classification
numpy simulates the soil data and creates random numbers.
pandas puts the data in a table and views it.
matplotlib plots class counts, loss curves and accuracy curves.
torch is the main deep learning library used for tensors and training.
torch nn builds the MLP with Linear layers, ReLU and CrossEntropyLoss.
torch optim Adam updates the weights.
sklearn train test split splits data into train, validation and test sets.
sklearn StandardScaler scales the features.
sklearn confusion matrix and ConfusionMatrixDisplay show the test results for each soil class.

Day 7 Adam, Dropout and Batch Normalisation
numpy simulates the soil data.
matplotlib compares validation accuracy and loss of the plain and regularised models.
torch and torch nn build the models with BatchNorm1d and Dropout of 0.3.
torch optim Adam is the optimiser, and SGD with momentum is used for comparison.
torch utils data TensorDataset and DataLoader make mini batches of 64.
sklearn train test split and StandardScaler split and scale the data.
pandas shows the summary table.
sklearn confusion matrix shows the test results.

Day 8 Custom Dataset and DataLoader
numpy simulates the farm data with N, P, K, pH and rainfall.
torch is used for tensors.
torch utils data Dataset is used to write the custom FarmDS class with len and getitem.
torch utils data DataLoader groups samples into batches of 32 and shuffles them.
sklearn train test split splits the data.
sklearn StandardScaler scales the features, fitted on training data only.
pandas reads the Kaggle Crop Recommendation CSV file.


DATASETS USED

Day 5: Nitrogen and crop yield data from the Day 2 regression. Real option is Kaggle Crop Yield Prediction. Purpose is to fit a straight line, yield equals w times nitrogen plus b, with autograd.
Day 6: Simulated soil data made with NumPy with sand, silt, clay, pH and organic matter. 2400 samples with synthetic labels for four classes: Clay, Sand, Loam and Silt.
Day 7: Same simulated soil data, used to compare the plain model with the BatchNorm and Dropout model.
Day 8: Simulated farm data with N, P, K, pH and rainfall. Real option is Kaggle Crop Recommendation.


DAY 5: TENSORS AND AUTOGRAD

Concept: A tensor is an array that can live on the GPU and remember how it was computed. Autograd records the operations, so loss backward fills every parameter gradient automatically.

Agriculture example: The Day 2 nitrogen model. x and y become tensors on cuda, w and b get requires grad set to True, and the hand written gradient lines disappear.

Important commands:
1. dev equals cuda if torch.cuda.is_available else cpu. Picks the GPU when it is available.
2. torch.tensor with dtype float32 and device. Turns the nitrogen and yield arrays into tensors on the GPU.
3. torch.zeros of 1 with requires grad true. Makes the parameters w and b that autograd tracks.
4. loss equals the mean of the squared error. The mean squared error between the prediction w times x plus b and y.
5. loss backward. Fills w grad and b grad automatically, replacing the hand written gradients.
6. torch no grad. Updates w and b without recording that step.
7. w grad zero or optimizer zero grad. Clears the gradients every step, otherwise they add up.
8. w item and b item. Brings the learned values back to normal Python numbers.
9. .to cuda. Moves a tensor or model to the GPU.

Watch out: CPU and CUDA tensors cannot be combined. Move the model and the data together. Call optimizer zero grad every step.


DAY 6: MULTI LAYER PERCEPTRON

Concept: An MLP is a stack of Linear layers with non linear activations between them. Here it has five input features, two hidden layers of 32 and 16 neurons with ReLU, and four output scores, one per soil class.

Agriculture example: Classify a soil sample as Clay, Sand, Loam or Silt from sand, silt and clay percentages, pH and organic matter.

Important commands:
1. np.random.dirichlet. Makes sand, silt and clay percentages that add up to 100.
2. train test split with stratify. Keeps class proportions similar in train, validation and test.
3. StandardScaler fit transform on train and transform on validation and test. Scales features using training data only.
4. torch.tensor with the device. Moves the data to the GPU.
5. A class based on nn.Module. Holds the network and a forward function.
6. nn.Linear and nn.ReLU. The two hidden layers and the non linearity.
7. nn.CrossEntropyLoss. Takes raw scores, so no softmax inside the model.
8. torch optim Adam with learning rate 0.001. Updates the weights.
9. loss backward and optimizer step. Backpropagation and the weight update in every epoch.
10. argmax of dim 1. Turns the scores into the predicted class, used to calculate accuracy.
11. model eval with torch no grad. Used for validation and test.
12. torch softmax after the model output. Turns scores into probabilities for one sample.
13. confusion matrix. Shows which soil classes get confused.

Watch out: Do not apply softmax before CrossEntropyLoss. Scale using training data only. Keep the test set unseen until the final evaluation.


DAY 7: ADAM, DROPOUT AND BATCH NORMALISATION

Concept: Adam gives each weight its own adaptive step size and is a strong default. SGD with momentum can generalise well but needs tuning. Dropout switches off random neurons during training so the network cannot over rely on one. BatchNorm normalises layer inputs for faster and steadier training.

Agriculture example: On a small soil dataset the plain MLP validation accuracy zig zags. With BatchNorm1d and Dropout of 0.3 the curve smooths out sooner.

Important commands:
1. nn.BatchNorm1d of 32. Placed after a hidden Linear layer and before ReLU.
2. nn.Dropout of 0.3. Placed after ReLU, switches off 30 percent of neurons in each training step.
3. TensorDataset and DataLoader with batch size 64. Mini batches, which give the noisy updates and give BatchNorm a batch to work on.
4. model train. Dropout is on and BatchNorm uses batch statistics.
5. model eval with torch no grad. Dropout is off and BatchNorm uses its stored statistics.
6. torch optim Adam with learning rate 1e minus 3. The optimiser for both models.
7. torch optim SGD with momentum 0.9. Used in the bonus comparison with Adam.
8. torch manual seed before each model. Gives both models the same start, so the comparison is fair.
9. A zig zag score. The standard deviation of the change in validation accuracy from epoch to epoch, where lower means smoother.

Watch out: Use model train and model eval. Dropout and BatchNorm behave differently in each mode. Training accuracy can look lower than validation accuracy because Dropout is active during training.


DAY 8: CUSTOM DATASET AND DATALOADER

Concept: A Dataset says how to fetch one sample with len and getitem. A DataLoader groups samples into mini batches, shuffles them and can load in parallel. Mini batches make each step cheaper, and slightly noisy gradients often help.

Agriculture example: A Dataset reads sensor readings, normalises columns and returns features and a label. With batch size 32, 1000 rows give 32 batches per epoch, where the last batch is smaller.

Important commands:
1. A class based on Dataset, called FarmDS. Stores the features and labels as tensors.
2. len method. Returns the number of samples.
3. getitem method. Returns the features and label for one index.
4. DataLoader with batch size 32 and shuffle true. Makes mini batches and reshuffles them every epoch.
5. len of the DataLoader. Gives the number of batches per epoch, rounded up.
6. A for loop with enumerate over the DataLoader. Prints the status of every batch.
7. xb to device. Moves each batch to the GPU.
8. pd read csv. Loads the Kaggle Crop Recommendation file.

Watch out: Fit scalers on training data only, then reuse them for validation and test.


HOW THE DAYS CONNECT

Day 5 shows how tensors and autograd replace hand written gradients, which is the base of all PyTorch training. Day 6 uses that to build an MLP with the full training loop. Day 7 makes the MLP train more steadily with Dropout, BatchNorm and mini batches. Day 8 explains how the Dataset and DataLoader that feed those mini batches work.


HOW TO RUN

1. Open Google Colab and set Runtime, then Change runtime type, then T4 GPU.
2. Run each day's code in order.
3. The code uses simulated data so it runs without downloads. For real data, download the Kaggle Crop Yield Prediction CSV for Day 5 or the Crop Recommendation CSV for Day 8 and load it with pandas.


SKILLS PRACTISED

Tensors on CPU and GPU, autograd and loss backward, linear regression in PyTorch, building an MLP with nn.Module, train validation test splits, feature scaling, CrossEntropyLoss and accuracy tracking, confusion matrices, Adam and SGD with momentum, Dropout, Batch Normalisation, train and eval modes, custom Dataset and DataLoader, and mini batch training
