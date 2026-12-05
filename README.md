PROJECT DETAILS

Institution: KJ Somaiya School of Engineering

Mentor: Dr. Smita Sankhe


Member 1: Shreshta Nagaraju


Member 2: Manjushree Gandham


ABOUT THE PROJECT

Every day has a short concept, an agriculture example, a Colab exercise and starter code. The exercises use simulated data so every notebook runs without downloads, and each day lists the real Kaggle or Roboflow dataset that can be swapped in.

The project follows one story. We start by predicting crop yield with simple models, then classify soil types, then recognise diseased leaves from images, handle rare diseases in imbalanced data, and finally find and count weeds in field images with object detection.


ENVIRONMENT

Platform: Google Colab

Hardware: Days 1 to 4 run on a free CPU runtime. Days 5 to 16 use a T4 GPU. Set it with Runtime, then Change runtime type, then T4 GPU.

Language: Python 3


PROJECT STRUCTURE

Phase 1 ML Fundamentals

Day 1 Foundations of ML and math essentials

Day 2 Regression models and optimization

Day 3 Classification fundamentals

Day 4 Model evaluation and regularization

Phase 2 Deep Learning

Day 5 Tensors and autograd

Day 6 Multi Layer Perceptron for soil type classification

Day 7 Adam, Dropout and Batch Normalisation

Day 8 Custom Dataset and DataLoader

Phase 3 Computer Vision

Day 9 Shallow CNN for healthy versus diseased leaves

Day 10 Residual block, ResNet

Day 11 Transfer learning with ResNet18

Day 12 Class imbalance and weighted loss

Phase 4 Object Detection
Day 13 IoU, Intersection Over Union
Day 14 Non Maximum Suppression
Day 15 Pre trained YOLOv8 inference
Day 16 Custom training and counting on weed stems


MAIN LIBRARIES

numpy for arrays, random data and pure NumPy maths.
pandas for reading and viewing CSV data.
matplotlib for plots, loss curves and drawing boxes.
scikit learn for train test split, scaling, logistic regression, Ridge, GridSearchCV and evaluation metrics.
torch and torch nn for tensors, autograd and building neural networks.
torchvision for image datasets, transforms, pretrained ResNet18 and NMS.
ultralytics for YOLOv8 inference and training.
pyyaml for reading and writing dataset configuration files.

Each day's README section lists the exact libraries used and why.


DATASETS

Kaggle Crop Yield Prediction for Days 1, 2, 4 and 5.
Kaggle Crop Recommendation with N, P, K, pH and rainfall for Days 3 and 8.
Simulated soil data made with NumPy for Days 6 and 7.
Kaggle PlantVillage leaf images for Days 9, 10 and 12.
Kaggle Tomato Leaf Disease images for Day 11.
Synthetic box coordinates for Days 13 and 14.
Ultralytics bus.jpg sample image with COCO weights for Day 15.
Roboflow Universe Weed Stems v1 for Day 16.


HOW TO RUN

1. Open Google Colab and upload the notebook for the day.

  
2. Set the runtime. Use CPU for Days 1 to 4 and T4 GPU for the later days.

  
 3.Run the cells in order.
 
 4.For Days 15 and 16, run pip install ultralytics first.

 
 5.To use real data, download the dataset from Kaggle or Roboflow, upload it to Colab and load it as shown in that day's section.


WHAT WE LEARNED

Supervised learning, data splits, mean, variance and standard deviation, linear and logistic regression, gradient descent, overfitting and regularisation, tensors and autograd, MLPs, Adam and SGD, Dropout and Batch Normalisation, custom Dataset and DataLoader, CNNs, residual blocks, transfer learning with augmentation, weighted loss for imbalanced data, IoU, NMS, YOLOv8 inference, custom dataset training, evaluation with mAP, precision and recall, and counting weeds as a weed pressure estimate.


NOTES AND LIMITATIONS

The simulated datasets use simple rules or random labels, so their accuracy only shows that the code and pipeline work. It does not show real world agricultural performance. Results on the real Kaggle and Roboflow datasets will be different and should be checked by the team.

Counts from object detection miss hidden or overlapping plants, so they are estimates and should be checked against hand counts.


TEAM

Member 1: Shreshta Nagaraju

Member 2: Manjushree Gandham

Mentor: Dr. Smita Sankhe

Institution: KJ Somaiya School of Engineering
