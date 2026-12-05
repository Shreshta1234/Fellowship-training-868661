# Phase 3



DEEP LEARNING FOR AGRICULTURE: CNNs, RESNET, TRANSFER LEARNING AND IMBALANCED DATA

Hands on Google Colab exercises on leaf images. They go from a shallow CNN to residual blocks, then to transfer learning with ResNet18, and finally to handling class imbalance with weighted loss.

ENVIRONMENT

Platform: Google Colab
Hardware: T4 GPU. Set it with Runtime, then Change runtime type, then T4 GPU.
Language: Python 3

DAYS COVERED

Day 9 Shallow CNN for healthy versus diseased leaves
Day 10 Residual block, ResNet
Day 11 Transfer learning with ResNet18
Day 12 Class imbalance and weighted loss


LIBRARIES USED DAYWISE

Day 9 Shallow CNN for Healthy versus Diseased Leaves
torch is used for tensors and training.
torch nn builds the CNN with Conv2d, ReLU, MaxPool2d, Flatten and LazyLinear.
torch optim Adam is the optimiser.
torch utils data TensorDataset, DataLoader and random split load and split the images.
torchvision datasets ImageFolder and transforms load, resize to 128 by 128 and normalise the real PlantVillage images.

Day 10 Residual Block, ResNet
torch is used for tensors and training.
torch nn builds the residual Block class with Conv2d, BatchNorm2d, Identity, ReLU and AdaptiveAvgPool2d.
torch optim Adam is the optimiser.
torch utils data TensorDataset, DataLoader and random split load and split the images.

Day 11 Transfer Learning with ResNet18
torch is used for tensors and training.
torch nn replaces the final layer with a new Linear layer.
torch optim Adam trains only the new final layer.
torch utils data Dataset and DataLoader load images with transforms applied.
torchvision models loads the pretrained ResNet18.
torchvision transforms v2 does augmentation with RandomResizedCrop, ColorJitter and flips, and applies ImageNet normalisation.
torchvision datasets ImageFolder reads the real tomato leaf images from folders.

Day 12 Class Imbalance and Weighted Loss
numpy is used for arrays and random seeds.
matplotlib plots the Precision Recall curve.
torch and torch nn build the small CNN and the weighted CrossEntropyLoss.
torch bincount counts the images in each class to calculate class weights.
sklearn train test split does a stratified split that keeps the imbalance the same in train and test.
sklearn metrics measure the rare class: accuracy score, precision score, recall score, f1 score, confusion matrix, precision recall curve and average precision score.


DATASETS USED

Day 9: Simulated leaf images, healthy versus diseased with brown spots. Real option is Kaggle PlantVillage leaf images.
Day 10: Same simulated leaf images, used with residual blocks. Real option is Kaggle PlantVillage.
Day 11: Simulated tomato leaf images with 10 classes. Real option is Kaggle Tomato Leaf Disease images.
Day 12: Simulated leaf images with 90 percent of the diseased images dropped. Real option is Kaggle PlantVillage.


DAY 9: SHALLOW CNN

Concept: A convolution slides a small filter over the image and produces a feature map that lights up where a pattern such as an edge or texture appears. Pooling shrinks the map, and a final Linear layer classifies the flattened features. Weight sharing keeps CNNs much smaller than fully connected image models.

Agriculture example: Early filters respond to leaf veins and edges. Deeper ones respond to yellow halos or brown lesions that separate diseased from healthy leaves.

Important commands:
1. nn.Conv2d. Slides 3 by 3 filters over the image and makes feature maps.
2. nn.ReLU. Adds non linearity.
3. nn.MaxPool2d of 2. Halves the size of the feature map.
4. nn.Flatten. Turns the feature maps into one long vector.
5. nn.LazyLinear of 2. Works out its input size itself and gives 2 class scores, healthy and diseased.
6. A dry run with a zero image. Lets LazyLinear find its size before the optimiser is created.
7. nn.CrossEntropyLoss. Takes raw scores, so no softmax inside the model.

Watch out: Resize and normalise every image the same way for train and test, 128 by 128 here.


DAY 10: RESIDUAL BLOCK

Concept: In very deep networks, gradients shrink as they travel back and early layers stop learning. A residual block computes F of x plus x, which gives the signal a direct shortcut. If the extra layers are not useful, the block can learn F of x close to 0 and pass x through.

Agriculture example: Residual blocks let the leaf classifier go deeper to separate look alikes such as early and late blight without training stalling.

Important commands:
1. A custom Block class based on nn.Module. Holds two convolutions with BatchNorm2d and a shortcut.
2. nn.Identity. Used as the shortcut when the shapes already match.
3. A 1 by 1 Conv2d with BatchNorm2d on the shortcut. Used when channels or stride change, so shapes match at the addition.
4. torch.relu of f of x plus shortcut of x. The skip connection.
5. nn.AdaptiveAvgPool2d of 1. Shrinks each feature map to one number, so no LazyLinear is needed.
6. A shape check on a test tensor. Confirms the output shape of the identity block and the 1 by 1 shortcut block.

Watch out: Shapes must match at the addition. Use a 1 by 1 convolution on the shortcut when channels or stride change.


DAY 11: TRANSFER LEARNING WITH RESNET18

Concept: A model trained on ImageNet already knows edges, textures and shapes. Freezing the backbone and training only a new final layer needs little data and GPU time. Augmentation creates varied copies of each image so the model copes with real farm conditions.

Agriculture example: ResNet18 with a new head for tomato diseases. RandomResizedCrop and ColorJitter imitate different sun angles and phone cameras.

Important commands:
1. models.resnet18 with weights DEFAULT. Loads the pretrained ResNet18, which downloads the first time.
2. requires grad set to False for all parameters. Freezes the backbone.
3. m.fc set to nn.Linear of 512 and the number of classes. Replaces the final layer, and only this layer is trained.
4. v2.RandomResizedCrop, v2.RandomHorizontalFlip and v2.ColorJitter. Augmentation for training images only.
5. v2.ToImage and v2.ToDtype with scale. Converts the image to a float tensor.
6. v2.Normalize with the ImageNet mean and std. Used on both train and validation images.
7. v2.CenterCrop. Used for validation images with no random augmentation.
8. A custom Dataset class that applies a transform. Returns the transformed image and its label.
9. m.eval. Keeps the frozen BatchNorm statistics fixed.

Watch out: Use ImageNet mean and std normalisation, and no random augmentation on validation images.


DAY 12: CLASS IMBALANCE AND WEIGHTED LOSS

Concept: When one class dominates, a model can score high accuracy by always predicting it. Weighted loss makes mistakes on the rare class cost more. Precision Recall curves judge the rare class without the majority class inflating the score.

Agriculture example: If only 2 percent of leaves show a quarantine disease, a model that always says healthy is 98 percent accurate and useless. Weight the rare class higher and watch its recall.

Important commands:
1. Dropping 90 percent of the diseased images. Creates the imbalance, 500 healthy against 50 diseased.
2. train test split with stratify. Keeps the same imbalance in train and test.
3. torch.bincount. Counts the images in each class.
4. w equals cnt sum divided by the number of classes times cnt. Gives the rare class a bigger weight.
5. nn.CrossEntropyLoss with weight. The weighted loss.
6. recall score. Shows how many diseased leaves were caught.
7. confusion matrix. The bottom left number shows the missed diseased leaves.
8. precision recall curve and average precision score. Judge the rare class alone.

Watch out: Weights are usually inverse to class frequency. Check that their order matches the class indices, where 0 is healthy and 1 is diseased.


HOW THE DAYS CONNECT

Day 9 builds a shallow CNN. Day 10 makes the network deeper with residual blocks, so training does not stall. Day 11 skips training from scratch by reusing a pretrained ResNet18 with augmentation. Day 12 deals with the real world problem that diseased leaves are rare, using weighted loss and rare class metrics.


HOW TO RUN

1. Open Google Colab and set Runtime, then Change runtime type, then T4 GPU.
2. Run each day's code in order.
3. The code uses simulated images so it runs without downloads. For real data, download the Kaggle PlantVillage or Tomato Leaf images, unzip them into class folders and load them with ImageFolder.
4. Day 11 needs internet on the first run to download the ResNet18 weights.


SKILLS PRACTISED

CNNs with Conv2d and MaxPool2d, image resizing and normalisation, residual blocks and shortcuts, transfer learning with a frozen backbone, data augmentation with transforms v2, weighted loss for imbalanced data, and evaluating a rare class with recall, precision and Precision Recall curves
