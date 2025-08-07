import numpy as np
import pandas as pd
import NeuralNetwork as nn

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from collections import Counter
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.utils import shuffle
import random

SEED = 42
np.random.seed(SEED)
random.seed(SEED)

def one_hot_encode(y, num_classes=10):
    y = y.astype(int)
    one_hot = np.zeros((y.shape[0], num_classes))
    one_hot[np.arange(y.shape[0]), y] = 1
    return one_hot

# Load MNIST train and test datasets
dataTrain = pd.read_csv('data/MNIST-train.csv')
dataTest = pd.read_csv('data/MNIST-test.csv')

# Extract features and labels
x = dataTrain.iloc[:, :-1].to_numpy()
y = one_hot_encode(dataTrain.iloc[:, -1].to_numpy(), num_classes=10)

# Split training data into train and validation sets
xTrain, xVal, yTrain, yVal = train_test_split(
    x, y,
    test_size=0.2,
    random_state=SEED,
    stratify=dataTrain.iloc[:, -1]  # לשמירה על יחס מחלקות
)

# Standardize features
scaler = StandardScaler()
xTrain = scaler.fit_transform(xTrain)
xVal   = scaler.transform(xVal)

# Also standardize the test set
xTest = dataTest.iloc[:, :-1].to_numpy()
xTest = scaler.transform(xTest)
yTest = one_hot_encode(dataTest.iloc[:, -1].to_numpy(), num_classes=10)

# Determine input and output dimensions
input_size = xTrain.shape[1]
output_size = 10

# Define network architecture
sizes = [input_size, 256, 128, 64, output_size]


# Initialize the neural network
model = nn.NeuralNetwork(sizes=sizes, activation="relu")

# Train the model
model.fit(xTrain, yTrain)

# Evaluate on validation and test sets
val_loss = model.score(xVal, yVal)
val_acc  = model.accuracy(xVal, yVal)

test_loss = model.score(xTest, yTest)
test_acc  = model.accuracy(xTest, yTest)

# Print evaluation results
print("\n--- Validation Set ---")
print("Loss:", val_loss)
print("Accuracy:", val_acc)

print("\n--- Test Set ---")
print("Loss:", test_loss)
print("Accuracy:", test_acc)

