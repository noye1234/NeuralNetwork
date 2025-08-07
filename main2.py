import pandas as pd
import numpy as np
from collections import Counter
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.model_selection import train_test_split
from sklearn.utils import shuffle
import random
import NeuralNetwork as nn

SEED = 42
np.random.seed(SEED)
random.seed(SEED)

df = pd.read_csv("data/MB_data_train.csv")
X = df.iloc[:, 2:].to_numpy()                  # Select feature columns
y = df.iloc[:, 1].astype(str).to_numpy()       # Select labels and convert to strings

X = StandardScaler().fit_transform(X)          # Standardize features

cnt = Counter(y)
rare_labels = [lbl for lbl, c in cnt.items() if c == 1]    # Labels appearing only once
common_mask = ~np.isin(y, rare_labels)         # Boolean mask for common labels
rare_mask   =  np.isin(y, rare_labels)         # Boolean mask for rare labels

X_common, y_common = X[common_mask], y[common_mask]   # Separate common examples
X_rare,   y_rare   = X[rare_mask],   y[rare_mask]     # Separate rare examples

print("Rare labels:", rare_labels)
print("Common class counts:", Counter(y_common))

# ---------- First split (with stratify to keep class balance) ----------
X_train_c, X_temp_c, y_train_c, y_temp_c = train_test_split(
    X_common, y_common,
    test_size   = 0.30,
    stratify    = y_common,
    random_state= SEED
)

# ---------- Second split (no stratify to avoid small-class errors) ----------
X_val, X_test, y_val, y_test = train_test_split(
    X_temp_c, y_temp_c,
    test_size   = 0.50,
    random_state= SEED
)

# ---------- Add rare examples to train and shuffle ----------
X_train = np.concatenate([X_train_c, X_rare], axis=0)
y_train = np.concatenate([y_train_c, y_rare], axis=0)
X_train, y_train = shuffle(X_train, y_train, random_state=SEED)

# ---------- One-Hot Encoding ----------
encoder = OneHotEncoder(sparse_output=False, handle_unknown="ignore")
y_train_oh = encoder.fit_transform(y_train.reshape(-1, 1))
y_val_oh   = encoder.transform(y_val.reshape(-1, 1))
y_test_oh  = encoder.transform(y_test.reshape(-1, 1))

input_size  = X_train.shape[1]           # Number of features
output_size = y_train_oh.shape[1]        # Number of classes

sizes = [input_size, 100, 40, 15, output_size]   # Network architecture
sizes = [input_size, 100, 40, 15, output_size]   # Network architecture

model = nn.NeuralNetwork(sizes=sizes, activation="relu")   # Initialize model
model.fit(X_train, y_train_oh)                             # Train on training set

def report(name, X_split, Y_split):     # Print loss and accuracy for given set
    print(f"\n--- {name} ---")
    print("Loss:", model.score(X_split, Y_split))
    print("Acc :", model.accuracy(X_split, Y_split))

report("Train", X_train, y_train_oh)
report("Val"  , X_val , y_val_oh)
report("test" , X_test, y_test_oh)
