import wfdb 
import pandas as pd
import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader
import torch.nn as nn
import torch.optim as optim
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, confusion_matrix

# LOAD DATA
metadata = pd.read_csv("metadata.csv")

signals_list = []
labels = []

for i in range(len(metadata)):
    patient_id = metadata["patient_id"][i]
    
    try:
        record = wfdb.rdrecord(f"files/{patient_id}/{patient_id}")
        signal = record.p_signal
        # signal = signal[:, :3]
        
        signals_list.append(signal)
        labels.append(metadata["brugada"][i])
        
    except Exception as e:
        print(f"Skipping {patient_id}: {e}")

X = signals_list
y = np.array(labels)

print("Loaded:", len(X))

signal=np.diff(signal, axis=0)


# REMOVE CLASS 2 
mask = y != 2
X = [X[i] for i in range(len(X)) if mask[i]]
y = y[mask]

print("After removing class 2:", len(X))

# PREPROCESS
def preprocess_signal(signal, target_length=5000):
    signal = (signal - np.mean(signal)) / np.std(signal)

    if signal.shape[0] > target_length:
        signal = signal[:target_length]
    else:
        pad = target_length - signal.shape[0]
        signal = np.pad(signal, ((0,pad),(0,0)), mode='constant')

    return signal

X_processed = [preprocess_signal(sig) for sig in X]
X_processed = np.array(X_processed)

print("Shape:", X_processed.shape)

# TRAIN TEST SPLIT
X_train, X_test, y_train, y_test = train_test_split(
    X_processed, y, test_size=0.2, stratify=y, random_state=42
)

# DATASET CLASS 
class ECGDataset(Dataset):
    def __init__(self, X, y):  
        self.X = torch.tensor(X, dtype=torch.float32)
        self.y = torch.tensor(y, dtype=torch.long)
    
    def __len__(self):     
        return len(self.X)
    
    def __getitem__(self, idx): 
        return self.X[idx], self.y[idx]

train_loader = DataLoader(ECGDataset(X_train, y_train), batch_size=16, shuffle=True)
test_loader = DataLoader(ECGDataset(X_test, y_test), batch_size=16)

# # CNN MODEL
# class ECG_CNN(nn.Module):
#     def init(self):
#         super(ECG_CNN, self).init()
        
#         self.conv1 = nn.Conv1d(12, 32, 5)
#         self.pool = nn.MaxPool1d(2)
#         self.conv2 = nn.Conv1d(32, 64, 5)
        
#         self.relu = nn.ReLU()
        
#         self.fc1 = None
#         self.fc2 = None

#     def forward(self, x):
#         x = x.permute(0, 2, 1)

#         x = self.pool(self.relu(self.conv1(x)))
#         x = self.pool(self.relu(self.conv2(x)))

#         x = torch.flatten(x, start_dim=1)

#         if self.fc1 is None:
#             self.fc1 = nn.Linear(x.shape[1], 128).to(x.device)
#             self.fc2 = nn.Linear(128, 2).to(x.device)

#         x = self.relu(self.fc1(x))
#         x = self.fc2(x)

#         return x

# model = ECG_CNN()

import torch.nn as nn
import torch

class ECG_CNN(nn.Module):
    def __init__(self):   
        super(ECG_CNN, self).__init__()   
        
        self.conv1 = nn.Conv1d(12, 32, 5)
        self.pool = nn.MaxPool1d(2)
        self.conv2 = nn.Conv1d(32, 64, 5)
        
        self.relu = nn.ReLU()
        
        self.fc1 = None
        self.fc2 = None

    def forward(self, x):
        x = x.permute(0, 2, 1)

        x = self.pool(self.relu(self.conv1(x)))
        x = self.pool(self.relu(self.conv2(x)))

        x = torch.flatten(x, start_dim=1)

        if self.fc1 is None:
            self.fc1 = nn.Linear(x.shape[1], 128).to(x.device)
            self.fc2 = nn.Linear(128, 2).to(x.device)

        x = self.relu(self.fc1(x))
        x = self.fc2(x)

        return x
    
model = ECG_CNN()

#INITIALIZE BY ADDING DUMMY
dummy_input = torch.zeros(1,5000,12)
_ = model(dummy_input)

# LOSS (NAK FIX IMBALANCE)
weights = torch.tensor([1.0, 15.0])  # more focus on Brugada
criterion = nn.CrossEntropyLoss(weight=weights)

optimizer = optim.Adam(model.parameters(), lr=0.0005)

# TRAINING
for epoch in range(30):
    model.train()
    total_loss = 0

    for X_batch, y_batch in train_loader:
        optimizer.zero_grad()

        outputs = model(X_batch)
        loss = criterion(outputs, y_batch)

        loss.backward()
        optimizer.step()

        total_loss += loss.item()

    print(f"Epoch {epoch+1}, Loss: {total_loss:.4f}")

# EVALUATION
model.eval()
y_pred = []
y_true = []

with torch.no_grad():
    for X_batch, y_batch in test_loader:
        outputs = model(X_batch)
        # _, predicted = torch.max(outputs, 1)
        probs = torch.softmax(outputs, dim=1)
        predicted = (probs[:,1] > 0.2).int()
        
        y_pred.extend(predicted.numpy())
        y_true.extend(y_batch.numpy())

print("\nConfusion Matrix:")
print(confusion_matrix(y_true, y_pred))

print("\nClassification Report:")
print(classification_report(y_true, y_pred))
        