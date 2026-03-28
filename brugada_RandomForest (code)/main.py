import matplotlib
matplotlib.use('Agg')

import pandas as pd
import matplotlib.pyplot as plt
import wfdb
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from imblearn.over_sampling import SMOTE
from sklearn.model_selection import GridSearchCV

metadata = pd.read_csv("metadata.csv")

#first patient
first_patient_id = metadata["patient_id"][0]
print("First Patient ID (for visualization): ", first_patient_id)

#load ecg 1st patient
record = wfdb.rdrecord (f"files/{first_patient_id}/{first_patient_id}")

signals = record.p_signal

print ("Shape of Signal: ",signals.shape)

plt.plot(signals[:,0])
plt.title("ECG Signal - Lead I")
plt.xlabel("Time")
plt.ylabel("Amplitude")
plt.savefig("ecg_plot.png")

def extract_features(signals):
    signal = np.array(signals)
    features = []
    
    for lead in range(12):
        lead_signal = signal[:,lead]
        
        mean = np.mean(lead_signal)
        std = np.std(lead_signal)
        max_val = np.max(lead_signal)
        min_val = np.min(lead_signal)
        median = np.median(lead_signal)
        
        #new feature
        diff = np.diff(lead_signal)
        abs_diff = np.abs(diff)
        
        features.extend([
            mean,
            std,
            max_val,
            min_val,
            median,
            np.percentile(lead_signal,25),
            np.percentile(lead_signal,75),
            np.mean(abs_diff), #signal variation
            np.std(abs_diff),
            np.max(abs_diff),
            np.sum(lead_signal **2),
            np.mean(lead_signal **2)
        ])
    return features
    

all_features = []
labels = []

for i in range(len(metadata)):
    patient_id = metadata["patient_id"][i]
    
    #load ecg
    record = wfdb.rdrecord(f"files/{patient_id}/{patient_id}")
    signals = record.p_signal
    
    #extract features
    feats = extract_features(signals)
    all_features.append(feats)
    
    #brugada (normal = 0, brugada = 1)
    labels.append(metadata["brugada"][i])
    
X = np.array(all_features)
y = np.array(labels)

print("Feature array shape:", X.shape)
print("Label array shape:", y.shape)

#remove class 2
mask = y != 2
X=X[mask]
y=y[mask]

from sklearn.model_selection import train_test_split

#kene train 80% and test 20%
X_train, X_test, y_train, y_test = train_test_split(
                                        X, y, test_size=0.2,random_state=42, stratify=y)

#apply SMOTE to train data only
sm = SMOTE(random_state=42)
X_train_res, y_train_res = sm.fit_resample(X_train, y_train)

print("Resampled training set shape: ",X_train_res.shape)
print("Resampled labels distribution: ", np.bincount(y_train_res))

#parameter grid for Random Forest
param_grid = {
    'n_estimators' : [100,200,300],
    'max_depth' : [None, 10,20,30],
    'min_samples_split': [2,5,10],
    'min_samples_leaf': [1,2,4],
    'class_weight':[
        'balanced',{0:1, 1:2}, {0:1, 1:3}, {0:1, 1:5}]  
}

#base random forest
rf = RandomForestClassifier(random_state=42)

#setup gridsearchcv
grid_search = GridSearchCV(
    estimator=rf,
    param_grid=param_grid,
    cv=5,
    scoring='recall_weighted', 
    n_jobs=-1
)
                                        
print("Training set shape: ", X_train.shape)
print("Test set shape: ", X_test.shape)
                                        
#CREATE AND TRAIN THE MODEL
model = RandomForestClassifier()
grid_search.fit(X_train_res, y_train_res)

#best random forest after tuning
best_model=grid_search.best_estimator_
print("Best parameters found: ",grid_search.best_params_)

#predict
y_pred = best_model.predict(X_test)

from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

#untuk cek accuracy
acc = accuracy_score(y_test, y_pred)
print("Model Accuracy: ", acc)

#untuk report
print("\nClassification Report: ")
print(classification_report(y_test, y_pred))

#utk confusion matrix
print("\nConfusion Matrix:")
print(confusion_matrix(y_test, y_pred))

#try new patient data
new_patient_id = metadata["patient_id"][25] #try diff index
print("New Patient: ",new_patient_id)

record = wfdb.rdrecord(f"files/{new_patient_id}/{new_patient_id}")
new_signals = record.p_signal

new_features = extract_features(new_signals)

new_features = np.array(new_features).reshape(1,-1)

#predict
proba = best_model.predict_proba(new_features)
if proba [0][1] > 0.3:
    prediction = 1
else:
    prediction = 0

print("Prediction: ",proba)

if prediction == 0:
    print("Results: Normal ECG")
else:
    print("Results: Brugada Syndromme Detected")                                        





