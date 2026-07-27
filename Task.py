# =========================
# 1. IMPORTAZIONE LIBRERIE
# =========================

import pandas as pd
import numpy as np

import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC

from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score
from sklearn.metrics import confusion_matrix, classification_report
#caricamento dataset
df = pd.read_csv("data.csv")

df.head()
#formato del dataset
df.shape
#informazioni generali dataset
df.info()
#controllo se il dataset presenta valori mancanti
df.isnull().sum()
#distribuzione variabile target
df["diagnosis"].value_counts()
#grafici
sns.countplot(data=df, x="diagnosis")
plt.title("Distribuzione della diagnosi")
plt.xlabel("Diagnosi")
plt.ylabel("Numero di campioni")
plt.show()
#pulizia del dataset, elimino le colonne id e unnamed 32
df = df.drop(columns=["id", "Unnamed: 32"])
#trasformo la variabile target in numerica B(benigno)=0, M(maligno)=1
df["diagnosis"] = df["diagnosis"].map({
    "B": 0,
    "M": 1
})
#separazione tra feature e target
X = df.drop("diagnosis", axis=1)
y = df["diagnosis"]
#divisione training set e test set (80% training 20% test)
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)
#standardizzazione
scaler = StandardScaler()

X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

#modello logistic regression
log_reg = LogisticRegression(max_iter=10000)

log_reg.fit(X_train_scaled, y_train)

y_pred_log = log_reg.predict(X_test_scaled)

print("Logistic Regression")
print("Accuracy:", accuracy_score(y_test, y_pred_log))
print("Precision:", precision_score(y_test, y_pred_log))
print("Recall:", recall_score(y_test, y_pred_log))
print("F1-score:", f1_score(y_test, y_pred_log))

print(confusion_matrix(y_test, y_pred_log))
print(classification_report(y_test, y_pred_log))

#modello random forest
rf = RandomForestClassifier(
    n_estimators=100,
    random_state=42
)

rf.fit(X_train, y_train)

y_pred_rf = rf.predict(X_test)

print("Random Forest")
print("Accuracy:", accuracy_score(y_test, y_pred_rf))
print("Precision:", precision_score(y_test, y_pred_rf))
print("Recall:", recall_score(y_test, y_pred_rf))
print("F1-score:", f1_score(y_test, y_pred_rf))

print(confusion_matrix(y_test, y_pred_rf))
print(classification_report(y_test, y_pred_rf))

#modello support vector machine(SVM)
svm = SVC(kernel="rbf", random_state=42)

svm.fit(X_train_scaled, y_train)

y_pred_svm = svm.predict(X_test_scaled)

print("Support Vector Machine")
print("Accuracy:", accuracy_score(y_test, y_pred_svm))
print("Precision:", precision_score(y_test, y_pred_svm))
print("Recall:", recall_score(y_test, y_pred_svm))
print("F1-score:", f1_score(y_test, y_pred_svm))

print(confusion_matrix(y_test, y_pred_svm))
print(classification_report(y_test, y_pred_svm))

#confronto modelli
results = pd.DataFrame({
    "Modello": [
        "Logistic Regression",
        "Random Forest",
        "SVM"
    ],
    "Accuracy": [
        accuracy_score(y_test, y_pred_log),
        accuracy_score(y_test, y_pred_rf),
        accuracy_score(y_test, y_pred_svm)
    ],
    "Precision": [
        precision_score(y_test, y_pred_log),
        precision_score(y_test, y_pred_rf),
        precision_score(y_test, y_pred_svm)
    ],
    "Recall": [
        recall_score(y_test, y_pred_log),
        recall_score(y_test, y_pred_rf),
        recall_score(y_test, y_pred_svm)
    ],
    "F1-score": [
        f1_score(y_test, y_pred_log),
        f1_score(y_test, y_pred_rf),
        f1_score(y_test, y_pred_svm)
    ]
})

results

#confusion matrix
cm = confusion_matrix(y_test, y_pred_svm)

sns.heatmap(
    cm,
    annot=True,
    fmt="d",
    cmap="Blues",
    xticklabels=["Benigno", "Maligno"],
    yticklabels=["Benigno", "Maligno"]
)

plt.xlabel("Classe predetta")
plt.ylabel("Classe reale")
plt.title("Matrice di confusione - SVM")
plt.show()