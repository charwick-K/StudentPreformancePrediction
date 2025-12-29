import pandas as pd
import seaborn as sb
import matplotlib.pyplot as plt
import numpy as np
import warnings

from sklearn.model_selection import train_test_split, GridSearchCV, cross_val_score
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.utils import shuffle
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, roc_curve, auc

from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier, VotingClassifier
from sklearn.linear_model import Perceptron, LogisticRegression
from sklearn.neural_network import MLPClassifier

warnings.filterwarnings('ignore')

# ------------------- Load Data -------------------
data = pd.read_csv("AI-Data.csv")
data = shuffle(data, random_state=42)

# ------------------- Correlation Heatmap -------------------
plt.figure(figsize=(12, 8))
sb.heatmap(data.corr(numeric_only=True), annot=True, cmap="coolwarm")
plt.title("Correlation Heatmap")
plt.show()

# ------------------- Preprocessing -------------------
drop_cols = [
    "gender", "StageID", "GradeID", "NationalITy", "PlaceofBirth", "SectionID",
    "Topic", "Semester", "Relation", "ParentschoolSatisfaction",
    "ParentAnsweringSurvey", "AnnouncementsView"
]
data = data.drop(columns=drop_cols, errors="ignore")

# Encode categorical features
for col in data.select_dtypes(include=['object']).columns:
    le = LabelEncoder()
    data[col] = le.fit_transform(data[col])

# Features & Labels
X = data.drop("Class", axis=1)
y = LabelEncoder().fit_transform(data["Class"])  # Encode target L/M/H ? 0/1/2

# Scale features
scaler = StandardScaler()
X = scaler.fit_transform(X)

# Train/Test Split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.3, random_state=42, stratify=y
)

# ------------------- Models -------------------
models = {
    "Decision Tree": DecisionTreeClassifier(random_state=42),
    "Random Forest": RandomForestClassifier(random_state=42),
    "Perceptron": Perceptron(random_state=42),
    "Logistic Regression": LogisticRegression(max_iter=1000, random_state=42),
    "MLP Neural Network": MLPClassifier(max_iter=1000, activation="relu", random_state=42)
}

# ------------------- Training & Evaluation -------------------
for name, model in models.items():
    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)
    
    print(f"\n{name} Results:")
    print("Accuracy:", round(accuracy_score(y_test, y_pred), 3))
    print("Classification Report:\n", classification_report(y_test, y_pred))
    
    # Confusion Matrix Heatmap
    cm = confusion_matrix(y_test, y_pred)
    plt.figure(figsize=(5,4))
    sb.heatmap(cm, annot=True, fmt="d", cmap="Blues", xticklabels=["H","M","L"], yticklabels=["H","M","L"])
    plt.title(f"{name} Confusion Matrix")
    plt.xlabel("Predicted")
    plt.ylabel("Actual")
    plt.show()
    
    # ROC Curve (only for probabilistic models)
    if hasattr(model, "predict_proba"):
        y_score = model.predict_proba(X_test)
        fpr, tpr, _ = roc_curve(y_test, y_score[:,1], pos_label=1)
        roc_auc = auc(fpr, tpr)
        plt.plot(fpr, tpr, label=f"{name} (AUC = {roc_auc:.2f})")
        
plt.plot([0,1],[0,1],'k--')
plt.title("ROC Curves")
plt.xlabel("False Positive Rate")
plt.ylabel("True Positive Rate")
plt.legend(loc="lower right")
plt.show()

# ------------------- Feature Importance (Random Forest) -------------------
rf = models["Random Forest"]
importances = rf.feature_importances_
indices = np.argsort(importances)[::-1]

plt.figure(figsize=(10,6))
plt.bar(range(X.shape[1]), importances[indices], align="center")
plt.xticks(range(X.shape[1]), indices)
plt.title("Feature Importance (Random Forest)")
plt.show()

# ------------------- Cross Validation -------------------
for name, model in models.items():
    scores = cross_val_score(model, X, y, cv=5, scoring="accuracy")
    print(f"{name} Cross-Validation Accuracy: {scores.mean():.3f} (+/- {scores.std():.3f})")

# ------------------- Ensemble Voting Classifier -------------------
ensemble = VotingClassifier(
    estimators=[
        ("dt", models["Decision Tree"]),
        ("rf", models["Random Forest"]),
        ("lr", models["Logistic Regression"]),
        ("mlp", models["MLP Neural Network"])
    ],
    voting="soft"
)
ensemble.fit(X_train, y_train)
y_pred_ens = ensemble.predict(X_test)
print("\nEnsemble Voting Classifier Accuracy:", round(accuracy_score(y_test, y_pred_ens), 3))
print("Classification Report:\n", classification_report(y_test, y_pred_ens))