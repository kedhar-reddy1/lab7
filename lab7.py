# =========================================
# LAB 07 FINAL CODE (ERROR-FREE VERSION)
# =========================================

# Import libraries
import pandas as pd
import numpy as np

from sklearn.model_selection import train_test_split, RandomizedSearchCV
from sklearn.metrics import accuracy_score, classification_report

from sklearn.preprocessing import LabelEncoder

from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier, AdaBoostClassifier
from sklearn.naive_bayes import GaussianNB
from sklearn.neural_network import MLPClassifier

# -----------------------------------------
# STEP 1: Load Dataset (CHANGE PATH IF NEEDED)
# -----------------------------------------
data = pd.read_csv("Coherence_bert_cls_embeddings(in) (1).csv")   # <-- rename your file to data.csv

print("Dataset Loaded Successfully!")
print("Shape:", data.shape)

# -----------------------------------------
# STEP 2: Separate Features and Target
# -----------------------------------------
X = data.iloc[:, :-1]
y = data.iloc[:, -1]

# -----------------------------------------
# STEP 3: Data Cleaning (IMPORTANT)
# -----------------------------------------

# Keep only numeric columns
X = X.select_dtypes(include=[np.number])

# Fill missing values
X = X.fillna(0)

# Convert target to numeric if needed
if y.dtype == 'object':
    le = LabelEncoder()
    y = le.fit_transform(y)

# -----------------------------------------
# STEP 4: Train-Test Split
# -----------------------------------------
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

print("Training data ready!")

# -----------------------------------------
# STEP 5: Hyperparameter Tuning (Random Forest)
# -----------------------------------------
rf_params = {
    'n_estimators': [50, 100],
    'max_depth': [None, 10],
    'min_samples_split': [2, 5]
}

rf_random = RandomizedSearchCV(
    RandomForestClassifier(),
    rf_params,
    n_iter=3,
    cv=3,
    random_state=42
)

rf_random.fit(X_train, y_train)

print("Best RF Params:", rf_random.best_params_)

# -----------------------------------------
# STEP 6: Define Models
# -----------------------------------------
models = {
    "SVM": SVC(),
    "Decision Tree": DecisionTreeClassifier(),
    "Random Forest": rf_random.best_estimator_,
    "AdaBoost": AdaBoostClassifier(),
    "Naive Bayes": GaussianNB(),
    "MLP": MLPClassifier(max_iter=300)
}

# -----------------------------------------
# STEP 7: Train & Evaluate
# -----------------------------------------
results = []

for name, model in models.items():
    print("\n===========================")
    print("Model:", name)

    model.fit(X_train, y_train)

    y_train_pred = model.predict(X_train)
    y_test_pred = model.predict(X_test)

    train_acc = accuracy_score(y_train, y_train_pred)
    test_acc = accuracy_score(y_test, y_test_pred)

    print("Train Accuracy:", train_acc)
    print("Test Accuracy :", test_acc)

    print("\nClassification Report:\n")
    print(classification_report(y_test, y_test_pred))

    results.append([name, train_acc, test_acc])

# -----------------------------------------
# STEP 8: Final Results Table
# -----------------------------------------
results_df = pd.DataFrame(results, columns=["Model", "Train Accuracy", "Test Accuracy"])

print("\n===========================")
print("FINAL RESULTS TABLE")
print(results_df)