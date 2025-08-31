import pandas as pd
import os
from utils.k_fold_validation import k_fold_validation_group
from model.random_forest import *

def main():
    """
    Train the models and test their performance.

    Steps
    -----
    1. Import preprocessed data.
    2. Split data into training and testing DataFrames
    3. Train tree based models
    4. Train forest based models
    """
    
    # Import data
    os.makedirs("data/processed_data", exist_ok=True)
    df_train = pd.read_csv("data/processed_data/training_data.csv")
    df_test = pd.read_csv("data/processed_data/testing_data.csv")

    # Split data
    y_train = df_train["status"]
    y_test = df_test["status"]

    X_train_k = df_train.drop(columns=["status"])
    X_train = df_train.drop(columns=["status", "name"])
    X_test = df_test.drop(columns=["status", "name"])

    # train and test tree models
    k_tree = DecisionTree(max_depth=5, min_samples_split=1)
    k_fold_tree_accuracy = k_fold_validation_group(k_tree, X_train_k, y_train, group = "name", k = 5)

    tree = DecisionTree(max_depth=5, min_samples_split=1)
    tree.fit(X_train, y_train)
    predictions = tree.predict(X_test)
    tree_accuracy = tree.accuracy(predictions, y_test)

    print(f"tree accuracy: {tree_accuracy:.4f}\n")
    print(f"k-fold validation accuracy: {k_fold_tree_accuracy:.4f}\n")
    
    # train and test forest models
    y_base = np.ones_like(y_test)

    k_forest = RandomForest(n_estimators= 5, max_depth=None, min_samples_split=1)
    k_forest_accuracy = k_fold_validation_group(k_forest, X_train_k, y_train, group = "name", k = 5)
    
    forest = RandomForest(n_estimators= 5, max_depth=None, min_samples_split=1)
    forest.fit(X_train, y_train)
    forest_predictions = forest.predict(X_test)
    forest_accuracy = forest.accuracy(forest_predictions, y_test)
    f1 = forest.f1_score(forest_predictions, y_test)
    path = "plots/confusion_matrix.png"
    cm = forest.confusion_matrix(forest_predictions, y_test, plot = True, path = path)

    print(f"k-fold forest accuracy {k_forest_accuracy:.4f}\n")
    print(f"forest accuracy: {forest_accuracy:.4f}\n")
    print(f"f1: {f1:.4f}")
    print(f"confusion matrix: {cm}")

    # accuracy if always predicting 1 
    base_acc = forest.accuracy(y_base, y_test)
    print(f"base accuracy {base_acc:.4f}\n")

if __name__=="__main__":
    main()