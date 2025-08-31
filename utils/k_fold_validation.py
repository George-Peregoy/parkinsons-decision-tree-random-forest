import pandas as pd
import numpy as np

def k_fold_validation_group(model, X: pd.DataFrame, y: pd.Series, group: str, k: int = 5) -> float:
    """
    k-fold validation for a decision tree / random forest by group.

    Parameters
    ---------
    model : DecisionTree | RandomForest
        Model for k-fold validation
    X : DataFrame
        Inpute features.
    y : Series
        True target values.
    group : str
        Group identifier to split by
    k : int
        Number of folds

    Returns
    -------
    val_accuracy : float
        Averaged accuracy of k-folds.
    """
    groups = pd.unique(X[group])
    num_groups = len(groups)
    num_fold_groups = num_groups // k
    remainder = num_groups % k

    rng = np.random.default_rng(seed=42)
    rand_group = rng.permutation(groups)
    
    fold_group_list = []
    start = 0

    # split data
    for i in range(k):
        end = start + num_fold_groups + (1 if i <  remainder else 0)
        fold_group_list.append(rand_group[start:end])
        start = end
    
    val_accuracy = 0
    for i in range(k):

        val_X_data = X[X[group].isin(fold_group_list[i])]
        val_y_data = y[X[group].isin(fold_group_list[i])]

        train_X_data = X[~X[group].isin(fold_group_list[i])]
        train_y_data = y[~X[group].isin(fold_group_list[i])]

        val_X_data = val_X_data.drop(columns = group)
        train_X_data = train_X_data.drop(columns = group)

        model.fit(train_X_data, train_y_data)
        predictions = model.predict(val_X_data)
        accuracy = model.accuracy(predictions, val_y_data)

        val_accuracy += accuracy
    
    return val_accuracy / k