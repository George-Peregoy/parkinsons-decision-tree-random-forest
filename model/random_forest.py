import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

class DecisionTree:
    """
    Decision tree class.

    Attributes
    ----------
    max_depth : int
        Max amount of recursive calls.
    min_samples_split : int
        Minimum samples needed to split else become a leaf.
    min_samples_leaf : int
        Minimum samples needed to be considered a valid split
    root : dict[str, any] | None = None
        Stores the entire tree. None before fit is run.

    Methods
    -------
    fit(X, y)
        Fits the model to the training data and stores the tree.
    gini(y)
        Calculates the loss using gini impurity.
    split(X, y, feature_index, threshold)
        Splits data via a mask along a certain feature and threshold.
    best_split(X, y)
        Loops over unique values and finds the best feature and threshold to split from.
    build_tree(X, y, depth)
        Recursively builds the tree.
    predict(X)
        Traverses tree and returns predictions.
    _traverse(row, node)
        Predict helper function used to traverse the tree.
    accuracy(y_pred, y_true)
        Calculates the accuracy of the tree
    """
   
    def __init__(self, max_depth: int | None = None, min_samples_split: int = 1, min_samples_leaf: int = 1) -> None:
        self.max_depth = max_depth
        self.min_samples_split = min_samples_split
        self.min_samples_leaf = min_samples_leaf

    def fit(self, X: pd.DataFrame, y: pd.DataFrame) -> None:
        """
        Fits the tree to the training data.

        Parameters
        ----------
        X : DataFrame
            Input features. Shape (n_samples, n_features).
        y : Series
            True target values. Shape (n_samples,).

        Sets
        ----
        root : dict[str, any] | None = None
            Stores the fitted tree.
        """
        self.root = self.build_tree(X, y)

    def gini(self, y: pd.Series) -> float:
        """
        Calculates gini loss.

        Parameters
        ----------
        y : Series
            True target values. Shape (n_samples,).
        
        Returns
        ------
        gini_entropy : float
            Measure of the homogeneity of y.
        """
        prob = pd.Series.value_counts(y, normalize = True)
        gini_entropy = 1 - np.sum(prob**2)
    
        return gini_entropy
    
    def split(self, X: pd.DataFrame, y: pd.Series, feature_index: int, threshold: float | int) -> tuple:
        """
        Splits the dataset into left and right.

        Parameters
        ----------
        X : DataFrame
            Input features. Shape (n_samples, n_features).
        y : Series
            True target values. Shape (n_samples,).
        feature_index : int
            Index value of feature being split.
        threshold : float | int
            Threshold value being split at.
        
        Returns
        -------
        X_left, y_left, X_right, y_right : DataFrame
            Split data.
        """

        # check for categorical data
        if len(pd.unique(X.iloc[:, feature_index])) <= 10:
           
            # create mask
            mask = X.iloc[:, feature_index] == threshold

        # Numeric data
        else:

            # Create mask
            mask = X.iloc[:, feature_index] <= threshold

        # split data
        X_left = X[mask]
        X_right = X[~mask]

        y_left = y[mask]
        y_right = y[~mask]   
        
        return X_left, y_left, X_right, y_right
    
    def best_split(self, X: pd.DataFrame, y: pd.Series) -> tuple:
        """
        Determines the best split.

        Parameters
        ----------
        X : DataFrame
            Input features. Shape (n_samples, n_features).
        y : Series
            True target values. Shape (n_samples,).

        Returns
        -------
        best_split : (feature_index, threshold, X_left, y_left, X_right, y_right)
        """

        best_split = None
        best_gini = float('inf')
        for feature_index in range(len(X.columns)):

            # Check categorical 
            if len(pd.unique(X.iloc[:, feature_index])) <= 10:

                for threshold in pd.unique(X.iloc[:, feature_index]):
                    
                   X_left, y_left, X_right, y_right = self.split(X, y, feature_index, threshold)
                   
                   if len(X_left) < self.min_samples_leaf or len(X_right) < self.min_samples_leaf:
                        continue
                   
                   weighted_gini = (
                                    (len(X_left) / (len(X_left) + len(X_right))) * self.gini(y_left) +
                                    (len(X_right) / (len(X_left) + len(X_right))) * self.gini(y_right)
                                    )
            
                   if weighted_gini <= best_gini:
                       best_gini = weighted_gini
                       is_categorical = True
                       best_split = (feature_index, threshold, X_left, y_left, X_right, y_right, is_categorical)

            # numeric
            else:
                
                # Use midpoints to reduce time
                values = np.sort(pd.unique(X.iloc[:, feature_index]))
                thresholds = (values[:-1] + values[1:]) / 2
                for threshold in thresholds:
                    
                    X_left, y_left, X_right, y_right = self.split(X, y, feature_index, threshold)
                    
                    if len(X_left) < self.min_samples_leaf or len(X_right) < self.min_samples_leaf:
                        continue

                    weighted_gini = (
                                    (len(X_left) / (len(X_left) + len(X_right))) * self.gini(y_left) +
                                    (len(X_right) / (len(X_left) + len(X_right))) * self.gini(y_right)
                                    )
            
                
                    if weighted_gini <= best_gini:
                        best_gini = weighted_gini
                        is_categorical = False
                        best_split = (feature_index, threshold, X_left, y_left, X_right, y_right, is_categorical)
                    
        if best_split is None:
            return None

        return best_split
    
    def build_tree(self, X: pd.DataFrame, y: pd.Series, depth: int = 0) -> int | dict:
        """
        Builds the tree and determines whether to split or make a leaf node.

        Parameters
        ----------
        X : DataFrame
            Input features. Shape (n_samples, n_features).
        y : Series
            True target values. Shape (n_samples,).
        depth : int
            Current depth of tree.

        Returns
        -------
        int | dict
            Majority class label if leaf, or dict with keys
            {"feature_index", "threshold", "left_tree", "right_tree"} if internal node.
        """

        if  self.max_depth is not None and depth >= self.max_depth:
            return (y.value_counts()).idxmax()
        
        if len(y) < self.min_samples_split:
            return (y.value_counts()).idxmax()
        
        if self.gini(y) == 0:
            return (y.value_counts()).idxmax()
        
        split = self.best_split(X = X, y = y)

        if split is None:
            return (y.value_counts()).idxmax()
        
        feature_index, threshold, X_left, y_left, X_right, y_right, is_categorical = split

        left_tree = self.build_tree(X_left, y_left, depth = depth + 1)
        right_tree = self.build_tree(X_right, y_right, depth = depth + 1)

        return {"feature_index" : feature_index,
                "threshold" : threshold,
                "left_tree" : left_tree,
                "right_tree" : right_tree,
                "is_categorical" : is_categorical
                }
    
    def predict(self, X: pd.DataFrame) -> list:
        """
        Predict value given input features.

        Parameters
        ----------
        X : DataFrame
            Input features. Shape (n_samples, n_features).

        Returns
        -------
        predictions : list
            Predicted target values.
        """
        predictions = []
        
        for _, row in X.iterrows():
            predictions.append(self._traverse(row, self.root))
        
        return predictions

    def _traverse(self, row: pd.Series, node: int | dict) -> int | dict:
        """
        Helper function for predict navigate tree.

        Parameters
        ----------
        row : Series
            Sample row. Shape (1, n_features).
        node : int | dict 
            int if leaf node else dict of branches.
        
        Returns
        -------
        int | dict
            Majority class label if leaf, or dict with keys
            {"feature_index", "threshold", "left_tree", "right_tree"} if internal node.
        """
        
        if not isinstance(node, dict):
                return node
        
        if node["is_categorical"]:
            if row.iloc[node["feature_index"]] == node["threshold"]:
                return self._traverse(row, node["left_tree"])
            else:
                return self._traverse(row, node["right_tree"])
        else:
            if row.iloc[node["feature_index"]] <= node["threshold"]:
                return self._traverse(row, node["left_tree"])
            
            else:
                return self._traverse(row, node["right_tree"])
        
    def accuracy(self, y_pred: pd.Series, y_true: pd.Series) -> float:
        """
        Calculates accuracy.

        Parameters
        ----------
        y_pred : Series
            Predicted values. Shape (n_samples,).
        y_true : Series
            True target values. Shape (n_samples,).
        
        Returns
        -------
        accuracy : float
            Accuracy of predictions.
        """
        y_pred = np.array(y_pred)
        y_true = np.array(y_true).ravel()
        
        return np.mean(y_pred == y_true)

class RandomForest:
    """
    Random forest class.

    Attributes
    ----------
    trees : list
        List of DecisionTrees.
    n_estimators : int
        Number of trees in forest.
    max_depth : int | None = None
        Max recursive calls for each tree.
    min_samples_split : int
        Minimum samples needed to split else become a leaf for each tree.
    min_samples_leaf : int
        Minimum samples needed to be considered a valid split for each tree.

    Methods
    -------
    fit(X, y)
        Fits the random forest to the data.
    bootstrap(X, y)
        Shuffles data with replacement.
    predict(X)
        Trees vote and most common prediction for each sample is chosen.
    accuracy(y_pred, y_true)
        Calculates accuracy of forest.
    confusion_matrix(y_pred, y_true, plot, save, path)
        Calculates the confusion matrix for each class and plots it as a heatmap.
    f1_score(y_pred, y_true)
        Calculates the weighted f1 score.
    """

    def __init__(self, n_estimators: int = 1, max_depth: int | None = None, min_samples_split: int = 1, min_samples_leaf: int = 1) -> None:
        self.trees = []
        self.n_estimators = n_estimators
        self.max_depth = max_depth
        self.min_samples_split = min_samples_split
        self.min_samples_leaf = min_samples_leaf

    def fit(self, X: pd.DataFrame, y: pd.Series) -> None:
        """
        Fits the tree to the data.

        Parameters
        ----------
        X : DataFrame
            Input features. Shape (n_samples, n_features).
        y : Series
            True target values. Shape (n_samples,).
        
        Sets
        ----
        trees : list
            Appends each tree to the trees list.
        """
    
        for _ in range(self.n_estimators):
            tree = DecisionTree(max_depth = self.max_depth, min_samples_split = self.min_samples_split, min_samples_leaf = self.min_samples_leaf)
            boot_X, boot_y = self.bootstrap(X, y)
            tree.fit(boot_X, boot_y)
            self.trees.append(tree)

    def bootstrap(self, X: pd.DataFrame, y: pd.DataFrame) -> tuple:
        """
        Shuffles data with replacement.

        Parameters
        ----------
        X : DataFrame
            Input features. Shape (n_samples, n_features).
        y : Series
            True target values. Shape (n_samples,).
        
        Returns
        -------
        X_boot, y_boot : DataFrame, Series
            Shuffled data.
        """
        indices = np.random.choice(len(X), size = len(X), replace = True)
        X_boot = X.iloc[indices]
        y_boot = y.iloc[indices]

        return X_boot, y_boot

    def predict(self, X: pd.DataFrame) -> pd.Series:
        """
        Predicts values given input features.

        Parameters
        ----------
        X : DataFrame
            Input features. Shape (n_samples, n_features).

        Returns
        -------
        final_predictions : Series
            Series of predicted values.
        """
        
        all_predictions = pd.DataFrame([tree.predict(X) for tree in self.trees])
        
        # Mode makes trees vote, iloc[0] arbitrarily picks first value in case of tie.
        final_predictions = all_predictions.mode(axis = 0).iloc[0]
        
        return final_predictions
    
    def accuracy(self, y_pred: pd.DataFrame, y_true: pd.DataFrame) -> float:
        """
        Calculates accuracy.

        Parameters
        ----------
        y_pred : Series
            Predicted values. Shape (n_samples,).
        y_true : Series
            True target values. Shape (n_samples,).
        
        Returns
        -------
        accuracy : float
            Accuracy of predictions.
        """
        y_pred = np.array(y_pred)
        y_true = np.array(y_true).ravel()
        
        return np.mean(y_pred == y_true)
    
    def confusion_matrix(self, y_pred: pd.Series, y_true: pd.Series, plot: bool = False, save: bool = False, path: str | None = None) -> np.ndarray:
        """
        Calculates confusion matrix for all classes and optionally plots (heatmap) and saves it.

        Parameters
        ----------
        y_pred : Series
            Predicted values. Shape (n_samples,).
        y_true : Series
            True target values. Shape (n_samples,).
        plot : bool
            Determines whether to plot the confusion matrix.
        save : bool
            Determines whether to save the plot.
        path : str | None
            Determines where to save the plot.

        Returns
        -------
        cm : numpy.ndarray
            Confusion matrix array.
        """

        if save == True and plot == False:
            raise ValueError("Plot must be True to save")
        
        if save == True and path is None:
            raise ValueError("Must specify a path if save = True")
        
        if path is not None and save == False:
            save = True
        
        n_classes = len(np.unique(y_true))
        cm = np.zeros((n_classes, n_classes))

        for true, pred in zip(y_true, y_pred):
            cm[true, pred] += 1

        if plot:
            names = [str(x) for x in np.unique(y_true)]
            cm_df = pd.DataFrame(cm, index = names, columns = names)
            sns.heatmap(cm_df, cmap = "Blues", annot = True)
            plt.xlabel("True label")
            plt.ylabel("Predicted label")
            plt.title("Confusion Matrix")

            if save:
                plt.savefig(path)
            
            plt.show()

        return cm
        
    def f1_score(self, y_pred: pd.Series, y_true: pd.Series) -> float:
        """
        Calculates weighted f1 score.

        Parameters
        ----------
        y_pred : Series
            Predicted values. Shape (n_samples,).
        y_true : Series
            True target values. Shape (n_samples,).
        
        Returns
        -------
        f1_score : float
            Weighted f1 score.
        """        
        classes = np.unique(y_true)
        f1s = []
        supports = []

        for c in classes:
            
            TP = np.sum((y_pred == c) & (y_true == c))
            FP = np.sum((y_pred == c) & (y_true != c))
            FN = np.sum((y_pred != c) & (y_true == c))

            precision = TP / (TP + FP) if (TP + FP) > 0 else 0
            recall = TP / (TP + FN) if (TP + FN) > 0 else 0

            f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0
            f1s.append(f1)
            supports.append(np.sum(y_true == c))

        return np.average(f1s, weights = supports)








        
        


