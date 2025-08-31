import pandas as pd
import numpy as np
import os

def process():
    """
    Preprocessing the raw parkinsons dataset for machine learning.

    Steps
    -----
    1. Import raw data.
    2. Group data by subject name.
    3. Split groups into training and testing datasets. Shuffle based in group.
    4. Export data.

    Notes
    -----
    - Keep name column for use in k-fold validation. Dropped in main.
    """

    # import raw data
    os.makedirs("../data/raw_data", exist_ok=True)
    df = pd.read_csv("../data/raw_data/parkinsons.data")

    # encode name column by subject name
    df["name"] = df["name"].str.extract(r"(S\d+)")
    df["name"] = df["name"].astype("category").cat.codes

    # shuffle and split data into training and testing datasets by subject name
    rng = np.random.default_rng(seed = 42)
    rand_group = rng.permutation(df["name"].unique())

    train_group = rand_group[:int(len(rand_group) * 0.8)]
    test_group = rand_group[int(len(rand_group) * 0.8):]

    df_train = df[df["name"].isin(train_group)].sample(frac=1, random_state=42).reset_index(drop=True)
    df_test = df[df["name"].isin(test_group)].sample(frac=1, random_state=42).reset_index(drop=True)

    # export processed data
    os.makedirs("../data/processed_data", exist_ok=True)
    df_train.to_csv("../data/processed_data/training_data.csv", index = False)
    df_test.to_csv("../data/processed_data/testing_data.csv", index = False)

if __name__=="__main__":
    process()