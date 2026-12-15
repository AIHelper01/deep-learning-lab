# 训练时学到的填值和缩放规则，应用到其他数据时不要重新学。
"""Titanic preprocessing shared by both notebooks and loaded pipelines."""

from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.utils.validation import check_is_fitted

import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler

def titanic_feature_engineering(df, onehot_pclass=False, scaler=None, is_train=True, age_median=None, fare_median=None):
    """
    Titanic feature engineering
    Parameters:
        df: the input DataFrame
        onehot_pclass: whether to one-hot encode Pclass (default False)
        scaler: a fitted StandardScaler (returned for the training set, reused for the test set)
        is_train: whether this is the training set (decides whether the scaler is fitted)
        age_median: the median Age of the training set (reused for the test set)
        fare_median: the median Fare of the training set (reused for the test set)
    Returns:
        df_new: the DataFrame after feature engineering
        scaler: the fitted StandardScaler
        age_median: the median Age
        fare_median: the median Fare
    """
    # 先复制，避免预处理把原表一起改掉。
    df = df.copy()

    # ========== Sex (binary -> 0/1) ==========
    df["Sex"] = df["Sex"].map({"male": 0, "female": 1}).astype(int)

    # ========== Embarked (nominal -> one-hot) ==========
    df["Embarked"] = df["Embarked"].fillna("U")  # encode missing values as "U"
    df = pd.get_dummies(df, columns=["Embarked"], prefix="Embarked")

    # ========== Pclass (ordinal) ==========
    if onehot_pclass:
        df = pd.get_dummies(df, columns=["Pclass"], prefix="Pclass")
    # otherwise keep the original integers 1/2/3

    # ========== Age (continuous + is-child flag) ==========
    if is_train:
        age_median = df["Age"].median()
    df["Age"] = df["Age"].fillna(age_median)
    df["IsChild"] = (df["Age"] < 16).astype(int)

    # ========== SibSp / Parch + FamilySize ==========
    df["FamilySize"] = df["SibSp"] + df["Parch"] + 1

    # ========== Fare (continuous -> log + standardisation) ==========
    if is_train:
        fare_median = df["Fare"].median()
    df["Fare"] = df["Fare"].fillna(fare_median)
    df["Fare"] = df["Fare"].map(lambda x: np.log(x + 1))

    # ========== Drop the irrelevant fields ==========
    drop_cols = ["PassengerId", "Name", "Ticket", "Cabin"]
    df = df.drop([c for c in drop_cols if c in df.columns], axis=1)

    # ========== Standardise the numeric features ==========
    num_features = ["Age", "Fare", "FamilySize"]
    if is_train:
        scaler = StandardScaler()
        df[num_features] = scaler.fit_transform(df[num_features])
    else:
        df[num_features] = scaler.transform(df[num_features])

    return df, scaler, age_median, fare_median


class TitanicFoldFeatures(TransformerMixin, BaseEstimator):
    def fit(self, rows, y=None):
        # 每次 fit 都只从传进来的训练折学参数。
        encoded, self.scaler_, self.age_median_, self.fare_median_ = titanic_feature_engineering(
            rows, is_train=True
        )
        self.columns_ = encoded.drop(columns="Survived", errors="ignore").columns
        return self

    def transform(self, rows):
        check_is_fitted(self, "columns_")
        encoded, _, _, _ = titanic_feature_engineering(
            rows, scaler=self.scaler_, is_train=False,
            age_median=self.age_median_, fare_median=self.fare_median_
        )
        # 某一批没出现的类别列补 0，列顺序仍与训练时一致。
        return encoded.reindex(columns=self.columns_, fill_value=0)
