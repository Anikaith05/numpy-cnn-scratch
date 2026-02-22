import numpy as np
from sklearn.datasets import load_digits
from sklearn.model_selection import train_test_split


def load_and_preprocess_data():
    digits = load_digits()

    X = digits.images
    y = digits.target

    X = (X / 16.0) - 0.5

    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

    return X_train, X_test, y_train, y_test