import os
import sys
import pickle
import numpy as np
import pandas as pd

from src.exception import CustomException
from src.logger import logging


def save_object(file_path, obj):
    """
    Save a Python object to a pickle file

    Args:
        file_path: Path where the object will be saved
        obj: Python object to save
    """
    try:
        dir_path = os.path.dirname(file_path)

        os.makedirs(dir_path, exist_ok=True)

        with open(file_path, "wb") as file_obj:
            pickle.dump(obj, file_obj)

        logging.info(f"Object saved successfully at {file_path}")

    except Exception as e:
        raise CustomException(e, sys)


def load_object(file_path):
    """
    Load a Python object from a pickle file

    Args:
        file_path: Path to the pickle file

    Returns:
        Loaded Python object
    """
    try:
        if not os.path.exists(file_path):
            raise Exception(f"File does not exist: {file_path}")

        with open(file_path, "rb") as file_obj:
            obj = pickle.load(file_obj)

        logging.info(f"Object loaded successfully from {file_path}")
        return obj

    except Exception as e:
        raise CustomException(e, sys)


def evaluate_models(X_train, y_train, X_test, y_test, models, params=None):
    """
    Evaluate multiple models and return their performance scores

    Args:
        X_train: Training features
        y_train: Training target
        X_test: Test features
        y_test: Test target
        models: Dictionary of model names and model objects
        params: Dictionary of hyperparameters for each model (optional)

    Returns:
        Dictionary of model names and their scores
    """
    try:
        from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score
        from sklearn.model_selection import GridSearchCV

        report = {}

        for model_name, model in models.items():
            logging.info(f"Training {model_name}")

            # Hyperparameter tuning if params provided
            if params and model_name in params:
                gs = GridSearchCV(model, params[model_name], cv=3, n_jobs=-1, verbose=1)
                gs.fit(X_train, y_train)
                model = gs.best_estimator_

                logging.info(f"Best params for {model_name}: {gs.best_params_}")
            else:
                model.fit(X_train, y_train)

            # Predictions
            y_train_pred = model.predict(X_train)
            y_test_pred = model.predict(X_test)

            # Evaluation metrics
            train_score = accuracy_score(y_train, y_train_pred)
            test_score = accuracy_score(y_test, y_test_pred)

            report[model_name] = {
                'train_accuracy': train_score,
                'test_accuracy': test_score,
                'model': model
            }

            logging.info(f"{model_name} - Train Accuracy: {train_score:.4f}, Test Accuracy: {test_score:.4f}")

        return report

    except Exception as e:
        raise CustomException(e, sys)
