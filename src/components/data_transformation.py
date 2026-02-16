import sys
import os
import numpy as np
import pandas as pd
from dataclasses import dataclass
from sklearn.impute import SimpleImputer, KNNImputer
from sklearn.preprocessing import StandardScaler, LabelEncoder, OneHotEncoder
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.feature_selection import VarianceThreshold, SelectKBest, mutual_info_classif, chi2

from src.exception import CustomException
from src.logger import logging
from src.utils import save_object


@dataclass
class DataTransformationConfig:
    preprocessor_obj_file_path = os.path.join('artifacts', "preprocessor.pkl")


class DataTransformation:
    def __init__(self):
        self.data_transformation_config = DataTransformationConfig()

    def get_numerical_categorical_columns(self, df):
        """
        Identify numerical and categorical columns
        """
        try:
            # Identify numerical columns (excluding ID columns)
            numerical_cols = df.select_dtypes(include=['int64', 'float64']).columns.tolist()

            # Remove ID and key columns from numerical
            id_keywords = ['NUM', 'ID', 'KEY', 'CD']
            numerical_cols = [col for col in numerical_cols
                            if not any(keyword in col.upper() for keyword in id_keywords)]

            # Identify categorical columns
            categorical_cols = df.select_dtypes(include=['object', 'str']).columns.tolist()

            # Remove columns with very high missing values (>95%)
            missing_threshold = 0.95
            high_missing_cols = df.columns[df.isnull().sum() / len(df) > missing_threshold].tolist()

            numerical_cols = [col for col in numerical_cols if col not in high_missing_cols]
            categorical_cols = [col for col in categorical_cols if col not in high_missing_cols]

            logging.info(f"Numerical columns: {len(numerical_cols)}")
            logging.info(f"Categorical columns: {len(categorical_cols)}")
            logging.info(f"Dropped high missing columns: {len(high_missing_cols)}")

            return numerical_cols, categorical_cols, high_missing_cols

        except Exception as e:
            raise CustomException(e, sys)

    def handle_outliers(self, df, numerical_cols, method='iqr', threshold=1.5):
        """
        Detect and handle outliers using IQR method

        Args:
            df: DataFrame
            numerical_cols: List of numerical columns
            method: 'iqr' or 'zscore'
            threshold: IQR multiplier (default 1.5) or Z-score threshold (default 3)

        Returns:
            DataFrame with outliers handled
        """
        try:
            df_copy = df.copy()

            for col in numerical_cols:
                if col not in df_copy.columns:
                    continue

                if method == 'iqr':
                    Q1 = df_copy[col].quantile(0.25)
                    Q3 = df_copy[col].quantile(0.75)
                    IQR = Q3 - Q1

                    lower_bound = Q1 - threshold * IQR
                    upper_bound = Q3 + threshold * IQR

                    # Cap outliers instead of removing them
                    df_copy[col] = df_copy[col].clip(lower=lower_bound, upper=upper_bound)

                elif method == 'zscore':
                    mean = df_copy[col].mean()
                    std = df_copy[col].std()

                    lower_bound = mean - threshold * std
                    upper_bound = mean + threshold * std

                    df_copy[col] = df_copy[col].clip(lower=lower_bound, upper=upper_bound)

            logging.info(f"Outliers handled using {method} method")
            return df_copy

        except Exception as e:
            raise CustomException(e, sys)

    def clean_data(self, df):
        """
        Perform initial data cleaning
        """
        try:
            df_copy = df.copy()

            # Convert date columns to datetime if needed
            date_cols = [col for col in df_copy.columns if 'DT' in col or 'DATE' in col]
            for col in date_cols:
                if df_copy[col].dtype == 'object':
                    try:
                        df_copy[col] = pd.to_datetime(df_copy[col], errors='coerce')
                    except:
                        pass

            # Handle specific data quality issues
            # Replace empty strings with NaN
            df_copy.replace('', np.nan, inplace=True)
            df_copy.replace('-UNK-', np.nan, inplace=True)

            # Handle phone number columns (convert to string)
            phone_cols = [col for col in df_copy.columns if 'PHONE' in col]
            for col in phone_cols:
                if col in df_copy.columns:
                    df_copy[col] = df_copy[col].astype(str)

            logging.info("Data cleaning completed")
            return df_copy

        except Exception as e:
            raise CustomException(e, sys)

    def categorize_categorical_columns(self, df, categorical_cols):
        """
        Categorize categorical columns into binary, low cardinality, and high cardinality

        Args:
            df: DataFrame
            categorical_cols: List of categorical columns

        Returns:
            Tuple of (binary_cols, low_cardinality_cols, high_cardinality_cols)
        """
        try:
            binary_cols = []
            low_cardinality_cols = []
            high_cardinality_cols = []

            for col in categorical_cols:
                if col not in df.columns:
                    continue

                n_unique = df[col].nunique()

                if n_unique == 2:
                    binary_cols.append(col)
                elif n_unique <= 10:
                    low_cardinality_cols.append(col)
                else:
                    high_cardinality_cols.append(col)

            logging.info(f"Binary columns: {len(binary_cols)}")
            logging.info(f"Low cardinality columns (<= 10 categories): {len(low_cardinality_cols)}")
            logging.info(f"High cardinality columns (> 10 categories): {len(high_cardinality_cols)}")

            return binary_cols, low_cardinality_cols, high_cardinality_cols

        except Exception as e:
            raise CustomException(e, sys)

    def select_features(self, X_train, y_train, X_test, method='variance', k=50):
        """
        Perform feature selection

        Args:
            X_train: Training features (numpy array or DataFrame)
            y_train: Training target
            X_test: Test features
            method: 'variance', 'mutual_info', or 'chi2'
            k: Number of top features to select

        Returns:
            Selected X_train, X_test, and selected feature indices
        """
        try:
            if method == 'variance':
                # Remove low variance features
                selector = VarianceThreshold(threshold=0.01)
                X_train_selected = selector.fit_transform(X_train)
                X_test_selected = selector.transform(X_test)
                selected_features = selector.get_support(indices=True)

            elif method == 'mutual_info':
                # Select k best features based on mutual information
                selector = SelectKBest(score_func=mutual_info_classif, k=min(k, X_train.shape[1]))
                X_train_selected = selector.fit_transform(X_train, y_train)
                X_test_selected = selector.transform(X_test)
                selected_features = selector.get_support(indices=True)

            elif method == 'chi2':
                # Select k best features based on chi-squared test
                # Note: Requires non-negative features
                selector = SelectKBest(score_func=chi2, k=min(k, X_train.shape[1]))
                X_train_selected = selector.fit_transform(X_train, y_train)
                X_test_selected = selector.transform(X_test)
                selected_features = selector.get_support(indices=True)

            else:
                logging.info(f"No feature selection applied")
                return X_train, X_test, None

            logging.info(f"Feature selection using {method}: {X_train.shape[1]} -> {X_train_selected.shape[1]} features")

            return X_train_selected, X_test_selected, selected_features

        except Exception as e:
            logging.warning(f"Feature selection failed: {str(e)}. Returning original features.")
            return X_train, X_test, None

    def get_data_transformer_object(self, numerical_cols, categorical_cols,
                                   imputation_method='mean', encode_categorical=True):
        """
        Create preprocessing pipeline for numerical and categorical columns

        Args:
            numerical_cols: List of numerical columns
            categorical_cols: List of categorical columns
            imputation_method: 'mean' or 'knn'
            encode_categorical: Whether to apply One-Hot Encoding to categorical columns

        Returns:
            ColumnTransformer object
        """
        try:
            # Numerical Pipeline
            if imputation_method == 'mean':
                num_pipeline = Pipeline(
                    steps=[
                        ("imputer", SimpleImputer(strategy="mean")),
                        ("scaler", StandardScaler())
                    ]
                )
            elif imputation_method == 'knn':
                num_pipeline = Pipeline(
                    steps=[
                        ("imputer", KNNImputer(n_neighbors=5)),
                        ("scaler", StandardScaler())
                    ]
                )
            else:
                raise ValueError(f"Unknown imputation method: {imputation_method}")

            # Categorical Pipeline with One-Hot Encoding
            if encode_categorical:
                cat_pipeline = Pipeline(
                    steps=[
                        ("imputer", SimpleImputer(strategy="most_frequent")),
                        ("encoder", OneHotEncoder(handle_unknown='ignore', sparse_output=False))
                    ]
                )
            else:
                # Without encoding (for compatibility)
                cat_pipeline = Pipeline(
                    steps=[
                        ("imputer", SimpleImputer(strategy="most_frequent")),
                    ]
                )

            logging.info(f"Numerical columns: {len(numerical_cols)}")
            logging.info(f"Categorical columns: {len(categorical_cols)}")
            logging.info(f"Imputation method: {imputation_method}")
            logging.info(f"Categorical encoding: {encode_categorical}")

            preprocessor = ColumnTransformer(
                transformers=[
                    ("num_pipeline", num_pipeline, numerical_cols),
                    ("cat_pipeline", cat_pipeline, categorical_cols)
                ],
                remainder='drop'  # Drop columns not specified
            )

            return preprocessor

        except Exception as e:
            raise CustomException(e, sys)

    def initiate_data_transformation(self, train_path, test_path, target_column=None,
                                    outlier_method='iqr', imputation_method='mean',
                                    encode_categorical=True, feature_selection_method=None,
                                    n_features=50):
        """
        Main data transformation function

        Args:
            train_path: Path to training data
            test_path: Path to test data
            target_column: Name of target column (if any)
            outlier_method: 'iqr' or 'zscore'
            imputation_method: 'mean' or 'knn'
            encode_categorical: Whether to apply One-Hot Encoding
            feature_selection_method: 'variance', 'mutual_info', 'chi2', or None
            n_features: Number of features to select (for mutual_info/chi2)

        Returns:
            Transformed train and test arrays, and preprocessor object path
        """
        try:
            logging.info("Starting data transformation")

            # Read data
            train_df = pd.read_csv(train_path, low_memory=False)
            test_df = pd.read_csv(test_path, low_memory=False)

            logging.info(f"Train data shape: {train_df.shape}")
            logging.info(f"Test data shape: {test_df.shape}")

            # Clean data
            logging.info("Cleaning data")
            train_df = self.clean_data(train_df)
            test_df = self.clean_data(test_df)

            # Separate target column if specified
            if target_column and target_column in train_df.columns:
                logging.info(f"Separating target column: {target_column}")
                target_train = train_df[target_column]
                target_test = test_df[target_column]

                # Encode target if it's categorical
                if target_train.dtype == 'object' or target_train.dtype.name == 'category':
                    le = LabelEncoder()
                    target_train = le.fit_transform(target_train)
                    target_test = le.transform(target_test)
                    logging.info(f"Target encoded: {le.classes_}")

                train_df = train_df.drop(columns=[target_column])
                test_df = test_df.drop(columns=[target_column])
            else:
                target_train = None
                target_test = None

            # Get column types
            numerical_cols, categorical_cols, dropped_cols = self.get_numerical_categorical_columns(train_df)

            # Drop high missing columns
            train_df = train_df.drop(columns=dropped_cols, errors='ignore')
            test_df = test_df.drop(columns=dropped_cols, errors='ignore')

            # Categorize categorical columns for better encoding strategy
            if encode_categorical and len(categorical_cols) > 0:
                binary_cols, low_card_cols, high_card_cols = self.categorize_categorical_columns(
                    train_df, categorical_cols
                )
                # Drop high cardinality columns to avoid explosion of features
                if len(high_card_cols) > 0:
                    logging.info(f"Dropping high cardinality columns: {high_card_cols}")
                    train_df = train_df.drop(columns=high_card_cols)
                    test_df = test_df.drop(columns=high_card_cols)
                    categorical_cols = [col for col in categorical_cols if col not in high_card_cols]

            # Handle outliers in numerical columns
            logging.info(f"Handling outliers using {outlier_method} method")
            train_df = self.handle_outliers(train_df, numerical_cols, method=outlier_method)
            test_df = self.handle_outliers(test_df, numerical_cols, method=outlier_method)

            # Get preprocessing object
            logging.info("Creating preprocessing pipeline")
            preprocessing_obj = self.get_data_transformer_object(
                numerical_cols,
                categorical_cols,
                imputation_method=imputation_method,
                encode_categorical=encode_categorical
            )

            # Fit and transform
            logging.info("Fitting and transforming training data")
            train_arr = preprocessing_obj.fit_transform(train_df)

            logging.info("Transforming test data")
            test_arr = preprocessing_obj.transform(test_df)

            logging.info(f"After encoding - Train: {train_arr.shape}, Test: {test_arr.shape}")

            # Feature selection
            if feature_selection_method and target_train is not None:
                logging.info(f"Applying feature selection: {feature_selection_method}")
                train_arr, test_arr, selected_features = self.select_features(
                    train_arr, target_train, test_arr,
                    method=feature_selection_method,
                    k=n_features
                )

            # Add target column back if it exists
            if target_train is not None:
                train_arr = np.c_[train_arr, np.array(target_train)]
                test_arr = np.c_[test_arr, np.array(target_test)]

            # Save preprocessing object
            save_object(
                file_path=self.data_transformation_config.preprocessor_obj_file_path,
                obj=preprocessing_obj
            )

            logging.info(f"Preprocessor saved to {self.data_transformation_config.preprocessor_obj_file_path}")
            logging.info(f"Final transformed train shape: {train_arr.shape}")
            logging.info(f"Final transformed test shape: {test_arr.shape}")

            return (
                train_arr,
                test_arr,
                self.data_transformation_config.preprocessor_obj_file_path,
            )

        except Exception as e:
            raise CustomException(e, sys)


if __name__ == "__main__":
    # Example usage
    obj = DataTransformation()

    train_arr, test_arr, preprocessor_path = obj.initiate_data_transformation(
        train_path="artifacts/train.csv",
        test_path="artifacts/test.csv",
        target_column="MEMBERSHIP_STATUS_CD",  # Example target
        outlier_method='iqr',                   # or 'zscore'
        imputation_method='mean',               # or 'knn'
        encode_categorical=True,                # Apply One-Hot Encoding
        feature_selection_method='variance',    # 'variance', 'mutual_info', 'chi2', or None
        n_features=50                           # Number of features to select
    )

    print(f"\n{'='*60}")
    print(f"✅ Transformation Complete!")
    print(f"{'='*60}")
    print(f"Train shape: {train_arr.shape}")
    print(f"Test shape: {test_arr.shape}")
    print(f"Preprocessor saved at: {preprocessor_path}")
    print(f"{'='*60}\n")
