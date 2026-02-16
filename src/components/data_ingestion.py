import os
import sys
from src.exception import CustomException
from src.logger import logging
import pandas as pd
from sklearn.model_selection import train_test_split
from dataclasses import dataclass


@dataclass
class DataIngestionConfig:
    """
    Configuration for data ingestion paths
    """
    train_data_path: str = os.path.join('artifacts', "train.csv")
    test_data_path: str = os.path.join('artifacts', "test.csv")
    raw_data_path: str = os.path.join('artifacts', "data.csv")


class DataIngestion:
    def __init__(self):
        self.ingestion_config = DataIngestionConfig()

    def initiate_data_ingestion(self, source_path: str):
        """
        Reads data from source CSV, splits into train/test, and saves to artifacts

        Args:
            source_path: Path to the source CSV file

        Returns:
            tuple: (train_data_path, test_data_path)
        """
        logging.info("Entered the data ingestion method or component")
        try:
            # Read the dataset
            df = pd.read_csv(source_path)
            logging.info(f'Read the dataset from {source_path}')
            logging.info(f'Dataset shape: {df.shape}')

            # Create artifacts directory if it doesn't exist
            os.makedirs(os.path.dirname(self.ingestion_config.train_data_path), exist_ok=True)

            # Save raw data
            df.to_csv(self.ingestion_config.raw_data_path, index=False, header=True)
            logging.info(f"Raw data saved to {self.ingestion_config.raw_data_path}")

            # Train test split
            logging.info("Initiating train test split")
            train_set, test_set = train_test_split(df, test_size=0.2, random_state=42)

            # Save train and test data
            train_set.to_csv(self.ingestion_config.train_data_path, index=False, header=True)
            test_set.to_csv(self.ingestion_config.test_data_path, index=False, header=True)

            logging.info(f"Train set shape: {train_set.shape}")
            logging.info(f"Test set shape: {test_set.shape}")
            logging.info("Data ingestion completed successfully")

            return (
                self.ingestion_config.train_data_path,
                self.ingestion_config.test_data_path
            )

        except Exception as e:
            raise CustomException(e, sys)


if __name__ == "__main__":
    # Example usage
    obj = DataIngestion()
    train_data, test_data = obj.initiate_data_ingestion(
        source_path="customer_data.csv"
    )
    print(f"Train data saved at: {train_data}")
    print(f"Test data saved at: {test_data}")
