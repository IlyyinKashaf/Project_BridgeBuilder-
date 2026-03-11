import os
import sys
from dataclasses import dataclass

from sklearn.svm import SVC
from sklearn.metrics import classification_report, ConfusionMatrixDisplay, accuracy_score, precision_score, recall_score, f1_score, roc_auc_score
import matplotlib.pyplot as plt
import pandas as pd
import numpy as np

from src.exception import CustomException
from src.logger import logging
from src.utils import save_object

@dataclass
class ModelTrainerConfig:
    trained_model_file_path = os.path.join("artifacts", "model.pkl")

class ModelTrainer:
    def __init__(self):
        self.model_trainer_config = ModelTrainerConfig()
        logging.info("ModelTrainer initialized for classification with SVM")

    def initiate_model_trainer(self, train_array, test_array, label_encoder=None):
        """
        Initiate model training for classification (Attrition prediction) using SVM with class_weight='balanced'
        Note: train_array already contains resampled data from SMOTEENN in transformation step
        """
        try:
            logging.info("="*60)
            logging.info("STARTING MODEL TRAINING")
            logging.info("="*60)
            
            logging.info("Split training and test input data for classification")
            
            # Check if arrays are valid
            if train_array is None or test_array is None:
                raise CustomException("Train or test array is None", sys)
            
            if train_array.shape[0] == 0 or test_array.shape[0] == 0:
                raise CustomException("Train or test array is empty", sys)
            
            logging.info(f"Train array shape: {train_array.shape}")
            logging.info(f"Test array shape: {test_array.shape}")
            
            # Split into features (all columns except last) and target (last column)
            # Note: train_array already contains resampled data from transformation
            X_resampled, y_resampled = (
                train_array[:, :-1],  # All features from resampled data
                train_array[:, -1]    # Target from resampled data
            )
            
            X_test, y_test = (
                test_array[:, :-1],   # All features from test data
                test_array[:, -1]     # Target from test data
            )
            
            # Convert target to integer if it's float
            y_resampled = y_resampled.astype(int)
            y_test = y_test.astype(int)
            
            logging.info(f"Resampled training data shape: {X_resampled.shape}")
            logging.info(f"Testing data shape: {X_test.shape}")
            logging.info(f"Number of features: {X_resampled.shape[1]}")
            
            # Log target distribution
            train_dist = pd.Series(y_resampled).value_counts().to_dict()
            test_dist = pd.Series(y_test).value_counts().to_dict()
            logging.info(f"Target distribution in resampled training: {train_dist}")
            logging.info(f"Target distribution in testing: {test_dist}")

            # Instantiate an SVM classifier with class_weight='balanced'
            svm_model = SVC(
                random_state=42, 
                class_weight='balanced', 
                probability=True  # probability=True if predict_proba is needed later
            )

            # Train the SVM model on the resampled data
            print("\n" + "="*60)
            print("Training SVM model with class weights...")
            print("="*60)
            
            svm_model.fit(X_resampled, y_resampled)
            
            print("SVM model trained successfully!")
            print("="*60 + "\n")
            
            logging.info("SVM model training completed on resampled data")
            
            # Make predictions on the test data
            y_pred = svm_model.predict(X_test)
            
            # Get probability predictions for AUC
            y_proba = svm_model.predict_proba(X_test)[:, 1]
            
            # Calculate metrics
            accuracy = accuracy_score(y_test, y_pred)
            precision = precision_score(y_test, y_pred, average='weighted')
            recall = recall_score(y_test, y_pred, average='weighted')
            f1 = f1_score(y_test, y_pred, average='weighted')
            roc_auc = roc_auc_score(y_test, y_proba)
            
            # Log metrics
            logging.info("="*60)
            logging.info("SVM MODEL PERFORMANCE")
            logging.info("="*60)
            logging.info(f"Accuracy: {accuracy:.4f}")
            logging.info(f"Precision (weighted): {precision:.4f}")
            logging.info(f"Recall (weighted): {recall:.4f}")
            logging.info(f"F1 Score (weighted): {f1:.4f}")
            logging.info(f"ROC AUC: {roc_auc:.4f}")
            
            # Print classification report
            print("\n" + "="*60)
            print("CLASSIFICATION REPORT FOR SVM WITH CLASS WEIGHTS")
            print("="*60)
            target_names = label_encoder.classes_ if label_encoder else ['No Attrition', 'Attrition']
            print(classification_report(y_test, y_pred, target_names=target_names))
            
            # Display the confusion matrix
            fig, ax = plt.subplots(figsize=(8, 6))
            ConfusionMatrixDisplay.from_predictions(y_test, y_pred, ax=ax, display_labels=target_names)
            ax.set_title('Confusion Matrix for SVM with Class Weights')
            plt.show()
            
            # Save the model
            save_object(
                file_path=self.model_trainer_config.trained_model_file_path,
                obj=svm_model
            )
            
            # Verify the model was saved
            if os.path.exists(self.model_trainer_config.trained_model_file_path):
                logging.info(f"Model successfully saved at: {self.model_trainer_config.trained_model_file_path}")
            else:
                raise CustomException("Model file was not created successfully")
            
            # Prepare results
            results = {
                'model_name': 'SVM',
                'model': svm_model,
                'accuracy': accuracy,
                'precision': precision,
                'recall': recall,
                'f1_score': f1,
                'roc_auc': roc_auc,
                'model_path': self.model_trainer_config.trained_model_file_path,
                'num_features': X_resampled.shape[1]
            }
            
            logging.info("="*60)
            logging.info("MODEL TRAINING COMPLETED SUCCESSFULLY")
            logging.info("="*60)
            
            return results

        except Exception as e:
            logging.error(f"Error in model training: {str(e)}")
            import traceback
            traceback.print_exc()
            raise CustomException(e, sys)