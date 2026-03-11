import sys
from dataclasses import dataclass

import numpy as np 
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler, PowerTransformer, LabelEncoder
from sklearn.feature_selection import VarianceThreshold

from src.exception import CustomException
from src.logger import logging
import os

from src.utils import save_object

# Try to import SMOTEENN, but provide a fallback if not available
try:
    from imblearn.combine import SMOTEENN
    IMBLEARN_AVAILABLE = True
    logging.info("imbalanced-learn successfully imported")
except ImportError:
    IMBLEARN_AVAILABLE = False
    logging.warning("imbalanced-learn not installed. SMOTEENN will not be available.")
    # Create a dummy class as fallback
    class SMOTEENN:
        def __init__(self, random_state=42):
            self.random_state = random_state
            logging.warning("Using dummy SMOTEENN (no resampling will be applied)")
        
        def fit_resample(self, X, y):
            logging.warning("SMOTEENN not available - returning original data")
            return X, y

@dataclass
class DataTransformationConfig:
    preprocessor_obj_file_path = os.path.join('artifacts', "preprocessor.pkl")

class DataTransformation:
    def __init__(self):
        self.data_transformation_config = DataTransformationConfig()
        self.label_encoder = LabelEncoder()
        self.variance_selector = VarianceThreshold(threshold=0.0)
        self.smoteenn = SMOTEENN(random_state=42)
        
        if not IMBLEARN_AVAILABLE:
            logging.warning("Running without SMOTEENN. Install imbalanced-learn for better class imbalance handling.")

    def get_data_transformer_object(self):
        '''
        This function is responsible for data transformation for HR Employee Attrition prediction
        '''
        try:
            # Columns to drop (low information columns)
            columns_to_drop = ['EmployeeCount', 'StandardHours', 'Over18', 'EmployeeNumber']
            
            # Numerical pipeline: Scaling then Power Transformation
            num_pipeline = Pipeline(
                steps=[
                    ("imputer", SimpleImputer(strategy="median")),
                    ("scaler", StandardScaler()),
                    ("power_transformer", PowerTransformer())
                ]
            )

            # Categorical pipeline: One-hot encoding
            cat_pipeline = Pipeline(
                steps=[
                    ("imputer", SimpleImputer(strategy="most_frequent")),
                    ("one_hot_encoder", OneHotEncoder(handle_unknown='ignore', sparse_output=False)),
                ]
            )

            logging.info(f"Columns to drop: {columns_to_drop}")
            
            return {
                'num_pipeline': num_pipeline,
                'cat_pipeline': cat_pipeline,
                'columns_to_drop': columns_to_drop
            }
        
        except Exception as e:
            raise CustomException(e, sys)
        
    def initiate_data_transformation(self, train_path, test_path):
        try:
            # Read data
            train_df = pd.read_csv(train_path)
            test_df = pd.read_csv(test_path)

            logging.info("Read train and test data completed")
            logging.info(f"Train DataFrame shape: {train_df.shape}")
            logging.info(f"Test DataFrame shape: {test_df.shape}")

            # Get preprocessing components
            preprocessing_components = self.get_data_transformer_object()
            columns_to_drop = preprocessing_components['columns_to_drop']

            # Drop low information columns if they exist
            existing_columns_to_drop = [col for col in columns_to_drop if col in train_df.columns]
            if existing_columns_to_drop:
                train_df = train_df.drop(columns=existing_columns_to_drop)
                test_df = test_df.drop(columns=existing_columns_to_drop)
                logging.info(f"Dropped columns: {existing_columns_to_drop}")

            # Separate features and target
            target_column_name = "Attrition"
            
            if target_column_name not in train_df.columns:
                raise CustomException(f"Target column '{target_column_name}' not found in training data", sys)
            
            # Drop the target column from features
            input_feature_train_df = train_df.drop(columns=[target_column_name])
            target_feature_train_df = train_df[target_column_name]
            
            input_feature_test_df = test_df.drop(columns=[target_column_name])
            target_feature_test_df = test_df[target_column_name]

            # FIXED: Correctly identify numerical and categorical columns
            numerical_columns = []
            categorical_columns = []
            
            for col in input_feature_train_df.columns:
                if input_feature_train_df[col].dtype in ['int64', 'float64']:
                    numerical_columns.append(col)
                else:
                    # Anything that's not int64/float64 is categorical (object, bool, etc.)
                    categorical_columns.append(col)

            logging.info(f"Categorical columns: {categorical_columns}")
            logging.info(f"Numerical columns: {numerical_columns}")
            logging.info(f"Total features before preprocessing: {len(numerical_columns) + len(categorical_columns)}")

            # Create ColumnTransformer with actual columns
            preprocessor = ColumnTransformer(
                transformers=[
                    ("num_pipeline", preprocessing_components['num_pipeline'], numerical_columns),
                    ("cat_pipeline", preprocessing_components['cat_pipeline'], categorical_columns)
                ],
                remainder='passthrough'
            )

            logging.info("Applying preprocessing object on training dataframe and testing dataframe.")

            # Fit and transform on training data, transform on test data
            input_feature_train_arr = preprocessor.fit_transform(input_feature_train_df)
            input_feature_test_arr = preprocessor.transform(input_feature_test_df)

            logging.info(f"After preprocessing - Train shape: {input_feature_train_arr.shape}")
            logging.info(f"After preprocessing - Test shape: {input_feature_test_arr.shape}")
            logging.info(f"After preprocessing - Train data type: {input_feature_train_arr.dtype}")

            # Ensure data is float type (should be numeric now after preprocessing)
            input_feature_train_arr = input_feature_train_arr.astype(np.float64)
            input_feature_test_arr = input_feature_test_arr.astype(np.float64)

            # Apply variance threshold to remove constant features
            self.variance_selector.fit(input_feature_train_arr)
            input_feature_train_arr = self.variance_selector.transform(input_feature_train_arr)
            input_feature_test_arr = self.variance_selector.transform(input_feature_test_arr)
            
            # Get selected feature names (if needed)
            feature_names = preprocessor.get_feature_names_out()
            selected_features = feature_names[self.variance_selector.get_support()]
            
            logging.info(f"After variance threshold - Train shape: {input_feature_train_arr.shape}")
            logging.info(f"Features removed: {len(feature_names) - len(selected_features)}")

            # Encode target variable
            target_feature_train_arr = self.label_encoder.fit_transform(target_feature_train_df)
            target_feature_test_arr = self.label_encoder.transform(target_feature_test_df)
            
            logging.info(f"Target encoding - Classes: {list(self.label_encoder.classes_)}")
            logging.info(f"Target distribution in training: {pd.Series(target_feature_train_arr).value_counts().to_dict()}")
            logging.info(f"Target distribution in testing: {pd.Series(target_feature_test_arr).value_counts().to_dict()}")

            # Apply SMOTEENN to handle class imbalance on training data only
            if IMBLEARN_AVAILABLE:
                logging.info("Applying SMOTEENN for handling class imbalance...")
                
                # SMOTEENN works with numpy arrays
                input_feature_train_resampled, target_feature_train_resampled = self.smoteenn.fit_resample(
                    input_feature_train_arr, target_feature_train_arr
                )
                
                logging.info(f"After SMOTEENN - Train shape: {input_feature_train_resampled.shape}")
                logging.info(f"Class distribution after resampling:\n{pd.Series(target_feature_train_resampled).value_counts().to_dict()}")
                
                # Use resampled data
                input_feature_train_final = input_feature_train_resampled
                target_feature_train_final = target_feature_train_resampled
            else:
                logging.info("Skipping SMOTEENN (not installed)")
                input_feature_train_final = input_feature_train_arr
                target_feature_train_final = target_feature_train_arr

            # Combine features and target for final arrays
            train_arr = np.c_[
                input_feature_train_final, target_feature_train_final
            ]
            test_arr = np.c_[
                input_feature_test_arr, target_feature_test_arr
            ]

            # Save the transformed arrays for later use
            os.makedirs('artifacts', exist_ok=True)
            np.save('artifacts/train_array.npy', train_arr)
            np.save('artifacts/test_array.npy', test_arr)
            logging.info("Saved transformed arrays to artifacts folder")

            # Create a comprehensive preprocessing object that includes all steps
            full_preprocessor = {
                'preprocessor': preprocessor,
                'variance_selector': self.variance_selector,
                'label_encoder': self.label_encoder,
                'selected_features': selected_features.tolist() if hasattr(selected_features, 'tolist') else list(selected_features),
                'numerical_columns': numerical_columns,
                'categorical_columns': categorical_columns,
                'columns_to_drop': existing_columns_to_drop,
                'feature_names': feature_names.tolist() if hasattr(feature_names, 'tolist') else list(feature_names)
            }

            # Save the preprocessing object
            save_object(
                file_path=self.data_transformation_config.preprocessor_obj_file_path,
                obj=full_preprocessor
            )
            
            logging.info(f"Saved preprocessing object to: {self.data_transformation_config.preprocessor_obj_file_path}")

            logging.info(f"Final training array shape: {train_arr.shape}")
            logging.info(f"Final testing array shape: {test_arr.shape}")
            logging.info(f"Training array data type: {train_arr.dtype}")

            return (
                train_arr,
                test_arr,
                self.data_transformation_config.preprocessor_obj_file_path,
                self.label_encoder  # Return label encoder for inverse transformation if needed
            )
            
        except Exception as e:
            logging.error(f"Error in data transformation: {str(e)}")
            import traceback
            traceback.print_exc()
            raise CustomException(e, sys)