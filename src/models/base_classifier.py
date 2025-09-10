"""
Base Classifier Module

This module defines the base interface for all spam classification models.
"""

from abc import ABC, abstractmethod
from typing import List, Tuple, Optional, Any
import numpy as np
import logging
import joblib
from pathlib import Path


class BaseClassifier(ABC):
    """
    Abstract base class for spam classifiers.
    
    All spam classification models should inherit from this class
    and implement the required abstract methods.
    """
    
    def __init__(self, config=None):
        """
        Initialize the base classifier.
        
        Args:
            config: Configuration object containing model parameters
        """
        self.config = config
        self.logger = logging.getLogger(self.__class__.__name__)
        self.model = None
        self.vectorizer = None
        self.is_trained = False
    
    @abstractmethod
    def _build_model(self) -> Any:
        """
        Build the underlying model architecture.
        
        Returns:
            The built model object
        """
        pass
    
    @abstractmethod
    def train(self, X_train: List[str], y_train: np.ndarray) -> None:
        """
        Train the classifier on the provided data.
        
        Args:
            X_train: List of preprocessed email texts for training
            y_train: Array of labels (0=ham, 1=spam)
        """
        pass
    
    def predict(self, X: List[str]) -> np.ndarray:
        """
        Make predictions on new email texts.
        
        Args:
            X: List of preprocessed email texts
            
        Returns:
            Array of predictions (0=ham, 1=spam)
        """
        if not self.is_trained:
            raise ValueError("Model must be trained before making predictions")
        
        try:
            # Transform text to features
            X_features = self._transform_features(X)
            
            # Make predictions
            predictions = self.model.predict(X_features)
            
            return np.array(predictions)
            
        except Exception as e:
            self.logger.error(f"Prediction failed: {str(e)}")
            raise
    
    def predict_proba(self, X: List[str]) -> np.ndarray:
        """
        Predict class probabilities for email texts.
        
        Args:
            X: List of preprocessed email texts
            
        Returns:
            Array of probability estimates
        """
        if not self.is_trained:
            raise ValueError("Model must be trained before making predictions")
        
        try:
            # Transform text to features
            X_features = self._transform_features(X)
            
            # Get probability estimates
            if hasattr(self.model, 'predict_proba'):
                probabilities = self.model.predict_proba(X_features)
            else:
                # For models without predict_proba, return binary predictions
                predictions = self.model.predict(X_features)
                probabilities = np.zeros((len(predictions), 2))
                for i, pred in enumerate(predictions):
                    probabilities[i] = [1-pred, pred]
            
            return probabilities
            
        except Exception as e:
            self.logger.error(f"Probability prediction failed: {str(e)}")
            raise
    
    def evaluate(self, X_test: List[str], y_test: np.ndarray) -> float:
        """
        Evaluate the model on test data.
        
        Args:
            X_test: List of preprocessed email texts for testing
            y_test: Array of true labels
            
        Returns:
            Accuracy score
        """
        from sklearn.metrics import accuracy_score
        
        predictions = self.predict(X_test)
        accuracy = accuracy_score(y_test, predictions)
        
        self.logger.info(f"Model accuracy: {accuracy:.4f}")
        
        return accuracy
    
    def detailed_evaluation(self, X_test: List[str], y_test: np.ndarray) -> dict:
        """
        Perform detailed evaluation with multiple metrics.
        
        Args:
            X_test: List of preprocessed email texts for testing
            y_test: Array of true labels
            
        Returns:
            Dictionary containing various evaluation metrics
        """
        from sklearn.metrics import (
            accuracy_score, precision_score, recall_score, 
            f1_score, classification_report, confusion_matrix
        )
        
        predictions = self.predict(X_test)
        probabilities = self.predict_proba(X_test)
        
        metrics = {
            'accuracy': accuracy_score(y_test, predictions),
            'precision': precision_score(y_test, predictions),
            'recall': recall_score(y_test, predictions),
            'f1_score': f1_score(y_test, predictions),
            'confusion_matrix': confusion_matrix(y_test, predictions),
            'classification_report': classification_report(y_test, predictions)
        }
        
        self.logger.info(f"Detailed evaluation completed:")
        self.logger.info(f"Accuracy: {metrics['accuracy']:.4f}")
        self.logger.info(f"Precision: {metrics['precision']:.4f}")
        self.logger.info(f"Recall: {metrics['recall']:.4f}")
        self.logger.info(f"F1-Score: {metrics['f1_score']:.4f}")
        
        return metrics
    
    def save(self, filepath: str) -> None:
        """
        Save the trained model to disk.
        
        Args:
            filepath: Path where to save the model
        """
        if not self.is_trained:
            raise ValueError("Cannot save untrained model")
        
        try:
            # Create directory if it doesn't exist
            Path(filepath).parent.mkdir(parents=True, exist_ok=True)
            
            # Save model and vectorizer
            model_data = {
                'model': self.model,
                'vectorizer': self.vectorizer,
                'config': self.config,
                'model_type': self.__class__.__name__
            }
            
            joblib.dump(model_data, f"{filepath}.pkl")
            self.logger.info(f"Model saved to {filepath}.pkl")
            
        except Exception as e:
            self.logger.error(f"Failed to save model: {str(e)}")
            raise
    
    def load(self, filepath: str) -> None:
        """
        Load a trained model from disk.
        
        Args:
            filepath: Path to the saved model file
        """
        try:
            # Load model data
            model_data = joblib.load(f"{filepath}.pkl")
            
            self.model = model_data['model']
            self.vectorizer = model_data['vectorizer']
            self.config = model_data.get('config', self.config)
            self.is_trained = True
            
            self.logger.info(f"Model loaded from {filepath}.pkl")
            
        except Exception as e:
            self.logger.error(f"Failed to load model: {str(e)}")
            raise
    
    def _transform_features(self, X: List[str]) -> Any:
        """
        Transform text data into features using the trained vectorizer.
        
        Args:
            X: List of preprocessed email texts
            
        Returns:
            Feature matrix
        """
        if self.vectorizer is None:
            raise ValueError("Vectorizer not initialized. Model must be trained first.")
        
        return self.vectorizer.transform(X)
    
    def get_feature_importance(self) -> Optional[np.ndarray]:
        """
        Get feature importance from the model if available.
        
        Returns:
            Array of feature importances or None if not available
        """
        if hasattr(self.model, 'feature_importances_'):
            return self.model.feature_importances_
        elif hasattr(self.model, 'coef_'):
            return np.abs(self.model.coef_[0])
        else:
            self.logger.warning("Feature importance not available for this model type")
            return None
    
    def get_top_features(self, n_features: int = 20) -> Optional[List[Tuple[str, float]]]:
        """
        Get the top features by importance.
        
        Args:
            n_features: Number of top features to return
            
        Returns:
            List of (feature_name, importance) tuples
        """
        importance = self.get_feature_importance()
        if importance is None or self.vectorizer is None:
            return None
        
        # Get feature names
        feature_names = self.vectorizer.get_feature_names_out()
        
        # Sort by importance
        indices = np.argsort(importance)[::-1][:n_features]
        
        top_features = [
            (feature_names[i], importance[i]) 
            for i in indices
        ]
        
        return top_features
