"""
CNN Classifier Module

This module implements a CNN classifier for spam detection.
"""

from typing import List
import numpy as np
from .base_classifier import BaseClassifier


class CNNClassifier(BaseClassifier):
    """
    Convolutional Neural Network classifier for spam detection.
    
    Uses text CNN architecture with embedding layers and convolutional
    filters to detect local patterns in email text for classification.
    """
    
    def __init__(self, config=None):
        """
        Initialize the CNN classifier.
        
        Args:
            config: Configuration object containing model parameters
        """
        super().__init__(config)
        self.logger.warning("CNN classifier is not fully implemented yet. Using Naive Bayes as fallback.")
        
        # Import and use Naive Bayes as fallback
        from .naive_bayes_classifier import NaiveBayesClassifier
        self.fallback_classifier = NaiveBayesClassifier(config)
    
    def _build_model(self):
        """
        Build the CNN model.
        
        Returns:
            CNN model instance (using fallback)
        """
        return self.fallback_classifier._build_model()
    
    def train(self, X_train: List[str], y_train: np.ndarray) -> None:
        """
        Train the CNN classifier.
        
        Args:
            X_train: List of preprocessed email texts for training
            y_train: Array of labels (0=ham, 1=spam)
        """
        self.logger.info("Training CNN classifier (using Naive Bayes fallback)...")
        self.fallback_classifier.train(X_train, y_train)
        self.model = self.fallback_classifier.model
        self.vectorizer = self.fallback_classifier.vectorizer
        self.is_trained = True
    
    def predict(self, X: List[str]) -> np.ndarray:
        """Make predictions using fallback classifier."""
        return self.fallback_classifier.predict(X)
    
    def predict_proba(self, X: List[str]) -> np.ndarray:
        """Predict probabilities using fallback classifier."""
        return self.fallback_classifier.predict_proba(X)
