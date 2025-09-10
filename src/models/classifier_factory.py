"""
Classifier Factory Module

This module provides a factory for creating different types of spam classifiers.
"""

from typing import Dict, Type
from .base_classifier import BaseClassifier
from .naive_bayes_classifier import NaiveBayesClassifier
from .svm_classifier import SVMClassifier
from .cnn_classifier import CNNClassifier
from .rnn_classifier import RNNClassifier


class ClassifierFactory:
    """
    Factory class for creating spam classifiers.
    
    This factory provides a centralized way to create different types
    of spam classification models based on string identifiers.
    """
    
    # Registry of available classifiers
    _classifiers: Dict[str, Type[BaseClassifier]] = {
        'naive_bayes': NaiveBayesClassifier,
        'svm': SVMClassifier,
        'cnn': CNNClassifier,
        'rnn': RNNClassifier,
    }
    
    @classmethod
    def create_classifier(cls, classifier_type: str, config=None) -> BaseClassifier:
        """
        Create a classifier instance of the specified type.
        
        Args:
            classifier_type: Type of classifier to create
            config: Configuration object for the classifier
            
        Returns:
            Instance of the requested classifier
            
        Raises:
            ValueError: If classifier type is not supported
        """
        if classifier_type not in cls._classifiers:
            available_types = ', '.join(cls._classifiers.keys())
            raise ValueError(
                f"Unsupported classifier type: {classifier_type}. "
                f"Available types: {available_types}"
            )
        
        classifier_class = cls._classifiers[classifier_type]
        return classifier_class(config)
    
    @classmethod
    def register_classifier(cls, name: str, classifier_class: Type[BaseClassifier]) -> None:
        """
        Register a new classifier type.
        
        Args:
            name: Name identifier for the classifier
            classifier_class: Classifier class that inherits from BaseClassifier
        """
        if not issubclass(classifier_class, BaseClassifier):
            raise ValueError("Classifier must inherit from BaseClassifier")
        
        cls._classifiers[name] = classifier_class
    
    @classmethod
    def get_available_classifiers(cls) -> list:
        """
        Get list of available classifier types.
        
        Returns:
            List of available classifier type names
        """
        return list(cls._classifiers.keys())
    
    @classmethod
    def get_classifier_info(cls) -> Dict[str, str]:
        """
        Get information about available classifiers.
        
        Returns:
            Dictionary mapping classifier names to descriptions
        """
        info = {}
        for name, classifier_class in cls._classifiers.items():
            doc = classifier_class.__doc__
            if doc:
                # Extract first line of docstring as description
                description = doc.strip().split('\n')[0]
            else:
                description = f"{classifier_class.__name__} - No description available"
            info[name] = description
        
        return info
