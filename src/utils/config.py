"""
Configuration Module

This module handles loading and managing configuration for the spam filter application.
"""

import yaml
import logging
from pathlib import Path
from typing import Dict, Any, Optional


class Config:
    """
    Configuration manager for the spam filter application.
    
    Handles loading configuration from YAML files and provides
    attribute-based access to configuration parameters.
    """
    
    def __init__(self, config_path: str = None):
        """
        Initialize configuration manager.
        
        Args:
            config_path: Path to the configuration YAML file
        """
        self.logger = logging.getLogger(__name__)
        self.config_data = {}
        
        if config_path:
            self.load_from_file(config_path)
        else:
            self.load_default_config()
    
    def load_from_file(self, config_path: str) -> None:
        """
        Load configuration from YAML file.
        
        Args:
            config_path: Path to the configuration file
        """
        try:
            config_file = Path(config_path)
            if not config_file.exists():
                self.logger.warning(f"Configuration file {config_path} not found. Using defaults.")
                self.load_default_config()
                return
            
            with open(config_file, 'r', encoding='utf-8') as f:
                self.config_data = yaml.safe_load(f)
            
            self.logger.info(f"Configuration loaded from {config_path}")
            
        except Exception as e:
            self.logger.error(f"Failed to load configuration from {config_path}: {str(e)}")
            self.logger.info("Using default configuration")
            self.load_default_config()
    
    def load_default_config(self) -> None:
        """Load default configuration values."""
        self.config_data = {
            'preprocessing': {
                'max_features': 10000,
                'ngram_range': [1, 2],
                'min_df': 5,
                'max_df': 0.95,
                'remove_stopwords': True,
                'apply_lemmatization': True,
                'min_word_length': 2
            },
            'models': {
                'naive_bayes': {
                    'alpha': 1.0
                },
                'svm': {
                    'kernel': 'rbf',
                    'C': 1.0,
                    'gamma': 'scale',
                    'probability': True
                },
                'cnn': {
                    'embedding_dim': 100,
                    'filters': [3, 4, 5],
                    'num_filters': 100,
                    'dropout_rate': 0.5,
                    'max_sequence_length': 1000
                },
                'rnn': {
                    'embedding_dim': 100,
                    'hidden_units': 128,
                    'dropout_rate': 0.5,
                    'max_sequence_length': 1000,
                    'cell_type': 'LSTM'
                }
            },
            'training': {
                'test_size': 0.2,
                'random_state': 42,
                'validation_split': 0.1,
                'batch_size': 32,
                'epochs': 10,
                'early_stopping_patience': 3
            },
            'logging': {
                'level': 'INFO',
                'format': '%(asctime)s - %(name)s - %(levelname)s - %(message)s',
                'file': 'logs/spam_filter.log'
            },
            'paths': {
                'data_dir': 'data',
                'models_dir': 'models',
                'logs_dir': 'logs'
            }
        }
    
    def get(self, key: str, default: Any = None) -> Any:
        """
        Get configuration value by key.
        
        Args:
            key: Configuration key (supports dot notation like 'models.svm.C')
            default: Default value if key not found
            
        Returns:
            Configuration value or default
        """
        keys = key.split('.')
        value = self.config_data
        
        try:
            for k in keys:
                value = value[k]
            return value
        except (KeyError, TypeError):
            return default
    
    def set(self, key: str, value: Any) -> None:
        """
        Set configuration value by key.
        
        Args:
            key: Configuration key (supports dot notation)
            value: Value to set
        """
        keys = key.split('.')
        config = self.config_data
        
        # Navigate to the parent of the target key
        for k in keys[:-1]:
            if k not in config:
                config[k] = {}
            config = config[k]
        
        # Set the final key
        config[keys[-1]] = value
    
    def save_to_file(self, config_path: str) -> None:
        """
        Save current configuration to YAML file.
        
        Args:
            config_path: Path where to save the configuration
        """
        try:
            config_file = Path(config_path)
            config_file.parent.mkdir(parents=True, exist_ok=True)
            
            with open(config_file, 'w', encoding='utf-8') as f:
                yaml.dump(self.config_data, f, default_flow_style=False, indent=2)
            
            self.logger.info(f"Configuration saved to {config_path}")
            
        except Exception as e:
            self.logger.error(f"Failed to save configuration to {config_path}: {str(e)}")
            raise
    
    def __getattr__(self, name: str) -> Any:
        """
        Allow attribute-based access to configuration.
        
        Args:
            name: Attribute name
            
        Returns:
            Configuration section as ConfigSection or value
        """
        if name in self.config_data:
            value = self.config_data[name]
            if isinstance(value, dict):
                return ConfigSection(value)
            return value
        
        raise AttributeError(f"Configuration has no attribute '{name}'")
    
    def update(self, other_config: Dict[str, Any]) -> None:
        """
        Update configuration with values from another dictionary.
        
        Args:
            other_config: Dictionary with configuration updates
        """
        def deep_update(base_dict: Dict, update_dict: Dict) -> Dict:
            """Recursively update nested dictionaries."""
            for key, value in update_dict.items():
                if key in base_dict and isinstance(base_dict[key], dict) and isinstance(value, dict):
                    deep_update(base_dict[key], value)
                else:
                    base_dict[key] = value
            return base_dict
        
        deep_update(self.config_data, other_config)
        self.logger.info("Configuration updated")


class ConfigSection:
    """
    Wrapper for configuration sections to enable attribute access.
    """
    
    def __init__(self, data: Dict[str, Any]):
        """
        Initialize configuration section.
        
        Args:
            data: Dictionary containing section data
        """
        self._data = data
    
    def __getattr__(self, name: str) -> Any:
        """
        Get attribute from configuration section.
        
        Args:
            name: Attribute name
            
        Returns:
            Configuration value or ConfigSection for nested dicts
        """
        if name in self._data:
            value = self._data[name]
            if isinstance(value, dict):
                return ConfigSection(value)
            return value
        
        raise AttributeError(f"Configuration section has no attribute '{name}'")
    
    def __setattr__(self, name: str, value: Any) -> None:
        """
        Set attribute in configuration section.
        
        Args:
            name: Attribute name
            value: Value to set
        """
        if name.startswith('_'):
            super().__setattr__(name, value)
        else:
            self._data[name] = value
    
    def __contains__(self, key: str) -> bool:
        """
        Check if key exists in configuration section.
        
        Args:
            key: Key to check
            
        Returns:
            True if key exists
        """
        return key in self._data
    
    def keys(self):
        """Get all keys in the configuration section."""
        return self._data.keys()
    
    def items(self):
        """Get all key-value pairs in the configuration section."""
        return self._data.items()
    
    def to_dict(self) -> Dict[str, Any]:
        """
        Convert configuration section to dictionary.
        
        Returns:
            Dictionary representation of the section
        """
        return self._data.copy()
