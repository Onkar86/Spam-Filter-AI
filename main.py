#!/usr/bin/env python3
"""
Spam Filter AI - Main Entry Point

This is the main entry point for the spam filtering application.
It provides a command-line interface to train models and classify emails.
"""

import argparse
import logging
import sys
from pathlib import Path

# Add src to path
sys.path.append(str(Path(__file__).parent / "src"))

from src.utils.logger import setup_logger
from src.preprocessing.data_loader import DataLoader
from src.models.classifier_factory import ClassifierFactory
from src.utils.config import Config


def main():
    """Main function to run the spam filter application."""
    parser = argparse.ArgumentParser(description="Spam Filter AI")
    parser.add_argument(
        "--mode", 
        choices=["train", "predict", "evaluate"], 
        required=True,
        help="Mode to run the application in"
    )
    parser.add_argument(
        "--model", 
        choices=["naive_bayes", "svm", "cnn", "rnn", "transformer"], 
        default="naive_bayes",
        help="Model type to use"
    )
    parser.add_argument(
        "--data-path", 
        type=str, 
        help="Path to the data file"
    )
    parser.add_argument(
        "--config", 
        type=str, 
        default="config/config.yaml",
        help="Path to configuration file"
    )
    parser.add_argument(
        "--email-text", 
        type=str, 
        help="Email text to classify (for predict mode)"
    )
    parser.add_argument(
        "--verbose", 
        action="store_true", 
        help="Enable verbose logging"
    )

    args = parser.parse_args()
    
    # Setup logging
    log_level = logging.DEBUG if args.verbose else logging.INFO
    logger = setup_logger(__name__, log_level)
    
    try:
        # Load configuration
        config = Config(args.config)
        logger.info(f"Loaded configuration from {args.config}")
        
        # Initialize components based on mode
        if args.mode == "train":
            if not args.data_path:
                logger.error("Data path is required for training mode")
                sys.exit(1)
            
            logger.info("Starting training mode...")
            data_loader = DataLoader(config)
            X_train, X_test, y_train, y_test = data_loader.load_and_split(args.data_path)
            
            classifier = ClassifierFactory.create_classifier(args.model, config)
            classifier.train(X_train, y_train)
            
            # Evaluate on test set
            accuracy = classifier.evaluate(X_test, y_test)
            logger.info(f"Model accuracy: {accuracy:.4f}")
            
            # Save model
            classifier.save(f"models/{args.model}_model")
            logger.info(f"Model saved to models/{args.model}_model")
            
        elif args.mode == "predict":
            if not args.email_text:
                logger.error("Email text is required for prediction mode")
                sys.exit(1)
            
            logger.info("Starting prediction mode...")
            classifier = ClassifierFactory.create_classifier(args.model, config)
            classifier.load(f"models/{args.model}_model")
            
            prediction = classifier.predict([args.email_text])
            confidence = classifier.predict_proba([args.email_text])
            
            result = "SPAM" if prediction[0] == 1 else "HAM"
            logger.info(f"Prediction: {result} (confidence: {confidence[0].max():.4f})")
            
        elif args.mode == "evaluate":
            if not args.data_path:
                logger.error("Data path is required for evaluation mode")
                sys.exit(1)
            
            logger.info("Starting evaluation mode...")
            data_loader = DataLoader(config)
            X_train, X_test, y_train, y_test = data_loader.load_and_split(args.data_path)
            
            classifier = ClassifierFactory.create_classifier(args.model, config)
            classifier.load(f"models/{args.model}_model")
            
            accuracy = classifier.evaluate(X_test, y_test)
            logger.info(f"Model accuracy: {accuracy:.4f}")
            
    except Exception as e:
        logger.error(f"An error occurred: {str(e)}")
        sys.exit(1)


if __name__ == "__main__":
    main()
