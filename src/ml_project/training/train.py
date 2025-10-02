"""
Simple ML training pipeline for testing the setup.
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, confusion_matrix
from sklearn.datasets import load_iris
import joblib
from pathlib import Path
import logging

# Set up logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Import our data module
from ..data.loaders import load_sample_data


def train_model(dataset_name: str = "iris", test_size: float = 0.2, random_state: int = 42):
    """
    Train a simple ML model for testing purposes.
    
    Args:
        dataset_name: Name of the dataset to use
        test_size: Proportion of dataset to use for testing
        random_state: Random seed for reproducibility
    
    Returns:
        Trained model and performance metrics
    """
    logger.info(f"Starting training pipeline with {dataset_name} dataset")
    
    # Load data
    logger.info("Loading data...")
    data = load_sample_data(dataset_name)
    
    # Prepare features and target
    feature_cols = [col for col in data.columns if col != 'target']
    X = data[feature_cols]
    y = data['target']
    
    logger.info(f"Dataset shape: {X.shape}")
    logger.info(f"Features: {feature_cols}")
    logger.info(f"Target classes: {np.unique(y)}")
    
    # Split data
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=random_state, stratify=y
    )
    
    logger.info(f"Training set size: {X_train.shape[0]}")
    logger.info(f"Test set size: {X_test.shape[0]}")
    
    # Train model
    logger.info("Training model...")
    model = RandomForestClassifier(
        n_estimators=100, 
        random_state=random_state,
        max_depth=5
    )
    model.fit(X_train, y_train)
    
    # Make predictions
    y_pred = model.predict(X_test)
    
    # Calculate metrics
    logger.info("Evaluating model...")
    train_score = model.score(X_train, y_train)
    test_score = model.score(X_test, y_test)
    
    print(f"Training accuracy: {train_score:.4f}")
    print(f"Test accuracy: {test_score:.4f}")
    print("\nClassification Report:")
    print(classification_report(y_test, y_pred))
    
    # Feature importance
    feature_importance = pd.DataFrame({
        'feature': feature_cols,
        'importance': model.feature_importances_
    }).sort_values('importance', ascending=False)
    
    print("\nFeature Importance:")
    print(feature_importance)
    
    # Save model
    model_dir = Path("models")
    model_dir.mkdir(exist_ok=True)
    model_path = model_dir / f"{dataset_name}_model.joblib"
    
    joblib.dump(model, model_path)
    logger.info(f"Model saved to {model_path}")
    
    # Create simple visualization
    try:
        plt.figure(figsize=(10, 4))
        
        plt.subplot(1, 2, 1)
        feature_importance.plot(x='feature', y='importance', kind='bar', ax=plt.gca())
        plt.title('Feature Importance')
        plt.xticks(rotation=45)
        
        plt.subplot(1, 2, 2)
        cm = confusion_matrix(y_test, y_pred)
        sns.heatmap(cm, annot=True, fmt='d', cmap='Blues')
        plt.title('Confusion Matrix')
        
        plt.tight_layout()
        plot_path = model_dir / f"{dataset_name}_results.png"
        plt.savefig(plot_path, dpi=150, bbox_inches='tight')
        logger.info(f"Results plot saved to {plot_path}")
        
        # Don't show plot in headless mode
        # plt.show()
        
    except Exception as e:
        logger.warning(f"Could not create plots: {e}")
    
    return {
        'model': model,
        'train_score': train_score,
        'test_score': test_score,
        'feature_importance': feature_importance,
        'model_path': model_path
    }


if __name__ == "__main__":
    # Run the training pipeline
    results = train_model("iris")
    
    print(f"\n✅ Training completed successfully!")
    print(f"Model saved to: {results['model_path']}")
