#!/usr/bin/env python3
"""
Movie Genre Classification Inference Script
Load trained models and make predictions on new movie descriptions.
"""

import pandas as pd
import numpy as np
import joblib
import re
import nltk
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer
from nltk.tokenize import word_tokenize
import warnings
warnings.filterwarnings('ignore')

class MovieGenrePredictor:
    def __init__(self, model_path=None, vectorizer_path=None, encoder_path=None):
        """Initialize the predictor with saved models"""
        self.lemmatizer = WordNetLemmatizer()
        self.stop_words = set(stopwords.words('english'))
        
        # Load models and components
        self.load_models(model_path, vectorizer_path, encoder_path)
    
    def load_models(self, model_path=None, vectorizer_path=None, encoder_path=None):
        """Load the trained model, vectorizer, and label encoder"""
        try:
            # Use default paths if not provided
            if model_path is None:
                # Try to load the best model
                try:
                    self.model = joblib.load('best_model_logistic_regression.pkl')
                except:
                    try:
                        self.model = joblib.load('best_model_naive_bayes.pkl')
                    except:
                        self.model = joblib.load('best_model_svm.pkl')
            else:
                self.model = joblib.load(model_path)
            
            self.vectorizer = joblib.load(vectorizer_path or 'tfidf_vectorizer.pkl')
            self.label_encoder = joblib.load(encoder_path or 'label_encoder.pkl')
            
            print("Models loaded successfully!")
            print(f"Available genres: {list(self.label_encoder.classes_)}")
            
        except Exception as e:
            print(f"Error loading models: {e}")
            print("Please make sure you have run the training script first.")
            raise
    
    def preprocess_text(self, text):
        """Clean and preprocess text data (same as training)"""
        if pd.isna(text) or text == "":
            return ""
        
        # Convert to lowercase
        text = text.lower()
        
        # Remove special characters and digits
        text = re.sub(r'[^a-zA-Z\s]', '', text)
        
        # Tokenize
        tokens = word_tokenize(text)
        
        # Remove stopwords and lemmatize
        tokens = [self.lemmatizer.lemmatize(token) for token in tokens 
                 if token not in self.stop_words and len(token) > 2]
        
        return ' '.join(tokens)
    
    def predict_genre(self, description, return_probabilities=False):
        """Predict genre for a single movie description"""
        # Preprocess the text
        processed_text = self.preprocess_text(description)
        
        # Vectorize the text
        text_vector = self.vectorizer.transform([processed_text])
        
        # Make prediction
        prediction = self.model.predict(text_vector)[0]
        predicted_genre = self.label_encoder.inverse_transform([prediction])[0]
        
        if return_probabilities and hasattr(self.model, 'predict_proba'):
            # Get prediction probabilities
            probabilities = self.model.predict_proba(text_vector)[0]
            genre_probs = dict(zip(self.label_encoder.classes_, probabilities))
            # Sort by probability
            genre_probs = dict(sorted(genre_probs.items(), key=lambda x: x[1], reverse=True))
            return predicted_genre, genre_probs
        
        return predicted_genre
    
    def predict_batch(self, descriptions):
        """Predict genres for multiple descriptions"""
        # Preprocess all texts
        processed_texts = [self.preprocess_text(desc) for desc in descriptions]
        
        # Vectorize all texts
        text_vectors = self.vectorizer.transform(processed_texts)
        
        # Make predictions
        predictions = self.model.predict(text_vectors)
        predicted_genres = self.label_encoder.inverse_transform(predictions)
        
        return predicted_genres
    
    def get_top_features_for_genre(self, genre, top_n=10):
        """Get top features that contribute to a specific genre prediction"""
        if not hasattr(self.model, 'coef_') and not hasattr(self.model, 'feature_log_prob_'):
            print("Feature importance not available for this model type.")
            return None
        
        try:
            genre_idx = self.label_encoder.transform([genre])[0]
            feature_names = self.vectorizer.get_feature_names_out()
            
            if hasattr(self.model, 'coef_'):
                # For Logistic Regression or SVM
                if len(self.model.coef_.shape) > 1:
                    importance = self.model.coef_[genre_idx]
                else:
                    importance = self.model.coef_[0]
            else:
                # For Naive Bayes
                importance = self.model.feature_log_prob_[genre_idx]
            
            # Get top features
            top_indices = importance.argsort()[-top_n:][::-1]
            top_features = [(feature_names[i], importance[i]) for i in top_indices]
            
            return top_features
            
        except Exception as e:
            print(f"Error getting features for genre '{genre}': {e}")
            return None

def interactive_prediction():
    """Interactive mode for making predictions"""
    print("=== Interactive Movie Genre Prediction ===")
    
    # Initialize predictor
    try:
        predictor = MovieGenrePredictor()
    except Exception as e:
        print(f"Failed to initialize predictor: {e}")
        return
    
    print("\nEnter movie descriptions to get genre predictions.")
    print("Type 'quit' to exit, 'batch' for batch prediction mode.")
    
    while True:
        user_input = input("\nEnter movie description: ").strip()
        
        if user_input.lower() == 'quit':
            break
        elif user_input.lower() == 'batch':
            batch_prediction_mode(predictor)
            continue
        elif user_input == '':
            print("Please enter a valid description.")
            continue
        
        try:
            # Get prediction with probabilities
            predicted_genre, probabilities = predictor.predict_genre(
                user_input, return_probabilities=True
            )
            
            print(f"\nPredicted Genre: {predicted_genre}")
            print("\nTop 3 Genre Probabilities:")
            for i, (genre, prob) in enumerate(list(probabilities.items())[:3]):
                print(f"{i+1}. {genre}: {prob:.4f}")
                
        except Exception as e:
            print(f"Error making prediction: {e}")

def batch_prediction_mode(predictor):
    """Batch prediction mode"""
    print("\n=== Batch Prediction Mode ===")
    print("Enter multiple descriptions separated by newlines.")
    print("Type 'END' on a new line to finish.")
    
    descriptions = []
    while True:
        line = input()
        if line.strip().upper() == 'END':
            break
        descriptions.append(line)
    
    if descriptions:
        try:
            predictions = predictor.predict_batch(descriptions)
            
            print("\n=== Batch Prediction Results ===")
            for i, (desc, pred) in enumerate(zip(descriptions, predictions)):
                print(f"{i+1}. Description: {desc[:100]}...")
                print(f"   Predicted Genre: {pred}")
                print()
                
        except Exception as e:
            print(f"Error in batch prediction: {e}")

def test_sample_predictions():
    """Test with some sample movie descriptions"""
    print("=== Testing Sample Predictions ===")
    
    # Initialize predictor
    try:
        predictor = MovieGenrePredictor()
    except Exception as e:
        print(f"Failed to initialize predictor: {e}")
        return
    
    # Sample movie descriptions
    sample_descriptions = [
        "A young wizard discovers his magical powers and attends a school of witchcraft and wizardry where he learns about his destiny to defeat an evil dark lord.",
        "Two detectives investigate a series of gruesome murders in a dark city, following clues that lead them into a twisted game with a serial killer.",
        "A romantic comedy about two people who meet in a coffee shop and fall in love despite their different backgrounds and initial misunderstandings.",
        "An alien invasion threatens Earth and a group of unlikely heroes must band together to save humanity from total destruction.",
        "A documentary exploring the life and career of a famous musician, featuring interviews with family, friends, and fellow artists.",
        "A psychological thriller about a woman who begins to question her own sanity when strange things start happening in her new home."
    ]
    
    expected_genres = ["fantasy", "thriller", "comedy", "action", "documentary", "thriller"]
    
    print("Testing sample predictions:")
    for i, description in enumerate(sample_descriptions):
        try:
            predicted_genre, probabilities = predictor.predict_genre(
                description, return_probabilities=True
            )
            
            print(f"\n{i+1}. Description: {description}")
            print(f"   Predicted: {predicted_genre}")
            print(f"   Expected: {expected_genres[i] if i < len(expected_genres) else 'Unknown'}")
            print(f"   Top 3 probabilities:")
            for j, (genre, prob) in enumerate(list(probabilities.items())[:3]):
                print(f"      {genre}: {prob:.4f}")
                
        except Exception as e:
            print(f"Error predicting for sample {i+1}: {e}")

def main():
    """Main function"""
    import sys
    
    if len(sys.argv) > 1:
        if sys.argv[1] == 'test':
            test_sample_predictions()
        elif sys.argv[1] == 'interactive':
            interactive_prediction()
        else:
            print("Usage: python inference.py [test|interactive]")
    else:
        # Default: run interactive mode
        interactive_prediction()

if __name__ == "__main__":
    main()