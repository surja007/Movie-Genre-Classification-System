#!/usr/bin/env python3
"""
Movie Genre Classification System
Predicts movie genres based on plot summaries using TF-IDF and Word Embeddings
with multiple classifiers: Naive Bayes, Logistic Regression, and SVM.
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from wordcloud import WordCloud
import re
import nltk
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer
from nltk.tokenize import word_tokenize

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.naive_bayes import MultinomialNB
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.metrics import (accuracy_score, precision_recall_fscore_support, 
                           confusion_matrix, classification_report, roc_auc_score)
from sklearn.preprocessing import LabelEncoder
from sklearn.multiclass import OneVsRestClassifier

import joblib
import warnings
warnings.filterwarnings('ignore')

# Download required NLTK data
try:
    nltk.data.find('tokenizers/punkt')
except LookupError:
    nltk.download('punkt')

try:
    nltk.data.find('tokenizers/punkt_tab')
except LookupError:
    nltk.download('punkt_tab')

try:
    nltk.data.find('corpora/stopwords')
except LookupError:
    nltk.download('stopwords')

try:
    nltk.data.find('corpora/wordnet')
except LookupError:
    nltk.download('wordnet')

class MovieGenreClassifier:
    def __init__(self):
        self.lemmatizer = WordNetLemmatizer()
        self.stop_words = set(stopwords.words('english'))
        self.tfidf_vectorizer = None
        self.label_encoder = LabelEncoder()
        self.models = {}
        self.model_scores = {}
        
    def load_data(self, train_file, test_file=None, test_solution_file=None):
        """Load training and test data from files"""
        print("Loading data...")
        
        # Load training data
        train_data = []
        with open(train_file, 'r', encoding='utf-8') as f:
            for line in f:
                parts = line.strip().split(' ::: ')
                if len(parts) >= 4:
                    train_data.append({
                        'id': parts[0],
                        'title': parts[1],
                        'genre': parts[2],
                        'description': parts[3]
                    })
        
        self.train_df = pd.DataFrame(train_data)
        print(f"Loaded {len(self.train_df)} training samples")
        
        # Load test data if provided
        if test_file and test_solution_file:
            test_data = []
            with open(test_file, 'r', encoding='utf-8') as f:
                for line in f:
                    parts = line.strip().split(' ::: ')
                    if len(parts) >= 3:
                        test_data.append({
                            'id': parts[0],
                            'title': parts[1],
                            'description': parts[2]
                        })
            
            # Load test solutions
            test_solutions = []
            with open(test_solution_file, 'r', encoding='utf-8') as f:
                for line in f:
                    parts = line.strip().split(' ::: ')
                    if len(parts) >= 4:
                        test_solutions.append({
                            'id': parts[0],
                            'title': parts[1],
                            'genre': parts[2],
                            'description': parts[3]
                        })
            
            self.test_df = pd.DataFrame(test_data)
            self.test_solutions_df = pd.DataFrame(test_solutions)
            print(f"Loaded {len(self.test_df)} test samples")
        
        return self.train_df
    
    def preprocess_text(self, text):
        """Clean and preprocess text data"""
        if pd.isna(text):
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
    
    def explore_data(self):
        """Perform exploratory data analysis"""
        print("\n=== Data Exploration ===")
        print(f"Dataset shape: {self.train_df.shape}")
        print(f"Genres distribution:")
        print(self.train_df['genre'].value_counts())
        
        # Plot genre distribution
        plt.figure(figsize=(12, 6))
        genre_counts = self.train_df['genre'].value_counts()
        plt.subplot(1, 2, 1)
        genre_counts.plot(kind='bar')
        plt.title('Genre Distribution')
        plt.xlabel('Genre')
        plt.ylabel('Count')
        plt.xticks(rotation=45)
        
        # Create word cloud for all descriptions
        plt.subplot(1, 2, 2)
        all_text = ' '.join(self.train_df['description'].fillna(''))
        wordcloud = WordCloud(width=400, height=300, background_color='white').generate(all_text)
        plt.imshow(wordcloud, interpolation='bilinear')
        plt.axis('off')
        plt.title('Word Cloud of Descriptions')
        
        plt.tight_layout()
        plt.savefig('data_exploration.png', dpi=300, bbox_inches='tight')
        plt.show()
        
        return genre_counts
    
    def prepare_features(self):
        """Prepare TF-IDF features from text data"""
        print("\n=== Feature Preparation ===")
        
        # Preprocess descriptions
        print("Preprocessing text...")
        self.train_df['processed_description'] = self.train_df['description'].apply(self.preprocess_text)
        
        # Create TF-IDF features
        print("Creating TF-IDF features...")
        self.tfidf_vectorizer = TfidfVectorizer(
            max_features=5000,
            ngram_range=(1, 2),
            min_df=2,
            max_df=0.8
        )
        
        X_tfidf = self.tfidf_vectorizer.fit_transform(self.train_df['processed_description'])
        
        # Encode labels
        y_encoded = self.label_encoder.fit_transform(self.train_df['genre'])
        
        print(f"TF-IDF feature matrix shape: {X_tfidf.shape}")
        print(f"Number of unique genres: {len(self.label_encoder.classes_)}")
        
        return X_tfidf, y_encoded
    
    def train_models(self, X, y):
        """Train multiple classification models"""
        print("\n=== Model Training ===")
        
        # Split data for validation
        X_train, X_val, y_train, y_val = train_test_split(
            X, y, test_size=0.2, random_state=42, stratify=y
        )
        
        # Define models
        models_config = {
            'Naive Bayes': MultinomialNB(alpha=0.1),
            'Logistic Regression': LogisticRegression(max_iter=1000, random_state=42),
            'SVM': SVC(kernel='linear', probability=True, random_state=42)
        }
        
        # Train and evaluate each model
        for name, model in models_config.items():
            print(f"\nTraining {name}...")
            
            # Train model
            model.fit(X_train, y_train)
            
            # Make predictions
            y_pred = model.predict(X_val)
            y_pred_proba = model.predict_proba(X_val) if hasattr(model, 'predict_proba') else None
            
            # Calculate metrics
            accuracy = accuracy_score(y_val, y_pred)
            precision, recall, f1, _ = precision_recall_fscore_support(y_val, y_pred, average='weighted')
            
            # Store model and scores
            self.models[name] = model
            self.model_scores[name] = {
                'accuracy': accuracy,
                'precision': precision,
                'recall': recall,
                'f1': f1,
                'predictions': y_pred,
                'true_labels': y_val
            }
            
            print(f"{name} - Accuracy: {accuracy:.4f}, F1: {f1:.4f}")
        
        return X_train, X_val, y_train, y_val
    
    def evaluate_models(self):
        """Evaluate and compare model performances"""
        print("\n=== Model Evaluation ===")
        
        # Create comparison plots
        fig, axes = plt.subplots(2, 2, figsize=(15, 12))
        
        # Performance comparison
        metrics = ['accuracy', 'precision', 'recall', 'f1']
        model_names = list(self.models.keys())
        
        performance_data = []
        for metric in metrics:
            for model_name in model_names:
                performance_data.append({
                    'Model': model_name,
                    'Metric': metric.capitalize(),
                    'Score': self.model_scores[model_name][metric]
                })
        
        perf_df = pd.DataFrame(performance_data)
        
        # Bar plot of performance metrics
        axes[0, 0].clear()
        pivot_perf = perf_df.pivot(index='Model', columns='Metric', values='Score')
        pivot_perf.plot(kind='bar', ax=axes[0, 0])
        axes[0, 0].set_title('Model Performance Comparison')
        axes[0, 0].set_ylabel('Score')
        axes[0, 0].legend(bbox_to_anchor=(1.05, 1), loc='upper left')
        axes[0, 0].tick_params(axis='x', rotation=45)
        
        # Confusion matrices for best model
        best_model_name = max(self.model_scores.keys(), 
                            key=lambda x: self.model_scores[x]['f1'])
        
        best_scores = self.model_scores[best_model_name]
        cm = confusion_matrix(best_scores['true_labels'], best_scores['predictions'])
        
        # Plot confusion matrix
        sns.heatmap(cm, annot=True, fmt='d', ax=axes[0, 1], 
                   xticklabels=self.label_encoder.classes_,
                   yticklabels=self.label_encoder.classes_)
        axes[0, 1].set_title(f'Confusion Matrix - {best_model_name}')
        axes[0, 1].set_xlabel('Predicted')
        axes[0, 1].set_ylabel('Actual')
        
        # Feature importance for best model (if available)
        try:
            if hasattr(self.models[best_model_name], 'feature_log_prob_'):
                # For Naive Bayes
                feature_names = self.tfidf_vectorizer.get_feature_names_out()
                importance = np.exp(self.models[best_model_name].feature_log_prob_[0])
                top_indices = importance.argsort()[-20:][::-1]
                
                axes[1, 0].barh(range(20), importance[top_indices])
                axes[1, 0].set_yticks(range(20))
                axes[1, 0].set_yticklabels([feature_names[i] for i in top_indices])
                axes[1, 0].set_title('Top 20 Features (Naive Bayes)')
                
            elif hasattr(self.models[best_model_name], 'coef_'):
                # For Logistic Regression or SVM
                feature_names = self.tfidf_vectorizer.get_feature_names_out()
                coef = self.models[best_model_name].coef_
                if hasattr(coef, 'toarray'):
                    coef = coef.toarray()
                
                if len(coef.shape) > 1:
                    importance = np.abs(coef[0])
                else:
                    importance = np.abs(coef)
                    
                top_indices = importance.argsort()[-20:][::-1]
                
                axes[1, 0].barh(range(20), importance[top_indices])
                axes[1, 0].set_yticks(range(20))
                axes[1, 0].set_yticklabels([feature_names[i] for i in top_indices])
                axes[1, 0].set_title(f'Top 20 Features ({best_model_name})')
            else:
                axes[1, 0].text(0.5, 0.5, 'Feature importance\nnot available', 
                               ha='center', va='center', transform=axes[1, 0].transAxes)
                axes[1, 0].set_title('Feature Importance')
        except Exception as e:
            print(f"Error plotting feature importance: {e}")
            axes[1, 0].text(0.5, 0.5, 'Error plotting\nfeature importance', 
                           ha='center', va='center', transform=axes[1, 0].transAxes)
            axes[1, 0].set_title('Feature Importance')
        
        # Genre-wise performance
        genre_performance = []
        for genre_idx, genre in enumerate(self.label_encoder.classes_):
            mask = best_scores['true_labels'] == genre_idx
            if mask.sum() > 0:
                genre_acc = accuracy_score(
                    best_scores['true_labels'][mask], 
                    best_scores['predictions'][mask]
                )
                genre_performance.append({'Genre': genre, 'Accuracy': genre_acc})
        
        if genre_performance:
            genre_df = pd.DataFrame(genre_performance)
            genre_df.plot(x='Genre', y='Accuracy', kind='bar', ax=axes[1, 1])
            axes[1, 1].set_title('Genre-wise Accuracy')
            axes[1, 1].set_ylabel('Accuracy')
            axes[1, 1].tick_params(axis='x', rotation=45)
        
        plt.tight_layout()
        plt.savefig('model_evaluation.png', dpi=300, bbox_inches='tight')
        plt.show()
        
        # Print detailed classification report
        print(f"\nDetailed Classification Report for {best_model_name}:")
        print(classification_report(
            best_scores['true_labels'], 
            best_scores['predictions'],
            target_names=self.label_encoder.classes_
        ))
        
        return best_model_name
    
    def test_on_holdout(self):
        """Test the best model on holdout test set if available"""
        if not hasattr(self, 'test_df') or not hasattr(self, 'test_solutions_df'):
            print("No test data available for holdout testing.")
            return
        
        print("\n=== Holdout Test Evaluation ===")
        
        # Get best model
        best_model_name = max(self.model_scores.keys(), 
                            key=lambda x: self.model_scores[x]['f1'])
        best_model = self.models[best_model_name]
        
        # Preprocess test descriptions
        test_processed = self.test_solutions_df['description'].apply(self.preprocess_text)
        
        # Transform using fitted TF-IDF vectorizer
        X_test = self.tfidf_vectorizer.transform(test_processed)
        
        # Get true labels
        y_test = self.label_encoder.transform(self.test_solutions_df['genre'])
        
        # Make predictions
        y_pred = best_model.predict(X_test)
        
        # Calculate metrics
        accuracy = accuracy_score(y_test, y_pred)
        precision, recall, f1, _ = precision_recall_fscore_support(y_test, y_pred, average='weighted')
        
        print(f"Holdout Test Results for {best_model_name}:")
        print(f"Accuracy: {accuracy:.4f}")
        print(f"Precision: {precision:.4f}")
        print(f"Recall: {recall:.4f}")
        print(f"F1-Score: {f1:.4f}")
        
        # Print classification report
        print("\nDetailed Test Classification Report:")
        print(classification_report(y_test, y_pred, target_names=self.label_encoder.classes_))
        
        return accuracy, precision, recall, f1
    
    def save_models(self):
        """Save trained models and vectorizers"""
        print("\n=== Saving Models ===")
        
        # Get best model
        best_model_name = max(self.model_scores.keys(), 
                            key=lambda x: self.model_scores[x]['f1'])
        
        # Save best model
        joblib.dump(self.models[best_model_name], f'best_model_{best_model_name.lower().replace(" ", "_")}.pkl')
        
        # Save all models
        joblib.dump(self.models, 'all_models.pkl')
        
        # Save vectorizer and label encoder
        joblib.dump(self.tfidf_vectorizer, 'tfidf_vectorizer.pkl')
        joblib.dump(self.label_encoder, 'label_encoder.pkl')
        
        # Save model scores
        joblib.dump(self.model_scores, 'model_scores.pkl')
        
        print(f"Models saved successfully!")
        print(f"Best model: {best_model_name}")
        
        return best_model_name

def main():
    """Main execution function"""
    print("=== Movie Genre Classification System ===")
    
    # Initialize classifier
    classifier = MovieGenreClassifier()
    
    # Load data
    train_df = classifier.load_data(
        'Genre Classification Dataset/train_data.txt',
        'Genre Classification Dataset/test_data.txt',
        'Genre Classification Dataset/test_data_solution.txt'
    )
    
    # Explore data
    genre_counts = classifier.explore_data()
    
    # Prepare features
    X, y = classifier.prepare_features()
    
    # Train models
    X_train, X_val, y_train, y_val = classifier.train_models(X, y)
    
    # Evaluate models
    best_model_name = classifier.evaluate_models()
    
    # Test on holdout set
    classifier.test_on_holdout()
    
    # Save models
    classifier.save_models()
    
    print("\n=== Training Complete ===")
    print("Check the generated plots and saved models!")

if __name__ == "__main__":
    main()