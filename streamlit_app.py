#!/usr/bin/env python3
"""
Streamlit Web App for Movie Genre Classification
Interactive web interface for predicting movie genres from plot descriptions.
"""

import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import joblib
import re
import nltk
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer
from nltk.tokenize import word_tokenize
import warnings
warnings.filterwarnings('ignore')

# Download required NLTK data
@st.cache_resource
def download_nltk_data():
    try:
        nltk.data.find('tokenizers/punkt')
        nltk.data.find('corpora/stopwords')
        nltk.data.find('corpora/wordnet')
    except LookupError:
        nltk.download('punkt')
        nltk.download('stopwords')
        nltk.download('wordnet')

@st.cache_resource
def load_models():
    """Load the trained models with caching"""
    try:
        # Try to load different model types
        model_files = [
            'best_model_svm.pkl',
            'best_model_logistic_regression.pkl',
            'best_model_naive_bayes.pkl'
        ]
        
        model = None
        model_loaded = False
        for model_file in model_files:
            try:
                model = joblib.load(model_file)
                st.success(f"Loaded model: {model_file}")
                model_loaded = True
                break
            except Exception as e:
                continue
        
        if not model_loaded:
            raise Exception("No model file found")
        
        try:
            vectorizer = joblib.load('tfidf_vectorizer.pkl')
            st.success("Loaded TF-IDF vectorizer")
        except Exception as e:
            st.error(f"Failed to load vectorizer: {e}")
            raise
            
        try:
            label_encoder = joblib.load('label_encoder.pkl')
            st.success("Loaded label encoder")
        except Exception as e:
            st.error(f"Failed to load label encoder: {e}")
            raise
        
        # Try to load model scores for comparison
        try:
            model_scores = joblib.load('model_scores.pkl')
        except:
            model_scores = None
        
        return model, vectorizer, label_encoder, model_scores
        
    except Exception as e:
        st.error(f"Error loading models: {e}")
        st.error("Please run the training script first to generate the model files.")
        return None, None, None, None

class StreamlitMoviePredictor:
    def __init__(self):
        self.lemmatizer = WordNetLemmatizer()
        self.stop_words = set(stopwords.words('english'))
        self.model = None
        self.vectorizer = None
        self.label_encoder = None
        self.model_scores = None
    
    def initialize_models(self):
        """Initialize models using cached loading function"""
        self.model, self.vectorizer, self.label_encoder, self.model_scores = load_models()
        return self.model is not None and self.vectorizer is not None and self.label_encoder is not None
    
    def preprocess_text(self, text):
        """Clean and preprocess text data"""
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
    
    def predict_genre(self, description):
        """Predict genre for a movie description"""
        if self.model is None or self.vectorizer is None or self.label_encoder is None:
            raise Exception("Models not loaded properly")
            
        # Preprocess the text
        processed_text = self.preprocess_text(description)
        
        # Vectorize the text
        text_vector = self.vectorizer.transform([processed_text])
        
        # Make prediction
        prediction = self.model.predict(text_vector)[0]
        predicted_genre = self.label_encoder.inverse_transform([prediction])[0]
        
        # Get prediction probabilities if available
        if hasattr(self.model, 'predict_proba'):
            probabilities = self.model.predict_proba(text_vector)[0]
            genre_probs = dict(zip(self.label_encoder.classes_, probabilities))
            # Sort by probability
            genre_probs = dict(sorted(genre_probs.items(), key=lambda x: x[1], reverse=True))
            return predicted_genre, genre_probs
        
        return predicted_genre, None

def main():
    st.set_page_config(
        page_title="Movie Genre Classifier",
        page_icon="🎬",
        layout="wide"
    )
    
    st.title("🎬 Movie Genre Classification")
    st.markdown("Predict movie genres based on plot descriptions using Machine Learning")
    
    # Download NLTK data
    download_nltk_data()
    
    # Initialize predictor
    predictor = StreamlitMoviePredictor()
    
    # Load models
    if not predictor.initialize_models():
        st.error("Failed to load models. Please run the training script first.")
        st.stop()
    
    # Sidebar with information
    with st.sidebar:
        st.header("About")
        st.write("""
        This app uses machine learning to classify movies into genres based on their plot descriptions.
        
        **Features:**
        - TF-IDF text vectorization
        - Multiple ML algorithms
        - Real-time predictions
        - Confidence scores
        """)
        
        st.header("Available Genres")
        if predictor.label_encoder is not None:
            genres = list(predictor.label_encoder.classes_)
            for genre in sorted(genres):
                st.write(f"• {genre.title()}")
        else:
            st.write("Genres not available")
        
        # Model performance if available
        if predictor.model_scores:
            st.header("Model Performance")
            for model_name, scores in predictor.model_scores.items():
                st.write(f"**{model_name}**")
                st.write(f"Accuracy: {scores['accuracy']:.3f}")
                st.write(f"F1-Score: {scores['f1']:.3f}")
                st.write("---")
    
    # Main interface
    col1, col2 = st.columns([2, 1])
    
    with col1:
        st.header("Enter Movie Description")
        
        # Text input
        description = st.text_area(
            "Movie Plot Description:",
            height=200,
            placeholder="Enter a detailed description of the movie plot here...",
            help="Provide a comprehensive description of the movie's plot, characters, and themes for better prediction accuracy."
        )
        
        # Example descriptions
        with st.expander("📝 Example Descriptions"):
            examples = {
                "Action/Thriller": "A former CIA operative is forced out of hiding when his past catches up with him. He must use his deadly skills to protect his family from a ruthless enemy who will stop at nothing to get revenge.",
                "Romantic Comedy": "Two busy professionals who can't stand each other are forced to work together on a project. Despite their initial hatred, they slowly fall in love while navigating hilarious misunderstandings and workplace chaos.",
                "Horror": "A family moves into an old Victorian house, unaware of its dark history. Strange occurrences begin immediately - doors slam shut, voices whisper in empty rooms, and something sinister lurks in the shadows.",
                "Documentary": "An in-depth exploration of climate change, featuring interviews with leading scientists, activists, and politicians. The film examines the causes, effects, and potential solutions to one of humanity's greatest challenges.",
                "Drama": "A struggling single mother works multiple jobs to support her children while pursuing her dream of becoming a lawyer. The film explores themes of perseverance, sacrifice, and the American Dream."
            }
            
            for genre, example in examples.items():
                if st.button(f"Use {genre} Example"):
                    st.session_state.example_text = example
        
        # Use example text if selected
        if 'example_text' in st.session_state:
            description = st.session_state.example_text
            del st.session_state.example_text
            st.rerun()
        
        # Predict button
        if st.button("🎯 Predict Genre", type="primary", use_container_width=True):
            if description.strip():
                with st.spinner("Analyzing movie description..."):
                    try:
                        predicted_genre, probabilities = predictor.predict_genre(description)
                        
                        # Store results in session state
                        st.session_state.prediction_results = {
                            'genre': predicted_genre,
                            'probabilities': probabilities,
                            'description': description
                        }
                        
                    except Exception as e:
                        st.error(f"Error making prediction: {e}")
            else:
                st.warning("Please enter a movie description first.")
    
    with col2:
        st.header("Prediction Results")
        
        if 'prediction_results' in st.session_state:
            results = st.session_state.prediction_results
            
            # Main prediction
            st.success(f"**Predicted Genre: {results['genre'].title()}**")
            
            # Confidence scores
            if results['probabilities']:
                st.subheader("Confidence Scores")
                
                # Create probability chart
                prob_df = pd.DataFrame(
                    list(results['probabilities'].items()),
                    columns=['Genre', 'Probability']
                )
                prob_df['Genre'] = prob_df['Genre'].str.title()
                
                # Bar chart
                fig = px.bar(
                    prob_df.head(5),
                    x='Probability',
                    y='Genre',
                    orientation='h',
                    title="Top 5 Genre Probabilities",
                    color='Probability',
                    color_continuous_scale='viridis'
                )
                fig.update_layout(height=300, showlegend=False)
                st.plotly_chart(fig, use_container_width=True)
                
                # Detailed probabilities
                st.subheader("All Probabilities")
                for genre, prob in results['probabilities'].items():
                    st.write(f"**{genre.title()}:** {prob:.4f}")
            
            # Text analysis
            st.subheader("Text Analysis")
            processed_text = predictor.preprocess_text(results['description'])
            word_count = len(results['description'].split())
            processed_word_count = len(processed_text.split())
            
            st.write(f"**Original words:** {word_count}")
            st.write(f"**Processed words:** {processed_word_count}")
            
            with st.expander("View Processed Text"):
                st.write(processed_text)
        
        else:
            st.info("Enter a movie description and click 'Predict Genre' to see results.")
    
    # Additional features
    st.header("📊 Batch Prediction")
    
    # File upload for batch prediction
    uploaded_file = st.file_uploader(
        "Upload CSV file with movie descriptions",
        type=['csv'],
        help="CSV should have a 'description' column"
    )
    
    if uploaded_file is not None:
        try:
            df = pd.read_csv(uploaded_file)
            
            if 'description' in df.columns:
                st.write(f"Loaded {len(df)} movies")
                
                if st.button("Predict All Genres"):
                    with st.spinner("Processing batch predictions..."):
                        predictions = []
                        for desc in df['description']:
                            try:
                                pred_genre, _ = predictor.predict_genre(str(desc))
                                predictions.append(pred_genre)
                            except:
                                predictions.append("unknown")
                        
                        df['predicted_genre'] = predictions
                        
                        # Show results
                        st.subheader("Batch Prediction Results")
                        st.dataframe(df[['description', 'predicted_genre']])
                        
                        # Download results
                        csv = df.to_csv(index=False)
                        st.download_button(
                            "Download Results",
                            csv,
                            "movie_predictions.csv",
                            "text/csv"
                        )
                        
                        # Genre distribution
                        genre_counts = df['predicted_genre'].value_counts()
                        fig = px.pie(
                            values=genre_counts.values,
                            names=genre_counts.index,
                            title="Predicted Genre Distribution"
                        )
                        st.plotly_chart(fig)
            else:
                st.error("CSV file must contain a 'description' column")
                
        except Exception as e:
            st.error(f"Error processing file: {e}")
    
    # Footer
    st.markdown("---")
    st.markdown(
        "Built with ❤️ using Streamlit, scikit-learn, and NLTK | "
        "Movie Genre Classification System"
    )

if __name__ == "__main__":
    main()