#!/usr/bin/env python3
"""
Simple Streamlit Web App for Movie Genre Classification
"""

import streamlit as st
import pandas as pd
import plotly.express as px
from inference import MovieGenrePredictor
import warnings
warnings.filterwarnings('ignore')

def main():
    st.set_page_config(
        page_title="Movie Genre Classifier",
        page_icon="🎬",
        layout="wide"
    )
    
    st.title("🎬 Movie Genre Classification")
    st.markdown("Predict movie genres based on plot descriptions using Machine Learning")
    
    # Initialize predictor
    try:
        if 'predictor' not in st.session_state:
            with st.spinner("Loading models..."):
                st.session_state.predictor = MovieGenrePredictor()
                st.success("Models loaded successfully!")
        
        predictor = st.session_state.predictor
        
    except Exception as e:
        st.error(f"Error loading models: {e}")
        st.error("Please run the training script first to generate the model files.")
        st.stop()
    
    # Sidebar with information
    with st.sidebar:
        st.header("About")
        st.write("""
        This app uses machine learning to classify movies into genres based on their plot descriptions.
        
        **Features:**
        - TF-IDF text vectorization
        - SVM classifier
        - Real-time predictions
        - Confidence scores
        """)
        
        st.header("Available Genres")
        genres = list(predictor.label_encoder.classes_)
        for genre in sorted(genres):
            st.write(f"• {genre.title()}")
    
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
                        predicted_genre, probabilities = predictor.predict_genre(
                            description, return_probabilities=True
                        )
                        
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
                for genre, prob in list(results['probabilities'].items())[:10]:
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