# Movie Genre Classification System

A comprehensive machine learning project that predicts movie genres based on plot summaries using TF-IDF vectorization and multiple classification algorithms.

## 🎯 Project Overview

This project implements an end-to-end movie genre classification system that can automatically categorize movies into genres based on their plot descriptions. The system uses natural language processing techniques and machine learning algorithms to achieve accurate predictions with **58.3% accuracy** on the test dataset.

## 🚀 Features

- **Multiple ML Algorithms**: Naive Bayes, Logistic Regression, and Support Vector Machine (SVM)
- **Advanced Text Processing**: TF-IDF vectorization with n-grams, stopword removal, and lemmatization
- **Comprehensive Evaluation**: Accuracy, precision, recall, F1-score, and confusion matrices
- **Interactive Web App**: Streamlit-based interface for real-time predictions
- **Command Line Interface**: Interactive and batch prediction modes
- **Batch Processing**: Support for predicting multiple movies at once
- **Model Persistence**: Save and load trained models for future use
- **Visualization**: Performance comparisons, confusion matrices, and feature importance plots
- **Demo Scripts**: Complete demonstration of system capabilities

## 📊 Dataset

The project uses a movie dataset with the following structure:
- **Training Data**: `Genre Classification Dataset/train_data.txt`
- **Test Data**: `Genre Classification Dataset/test_data.txt`
- **Test Solutions**: `Genre Classification Dataset/test_data_solution.txt`

**Data Format**: `ID ::: TITLE ::: GENRE ::: DESCRIPTION`

**Available Genres**: 27 genres including drama, documentary, comedy, short, horror, thriller, action, western, reality-tv, family, adventure, music, romance, sci-fi, adult, crime, animation, sport, talk-show, fantasy, mystery, musical, biography, history, game-show, news, war

## 🛠️ Installation

1. **Clone the repository**:
```bash
git clone <repository-url>
cd movie-genre-classification
```

2. **Create virtual environment** (recommended):
```bash
python3 -m venv movie_genre_env
source movie_genre_env/bin/activate  # On Windows: movie_genre_env\Scripts\activate
```

3. **Install dependencies**:
```bash
pip install -r requirements.txt
```

4. **Download NLTK data** (automatically handled by the scripts):
```python
import nltk
nltk.download('punkt')
nltk.download('punkt_tab')
nltk.download('stopwords')
nltk.download('wordnet')
```

## 🚀 Quick Start

1. **Train the models**:
```bash
python3 movie_genre_classification.py
```

2. **Test predictions**:
```bash
python3 inference.py test
```

3. **Run demo**:
```bash
python3 demo.py
```

4. **Launch web app**:
```bash
streamlit run simple_streamlit_app.py
```

## 📋 Requirements

```
pandas==2.0.3
numpy==1.24.3
scikit-learn==1.3.0
matplotlib==3.7.2
seaborn==0.12.2
nltk==3.8.1
wordcloud==1.9.2
joblib==1.3.2
streamlit==1.25.0
plotly==5.15.0
gensim==4.3.1
```

## 🚀 Usage

### 1. Train the Models

Run the main training script to train all models and generate evaluation metrics:

```bash
python movie_genre_classification.py
```

This will:
- Load and preprocess the dataset
- Train Naive Bayes, Logistic Regression, and SVM models
- Generate performance visualizations
- Save the best performing model and components

### 2. Make Predictions

#### Interactive Mode
```bash
python inference.py interactive
```

#### Test Sample Predictions
```bash
python inference.py test
```

#### Programmatic Usage
```python
from inference import MovieGenrePredictor

predictor = MovieGenrePredictor()
genre = predictor.predict_genre("A young wizard discovers his magical powers...")
print(f"Predicted genre: {genre}")
```

### 3. Web Application

Launch the Streamlit web app for an interactive interface:

```bash
# Simple version (recommended)
streamlit run simple_streamlit_app.py

# Full-featured version
streamlit run streamlit_app.py
```

The web app provides:
- Real-time genre prediction
- Confidence scores visualization
- Batch file upload and processing
- Example descriptions for testing
- Interactive charts and analysis

### 4. Demo Script

Run the comprehensive demo to see all features:

```bash
python3 demo.py
```

This includes:
- Prediction examples with popular movies
- Interactive prediction mode
- System performance overview
- Usage instructions

## 📈 Model Performance

The system trains and compares three different algorithms:

1. **Multinomial Naive Bayes**: Fast and effective for text classification
   - Accuracy: 54.5%, F1-Score: 48.7%
2. **Logistic Regression**: Linear model with good interpretability
   - Accuracy: 58.1%, F1-Score: 54.0%
3. **Support Vector Machine**: Powerful for high-dimensional text data ⭐ **Best Model**
   - Accuracy: 58.3%, F1-Score: 55.2%

### Evaluation Metrics

- **Accuracy**: Overall prediction correctness
- **Precision**: Correct positive predictions / Total positive predictions
- **Recall**: Correct positive predictions / Total actual positives
- **F1-Score**: Harmonic mean of precision and recall
- **Confusion Matrix**: Detailed breakdown of predictions vs actual labels

### Performance Highlights

- **Training Data**: 54,214 movies across 27 genres
- **Test Data**: 54,200 movies for evaluation
- **Feature Space**: 5,000 TF-IDF features
- **Best Performance**: SVM with 58.3% accuracy
- **Strong Genres**: Documentary (75% F1), Western (83% F1), Horror (62% F1)

## 🔧 Technical Implementation

### Text Preprocessing Pipeline

1. **Lowercasing**: Convert all text to lowercase
2. **Special Character Removal**: Remove punctuation and numbers
3. **Tokenization**: Split text into individual words
4. **Stopword Removal**: Remove common English stopwords
5. **Lemmatization**: Reduce words to their root form

### Feature Extraction

- **TF-IDF Vectorization**: Convert text to numerical features
- **N-grams**: Use both unigrams and bigrams (1-2 word combinations)
- **Feature Selection**: Limit to top 5000 features
- **Document Frequency Filtering**: Remove very rare and very common terms

### Model Training

- **Cross-validation**: Ensure robust performance estimates
- **Hyperparameter Tuning**: Optimize model parameters
- **Stratified Splitting**: Maintain genre distribution in train/test splits

## 📁 Project Structure

```
movie-genre-classification/
├── Genre Classification Dataset/
│   ├── train_data.txt              # Training data (54K movies)
│   ├── test_data.txt               # Test data (54K movies)
│   ├── test_data_solution.txt      # Test labels
│   └── description.txt             # Dataset description
├── movie_genre_classification.py   # Main training script
├── inference.py                    # Prediction script with CLI
├── streamlit_app.py               # Full-featured web app
├── simple_streamlit_app.py        # Simplified web app
├── demo.py                        # Comprehensive demo script
├── test_system.py                 # System testing script
├── requirements.txt               # Dependencies
├── README.md                      # This file
├── movie_genre_env/               # Virtual environment
└── Generated Files:
    ├── best_model_svm.pkl         # Best performing model (SVM)
    ├── all_models.pkl             # All trained models
    ├── tfidf_vectorizer.pkl       # TF-IDF vectorizer
    ├── label_encoder.pkl          # Genre label encoder
    ├── model_scores.pkl           # Performance metrics
    ├── data_exploration.png       # EDA visualizations
    └── model_evaluation.png       # Performance plots
```

## 🎨 Visualizations

The system generates several visualizations:

1. **Data Exploration**:
   - Genre distribution bar chart
   - Word cloud of movie descriptions

2. **Model Evaluation**:
   - Performance comparison across models
   - Confusion matrices
   - Feature importance plots
   - Genre-wise accuracy analysis

## � Uusage Examples

### Command Line Interface
```bash
# Interactive mode
python3 inference.py interactive

# Test with sample data
python3 inference.py test

# Run comprehensive demo
python3 demo.py
```

### Web Interface
```bash
# Simple web app (recommended)
streamlit run simple_streamlit_app.py

# Full-featured web app
streamlit run streamlit_app.py
```

### Programmatic Usage
```python
from inference import MovieGenrePredictor

# Initialize predictor
predictor = MovieGenrePredictor()

# Single prediction
genre = predictor.predict_genre("A young wizard discovers his magical powers...")
print(f"Predicted genre: {genre}")

# Prediction with confidence scores
genre, probabilities = predictor.predict_genre(
    "A young wizard discovers his magical powers...", 
    return_probabilities=True
)
print(f"Predicted: {genre}")
print(f"Confidence: {probabilities[genre]:.4f}")

# Batch predictions
descriptions = ["Movie 1 plot...", "Movie 2 plot..."]
genres = predictor.predict_batch(descriptions)
```

## 🔮 Future Enhancements

- **Multi-label Classification**: Support movies with multiple genres
- **Deep Learning Models**: Implement LSTM/BERT for better accuracy
- **Word Embeddings**: Add Word2Vec/GloVe features
- **Real-time Data**: Integration with movie databases (IMDb, TMDb)
- **Advanced NLP**: Named entity recognition, sentiment analysis
- **Model Deployment**: Docker containerization and cloud deployment

## 🤝 Contributing

1. Fork the repository
2. Create a feature branch (`git checkout -b feature/amazing-feature`)
3. Commit your changes (`git commit -m 'Add amazing feature'`)
4. Push to the branch (`git push origin feature/amazing-feature`)
5. Open a Pull Request


## � Project dSummary

This Movie Genre Classification System successfully demonstrates:

✅ **Complete ML Pipeline**: From data preprocessing to model deployment  
✅ **Multiple Interfaces**: CLI, Web app, and programmatic API  
✅ **Production Ready**: Model persistence, error handling, and documentation  
✅ **Comprehensive Evaluation**: Detailed performance metrics and visualizations  
✅ **User Friendly**: Interactive demos and example usage  

### Key Achievements
- **58.3% accuracy** on 27-genre classification task
- **54,214 movies** processed for training
- **5,000 TF-IDF features** for text representation
- **3 ML algorithms** compared and evaluated
- **Multiple deployment options** for different use cases

### Files Overview
| File | Purpose | Usage |
|------|---------|-------|
| `movie_genre_classification.py` | Training script | `python3 movie_genre_classification.py` |
| `inference.py` | CLI predictions | `python3 inference.py interactive` |
| `simple_streamlit_app.py` | Web interface | `streamlit run simple_streamlit_app.py` |
| `demo.py` | Complete demo | `python3 demo.py` |
| `test_system.py` | System testing | `python3 test_system.py` |

## 🙏 Acknowledgments

- Dataset source: ftp://ftp.fu-berlin.de/pub/misc/movies/database/
- Built with scikit-learn, NLTK, and Streamlit
- Inspired by modern NLP and machine learning practices


**Happy Genre Classifying! 🎬**