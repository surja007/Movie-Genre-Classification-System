#!/usr/bin/env python3
"""
Movie Genre Classification - Final Demo Script
Demonstrates all the key features of the system
"""

from inference import MovieGenrePredictor
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

def demo_predictions():
    """Demonstrate movie genre predictions"""
    print("🎬 Movie Genre Classification System Demo")
    print("=" * 50)
    
    # Initialize predictor
    predictor = MovieGenrePredictor()
    
    # Demo movies with various genres
    demo_movies = [
        {
            "title": "The Dark Knight",
            "description": "Batman faces his greatest challenge when the Joker wreaks havoc on Gotham City, forcing him to confront his own moral code.",
            "actual_genre": "action"
        },
        {
            "title": "The Shining",
            "description": "A writer becomes caretaker of an isolated hotel during winter, where supernatural forces drive him to madness and violence.",
            "actual_genre": "horror"
        },
        {
            "title": "When Harry Met Sally",
            "description": "Two friends navigate their relationship over the years, questioning whether men and women can truly be just friends.",
            "actual_genre": "comedy"
        },
        {
            "title": "March of the Penguins",
            "description": "A documentary following emperor penguins as they make their annual journey across Antarctica to breed.",
            "actual_genre": "documentary"
        },
        {
            "title": "The Godfather",
            "description": "The aging patriarch of an organized crime dynasty transfers control to his reluctant son.",
            "actual_genre": "crime"
        },
        {
            "title": "Toy Story",
            "description": "A cowboy toy feels threatened when a new space ranger toy becomes the favorite in a child's room.",
            "actual_genre": "animation"
        },
        {
            "title": "Casablanca",
            "description": "During World War II, an American expatriate in Morocco must choose between love and virtue.",
            "actual_genre": "drama"
        },
        {
            "title": "Star Wars",
            "description": "A young farm boy joins a rebellion against an evil galactic empire and discovers his destiny as a Jedi knight.",
            "actual_genre": "sci-fi"
        }
    ]
    
    print("\n📊 Prediction Results:")
    print("-" * 80)
    
    correct_predictions = 0
    results = []
    
    for i, movie in enumerate(demo_movies, 1):
        predicted_genre, probabilities = predictor.predict_genre(
            movie["description"], return_probabilities=True
        )
        
        is_correct = predicted_genre == movie["actual_genre"]
        if is_correct:
            correct_predictions += 1
        
        results.append({
            'title': movie['title'],
            'actual': movie['actual_genre'],
            'predicted': predicted_genre,
            'correct': is_correct,
            'confidence': probabilities[predicted_genre] if probabilities else 0
        })
        
        print(f"{i:2d}. {movie['title']:<25} | Actual: {movie['actual_genre']:<12} | "
              f"Predicted: {predicted_genre:<12} | {'✓' if is_correct else '✗'}")
        
        # Show top 3 probabilities
        if probabilities:
            top_3 = list(probabilities.items())[:3]
            print(f"    Top predictions: {', '.join([f'{g}({p:.3f})' for g, p in top_3])}")
        print()
    
    accuracy = correct_predictions / len(demo_movies)
    print(f"🎯 Demo Accuracy: {accuracy:.1%} ({correct_predictions}/{len(demo_movies)})")
    
    return results

def show_genre_distribution():
    """Show the distribution of genres in the training data"""
    print("\n📈 Training Data Genre Distribution:")
    print("-" * 40)
    
    # This would normally come from the training data
    # For demo purposes, showing the major genres
    genre_counts = {
        'drama': 13613,
        'documentary': 13096,
        'comedy': 7447,
        'short': 5073,
        'horror': 2204,
        'thriller': 1591,
        'action': 1315,
        'western': 1032,
        'reality-tv': 884,
        'family': 784
    }
    
    for genre, count in genre_counts.items():
        print(f"{genre:<15}: {count:>6,} movies")
    
    total = sum(genre_counts.values())
    print(f"{'Total':<15}: {total:>6,} movies")

def interactive_demo():
    """Interactive prediction demo"""
    print("\n🎮 Interactive Demo")
    print("-" * 20)
    print("Enter movie descriptions to get predictions (type 'quit' to exit)")
    
    predictor = MovieGenrePredictor()
    
    while True:
        description = input("\nEnter movie description: ").strip()
        
        if description.lower() == 'quit':
            break
        
        if not description:
            print("Please enter a description.")
            continue
        
        try:
            predicted_genre, probabilities = predictor.predict_genre(
                description, return_probabilities=True
            )
            
            print(f"\n🎯 Predicted Genre: {predicted_genre.upper()}")
            
            if probabilities:
                print("\nTop 5 Predictions:")
                for i, (genre, prob) in enumerate(list(probabilities.items())[:5], 1):
                    print(f"  {i}. {genre:<12}: {prob:.4f}")
        
        except Exception as e:
            print(f"Error: {e}")

def main():
    """Main demo function"""
    try:
        # Run prediction demo
        results = demo_predictions()
        
        # Show genre distribution
        show_genre_distribution()
        
        # Show system info
        print("\n🔧 System Information:")
        print("-" * 25)
        print("• Model: Support Vector Machine (SVM)")
        print("• Features: TF-IDF Vectorization (5000 features)")
        print("• Text Processing: Lemmatization, stopword removal")
        print("• Training Data: 54,214 movies")
        print("• Available Genres: 27 different genres")
        print("• Model Accuracy: ~58% on test data")
        
        print("\n🚀 Usage Options:")
        print("-" * 20)
        print("1. Interactive CLI: python3 inference.py interactive")
        print("2. Web Interface: streamlit run simple_streamlit_app.py")
        print("3. Batch Processing: Use MovieGenrePredictor class")
        print("4. API Integration: Import and use in your applications")
        
        # Ask if user wants interactive demo
        print("\n" + "=" * 60)
        response = input("Would you like to try the interactive demo? (y/n): ").strip().lower()
        
        if response in ['y', 'yes']:
            interactive_demo()
        
        print("\n✨ Demo completed! Thank you for trying the Movie Genre Classification System!")
        
    except Exception as e:
        print(f"❌ Demo failed: {e}")
        print("Please make sure you've run the training script first.")

if __name__ == "__main__":
    main()