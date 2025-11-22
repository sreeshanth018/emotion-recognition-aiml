"""
Simple demo of the Speech Emotion Recognition project
"""
from emotion_recognition import EmotionRecognizer
from sklearn.svm import SVC
import os

print("=" * 60)
print("SPEECH EMOTION RECOGNITION DEMO")
print("=" * 60)
print()

# Check if we have audio files to test
test_files = []
data_dir = "data/validation"
if os.path.exists(data_dir):
    for root, dirs, files in os.walk(data_dir):
        for file in files:
            if file.endswith('.wav'):
                test_files.append(os.path.join(root, file))
                if len(test_files) >= 3:
                    break
        if len(test_files) >= 3:
            break

print("This project performs emotion recognition from speech audio.")
print()
print("Features:")
print("  - Extracts MFCC, Chroma, and MEL spectrogram features")
print("  - Supports 9 emotions: neutral, calm, happy, sad, angry,")
print("    fear, disgust, pleasant surprise, and boredom")
print("  - Uses sklearn classifiers (SVM, RandomForest, etc.)")
print("  - Can also use deep learning (LSTM/GRU)")
print()

# Initialize a simple classifier
print("Initializing emotion recognizer with SVM classifier...")
print(f"Training on emotions: ['sad', 'neutral', 'happy']")
print()

try:
    rec = EmotionRecognizer(
        model=SVC(),
        emotions=['sad', 'neutral', 'happy'],
        balance=True,
        verbose=0
    )
    
    print("Training the model... (this may take a few minutes)")
    rec.train()
    print(f"✓ Training complete!")
    print(f"  - Train accuracy: {rec.train_score():.2%}")
    print(f"  - Test accuracy: {rec.test_score():.2%}")
    print()
    
    if test_files:
        print("Testing predictions on sample files:")
        for i, file in enumerate(test_files[:3], 1):
            prediction = rec.predict(file)
            filename = os.path.basename(file)
            print(f"  {i}. {filename:50s} -> {prediction}")
        print()
    
    print("=" * 60)
    print("To use this project:")
    print("  1. Train a model: python emotion_recognition.py")
    print("  2. Test with live audio: python test.py")
    print("  3. Run grid search: python grid_search.py")
    print("=" * 60)
    
except Exception as e:
    print(f"Error: {e}")
    print()
    print("Note: The model needs training data in the data/ directory.")
    print("The RAVDESS and EMO-DB datasets should be present for training.")
    print()
    print("You can still explore the code:")
    print("  - emotion_recognition.py - Main sklearn-based recognizer")
    print("  - deep_emotion_recognition.py - Deep learning recognizer")
    print("  - data_extractor.py - Audio feature extraction")
    print("=" * 60)
