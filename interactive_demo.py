"""
Interactive Emotion Prediction Demo
"""
from emotion_recognition import EmotionRecognizer
from sklearn.svm import SVC
import glob
import os
import random

print("=" * 70)
print(" INTERACTIVE EMOTION PREDICTION DEMO")
print("=" * 70)
print()

# Train the model
print("Step 1: Training emotion recognition model...")
print("-" * 70)
rec = EmotionRecognizer(
    model=SVC(),
    emotions=['angry', 'happy', 'sad', 'neutral'],
    balance=True,
    verbose=0
)

rec.train()
print(f"✓ Model trained with {rec.test_score():.1%} accuracy")
print()

# Get sample files
print("Step 2: Loading test audio files...")
print("-" * 70)
audio_files = glob.glob("data/validation/**/*.wav", recursive=True)

if not audio_files:
    audio_files = glob.glob("data/training/**/*.wav", recursive=True)

if not audio_files:
    print("✗ No audio files found")
    exit(1)

# Select random samples
sample_files = random.sample(audio_files, min(10, len(audio_files)))
print(f"✓ Loaded {len(sample_files)} random audio samples")
print()

# Make predictions
print("Step 3: Making predictions on audio samples...")
print("=" * 70)
print()

results = {
    'angry': [],
    'happy': [],
    'sad': [],
    'neutral': []
}

for i, audio_file in enumerate(sample_files, 1):
    try:
        prediction = rec.predict(audio_file)
        filename = os.path.basename(audio_file)
        
        # Extract actual emotion from filename if available
        actual = "unknown"
        if "_angry" in filename:
            actual = "angry"
        elif "_happy" in filename:
            actual = "happy"
        elif "_sad" in filename:
            actual = "sad"
        elif "_neutral" in filename:
            actual = "neutral"
        elif "_calm" in filename:
            actual = "calm"
        elif "_fear" in filename:
            actual = "fear"
        
        # Determine if prediction is correct
        status = "✓" if actual == prediction else "✗" if actual != "unknown" else "?"
        
        print(f"{i:2d}. {filename[:45]:45s}")
        print(f"    Actual: {actual:10s} | Predicted: {prediction.upper():10s} {status}")
        print()
        
        results[prediction].append(filename)
        
    except Exception as e:
        print(f"{i:2d}. Error processing {os.path.basename(audio_file)}: {e}")
        print()

# Summary
print("=" * 70)
print(" PREDICTION SUMMARY")
print("=" * 70)
print()
print("Distribution of predictions:")
for emotion, files in results.items():
    count = len(files)
    percentage = (count / len(sample_files)) * 100
    bar = "█" * int(percentage / 5)
    print(f"  {emotion.upper():8s}: {count:2d} ({percentage:5.1f}%) {bar}")

print()
print("=" * 70)
print()
print("The model can now be used to predict emotions from any audio file:")
print()
print("  prediction = rec.predict('path/to/audio.wav')")
print("  print(f'Detected emotion: {prediction}')")
print()
print("Try it yourself with your own audio recordings!")
print("=" * 70)
