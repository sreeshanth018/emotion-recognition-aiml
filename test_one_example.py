"""
Test with ONE example audio file
"""
from emotion_recognition import EmotionRecognizer
from sklearn.svm import SVC
import glob
import os

print("=" * 70)
print(" SINGLE AUDIO FILE PREDICTION TEST")
print("=" * 70)
print()

# Step 1: Find one audio file
print("Step 1: Finding an audio file to test...")
print("-" * 70)

audio_file = None
audio_files = glob.glob("data/validation/**/*.wav", recursive=True)

if not audio_files:
    audio_files = glob.glob("data/training/**/*.wav", recursive=True)

if audio_files:
    audio_file = audio_files[0]
    print(f"✓ Found audio file: {os.path.basename(audio_file)}")
    print(f"  Full path: {audio_file}")
else:
    print("✗ No audio files found!")
    exit(1)

print()

# Step 2: Train the model
print("Step 2: Training emotion recognition model...")
print("-" * 70)
print("Training with 4 emotions: angry, happy, sad, neutral")
print("This will take about 1-2 minutes...")
print()

rec = EmotionRecognizer(
    model=SVC(),
    emotions=['angry', 'happy', 'sad', 'neutral'],
    balance=True,
    verbose=1
)

rec.train()

print()
print(f"✓ Model trained successfully!")
print(f"  Training accuracy: {rec.train_score():.2%}")
print(f"  Testing accuracy:  {rec.test_score():.2%}")
print()

# Step 3: Extract features from the audio
print("Step 3: Extracting audio features...")
print("-" * 70)

from utils import extract_feature

features = extract_feature(audio_file, mfcc=True, chroma=True, mel=True)
print(f"✓ Extracted {len(features)} features from audio")
print(f"  Feature vector shape: {features.shape}")
print(f"  Sample values: {features[:5]}")
print()

# Step 4: Make prediction
print("Step 4: Predicting emotion...")
print("-" * 70)

prediction = rec.predict(audio_file)

print()
print("╔" + "=" * 68 + "╗")
print("║" + " " * 68 + "║")
print(f"║  PREDICTION RESULT: {prediction.upper():^48s}  ║")
print("║" + " " * 68 + "║")
print("╚" + "=" * 68 + "╝")
print()

# Step 5: Try to determine actual emotion from filename
print("Step 5: Checking actual emotion (if available in filename)...")
print("-" * 70)

filename = os.path.basename(audio_file).lower()
actual_emotion = "unknown"

emotion_keywords = {
    'angry': ['angry', 'anger'],
    'happy': ['happy', 'happiness'],
    'sad': ['sad', 'sadness'],
    'neutral': ['neutral'],
    'calm': ['calm'],
    'fear': ['fear', 'fearful'],
    'disgust': ['disgust'],
    'ps': ['ps', 'surprised', 'surprise']
}

for emotion, keywords in emotion_keywords.items():
    for keyword in keywords:
        if keyword in filename:
            actual_emotion = emotion
            break
    if actual_emotion != "unknown":
        break

print(f"  Filename: {filename}")
print(f"  Actual emotion (from filename): {actual_emotion}")
print(f"  Predicted emotion: {prediction}")

if actual_emotion != "unknown":
    if actual_emotion == prediction:
        print(f"\n  ✓ CORRECT! Prediction matches actual emotion")
    else:
        print(f"\n  ✗ INCORRECT! Predicted {prediction} but actual was {actual_emotion}")
else:
    print(f"\n  ? Cannot verify - emotion not clear from filename")

print()
print("=" * 70)
print(" TEST COMPLETE")
print("=" * 70)
print()
print("Summary:")
print(f"  Audio file tested: {os.path.basename(audio_file)}")
print(f"  Features extracted: {len(features)} dimensions")
print(f"  Model accuracy: {rec.test_score():.1%}")
print(f"  Predicted emotion: {prediction.upper()}")
print()
print("You can now use this trained model to predict any audio file:")
print()
print("  prediction = rec.predict('path/to/your/audio.wav')")
print("  print(f'Emotion: {prediction}')")
print()
print("=" * 70)
