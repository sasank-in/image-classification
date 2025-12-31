"""
Quick start guide for the Real vs AI Image Classifier
"""

from predict import ImageClassifier

# Basic example
classifier = ImageClassifier('models/resnet50_real_vs_fake.pth')

# To predict, uncomment and provide image path:
# result = classifier.predict('path/to/your/image.jpg')
# print(f"Prediction: {result['class']}")
# print(f"Confidence: {result['confidence']:.2%}")

print("""
========================================
Real vs AI Image Classifier - Quick Start
========================================

INSTALLATION:
  pip install -r requirements.txt

COMMAND LINE USAGE:
  python predict.py --image your_image.jpg
  python predict.py --image your_image.jpg --device cuda

PYTHON API:
  from predict import ImageClassifier
  
  classifier = ImageClassifier('models/resnet50_real_vs_fake.pth')
  result = classifier.predict('image.jpg')
  print(result)

OUTPUT FORMAT:
  {
    'class': 'Real',
    'confidence': 0.9523,
    'probabilities': {
      'Real': 0.9523,
      'AI-Generated': 0.0477
    }
  }

MODEL INFO:
  - Architecture: ResNet50
  - Input: 224x224 RGB images
  - Output: Binary classification
  - Framework: PyTorch

For more details, see README.md and docs/MODEL_INFO.md
========================================
""")
