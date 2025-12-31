# Real vs AI Image Classifier

A PyTorch-based deep learning model that distinguishes between real photographs and AI-generated images using ResNet50.

## Features

- ✅ Binary classification: Real vs AI-generated
- ✅ Pre-trained ResNet50 architecture
- ✅ GPU support (CUDA)
- ✅ Batch prediction capability
- ✅ Professional PyTorch implementation

## Installation

### Prerequisites

- Python 3.8+
- pip

### Setup

```bash
# Clone repository
git clone https://github.com/your-username/image-classifier.git
cd image-classifier

# Install dependencies
pip install -r requirements.txt
```

## Quick Start

### Command Line Usage

```bash
python predict.py --image your_image.jpg
```

### With specific model path

```bash
python predict.py --image your_image.jpg --model models/resnet50_real_vs_fake.pth
```

### With GPU (if available)

```bash
python predict.py --image your_image.jpg --device cuda
```

### Python API

```python
from predict import ImageClassifier

# Initialize classifier
classifier = ImageClassifier('models/resnet50_real_vs_fake.pth')

# Predict single image
result = classifier.predict('image.jpg')
print(f"Prediction: {result['class']}")
print(f"Confidence: {result['confidence']:.2%}")

# Batch prediction
results = classifier.predict_batch(['image1.jpg', 'image2.jpg', 'image3.jpg'])
```

## Model Details

- **Architecture**: ResNet50
- **Input Size**: 224x224 RGB images
- **Output**: Binary classification (Real / AI-Generated)
- **Framework**: PyTorch
- **Pretrained**: ImageNet weights

### Image Preprocessing

Images are preprocessed with:
- Resize to 224x224
- Horizontal flip augmentation
- Normalization (ImageNet standard)
  - Mean: [0.485, 0.456, 0.406]
  - Std: [0.229, 0.224, 0.225]

## Project Structure

```
image-classifier/
├── README.md
├── requirements.txt
├── .gitignore
├── LICENSE
├── predict.py                          # Main prediction script
├── models/
│   └── resnet50_real_vs_fake.pth       # Pre-trained model
├── data/                               # Sample images
│   ├── real/
│   └── ai_generated/
└── docs/
    └── MODEL_INFO.md
```

## Results Format

The prediction returns:
```json
{
  "class": "Real",
  "confidence": 0.9523,
  "probabilities": {
    "Real": 0.9523,
    "AI-Generated": 0.0477
  }
}
```

## Performance

- **Input**: 224x224 RGB images
- **Output Speed**: ~50-100ms per image (CPU), ~5-10ms (GPU)
- **Memory**: ~2GB (model + batch processing)

## Limitations

- Works best with clear, well-lit images
- May have variable accuracy with heavily edited images
- Trained on specific datasets - generalization varies

## License

MIT License - See [LICENSE](LICENSE)

## Contributing

Contributions welcome! See [CONTRIBUTING.md](CONTRIBUTING.md)

## Citation

If you use this model in research, please cite:

```bibtex
@software{real_vs_ai_classifier_2025,
  author = {Your Name},
  title = {Real vs AI Image Classifier},
  year = {2025},
  url = {https://github.com/your-username/image-classifier}
}
```

## Support

For issues and questions, please open an issue on GitHub.
