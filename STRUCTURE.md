# Project Directory Structure

```
image-classifier/
│
├── predict.py                    # Main prediction script - PyTorch
├── examples.py                   # Usage examples
├── QUICKSTART.py                 # Quick start guide
├── requirements.txt              # Python dependencies
├── README.md                     # Comprehensive documentation
├── LICENSE                       # MIT License
├── .gitignore                    # Git ignore patterns
├── CONTRIBUTING.md               # Contribution guidelines
│
├── models/                       # Pre-trained models
│   └── resnet50_real_vs_fake.pth # ResNet50 trained model
│
├── data/                         # Sample data directory
│   ├── real/                     # Real image samples
│   └── ai_generated/             # AI-generated image samples
│
├── docs/                         # Documentation
│   └── MODEL_INFO.md             # Detailed model specifications
│
└── examples/                     # Example scripts
    └── (future examples)
```

## File Descriptions

- **predict.py** - Main module with ImageClassifier class for predictions
- **examples.py** - Example usage patterns
- **QUICKSTART.py** - Quick reference guide
- **requirements.txt** - PyTorch and dependencies
- **README.md** - Full project documentation
- **LICENSE** - MIT license
- **.gitignore** - Git ignore rules
- **CONTRIBUTING.md** - Contribution guidelines
- **models/resnet50_real_vs_fake.pth** - Pre-trained PyTorch model
- **data/** - Directory for sample images
- **docs/MODEL_INFO.md** - Detailed model specifications

## Key Technologies

- PyTorch 2.0+
- TorchVision
- ResNet50 architecture
- ImageNet normalization
