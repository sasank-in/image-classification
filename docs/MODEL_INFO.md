# Model Information - ResNet50 Real vs AI Classifier

## Model Specifications

- **Name**: ResNet50 Real vs AI Image Classifier
- **Architecture**: ResNet50 (pre-trained on ImageNet)
- **Framework**: PyTorch
- **Input Shape**: (3, 224, 224) - RGB images
- **Output**: 2-class classification logits
- **Classes**:
  - 0: Real photograph
  - 1: AI-generated image

## Input Preprocessing

All input images must be preprocessed as follows:

```python
transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.RandomHorizontalFlip(),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406],
                       std=[0.229, 0.224, 0.225])
])
```

**Details:**
- Resize to 224x224 pixels
- Apply horizontal flip (augmentation)
- Convert to tensor (0-1 range)
- Normalize using ImageNet statistics

## Performance Metrics

- **Accuracy**: [Your accuracy %]
- **Precision**: [Your precision %]
- **Recall**: [Your recall %]
- **F1-Score**: [Your F1 %]

## Model Weights

- **File**: `resnet50_real_vs_fake.pth`
- **Format**: PyTorch state_dict
- **Size**: ~102 MB
- **Training Date**: 2025

## Training Details

- **Dataset**: [Your dataset info]
- **Training Epochs**: [Number]
- **Batch Size**: [Size]
- **Optimizer**: [e.g., SGD, Adam]
- **Learning Rate**: [Rate]
- **Loss Function**: CrossEntropyLoss

## Usage

```python
from predict import ImageClassifier

classifier = ImageClassifier('models/resnet50_real_vs_fake.pth')
result = classifier.predict('image.jpg')
```

## Limitations & Considerations

- Trained on specific image distributions
- May struggle with:
  - Very small/large images
  - Heavily compressed images
  - Unusual angles or lighting
  - Out-of-distribution data

## References

- ResNet: He et al., "Deep Residual Learning for Image Recognition" (2015)
- ImageNet Normalization: Standard preprocessing

## Version History

- **v1.0** (2025-01-01): Initial release
