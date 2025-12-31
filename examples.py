"""
Examples of using the Real vs AI Image Classifier
"""

from predict import ImageClassifier


def example_single_prediction():
    """Example: Predict a single image"""
    print("\n=== Single Image Prediction ===")
    
    # Initialize classifier
    classifier = ImageClassifier('models/resnet50_real_vs_fake.pth', device='cpu')
    
    # Predict
    result = classifier.predict('data/real/sample.jpg')
    
    print(f"Result: {result['class']}")
    print(f"Confidence: {result['confidence']:.4f}")


def example_batch_prediction():
    """Example: Predict multiple images"""
    print("\n=== Batch Prediction ===")
    
    classifier = ImageClassifier('models/resnet50_real_vs_fake.pth')
    
    image_files = [
        'data/real/image1.jpg',
        'data/real/image2.jpg',
        'data/ai_generated/image3.jpg'
    ]
    
    results = classifier.predict_batch(image_files)
    
    for result in results:
        print(f"{result['file']}: {result['class']} ({result['confidence']:.2%})")


def example_gpu_prediction():
    """Example: Use GPU if available"""
    print("\n=== GPU Prediction ===")
    
    # Initialize with CUDA
    classifier = ImageClassifier('models/resnet50_real_vs_fake.pth', device='cuda')
    
    result = classifier.predict('data/real/sample.jpg')
    print(f"GPU Prediction: {result['class']}")


if __name__ == '__main__':
    # Uncomment to run examples
    # example_single_prediction()
    # example_batch_prediction()
    # example_gpu_prediction()
    
    print("""
    To run examples, uncomment the function calls in this file.
    Make sure you have sample images in:
    - data/real/
    - data/ai_generated/
    """)
