"""
Real vs AI Image Classifier - PyTorch Prediction Module
Predict whether an image is real or AI-generated using a ResNet50 model
"""

import argparse
import torch
import torch.nn as nn
from torchvision import models, transforms
from PIL import Image
from pathlib import Path
import json


class ImageClassifier:
    """Real vs AI Image Classifier using PyTorch ResNet50"""
    
    def __init__(self, model_path, device='cpu'):
        """
        Initialize the classifier with a pre-trained model.
        
        Args:
            model_path (str): Path to the .pth model file
            device (str): Device to use ('cpu' or 'cuda')
        """
        self.device = torch.device(device if torch.cuda.is_available() else 'cpu')
        self.model_path = Path(model_path)
        
        if not self.model_path.exists():
            raise FileNotFoundError(f"Model not found: {model_path}")
        
        # Load model
        self.model = models.resnet50(pretrained=False)
        self.model.fc = nn.Linear(self.model.fc.in_features, 2)
        self.model.load_state_dict(torch.load(self.model_path, map_location=self.device))
        self.model.to(self.device)
        self.model.eval()
        
        # Define transforms (matching training)
        self.transform = transforms.Compose([
            transforms.Resize((224, 224)),
            transforms.RandomHorizontalFlip(),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406],
                               std=[0.229, 0.224, 0.225])
        ])
        
        self.class_names = ['Real', 'AI-Generated']
    
    def predict(self, image_path):
        """
        Predict whether an image is real or AI-generated.
        
        Args:
            image_path (str): Path to the image file
        
        Returns:
            dict: Prediction results with class and confidence
        """
        # Load image
        img = Image.open(image_path).convert('RGB')
        
        # Apply transforms
        img_tensor = self.transform(img).unsqueeze(0).to(self.device)
        
        # Get prediction
        with torch.no_grad():
            outputs = self.model(img_tensor)
            probabilities = torch.softmax(outputs, dim=1)
            confidence, predicted = torch.max(probabilities, 1)
        
        pred_class = self.class_names[predicted.item()]
        confidence_score = confidence.item()
        
        return {
            'class': pred_class,
            'confidence': confidence_score,
            'probabilities': {
                'Real': probabilities[0, 0].item(),
                'AI-Generated': probabilities[0, 1].item()
            }
        }
    
    def predict_batch(self, image_paths):
        """
        Predict multiple images at once.
        
        Args:
            image_paths (list): List of image file paths
        
        Returns:
            list: List of prediction results
        """
        results = []
        for image_path in image_paths:
            try:
                result = self.predict(image_path)
                result['file'] = str(image_path)
                results.append(result)
            except Exception as e:
                results.append({
                    'file': str(image_path),
                    'error': str(e)
                })
        return results


def main():
    """Command-line interface for the classifier"""
    parser = argparse.ArgumentParser(
        description='Real vs AI Image Classifier - PyTorch',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python predict.py --image sample.jpg
  python predict.py --image sample.jpg --model models/resnet50_real_vs_fake.pth
  python predict.py --image sample.jpg --device cuda (if GPU available)
        """
    )
    parser.add_argument('--image', type=str, required=True, help='Path to image file')
    parser.add_argument('--model', type=str, default='models/resnet50_real_vs_fake.pth',
                        help='Path to .pth model file')
    parser.add_argument('--device', type=str, default='cpu',
                        choices=['cpu', 'cuda'], help='Device to use')
    
    args = parser.parse_args()
    
    # Create classifier and make prediction
    classifier = ImageClassifier(args.model, device=args.device)
    result = classifier.predict(args.image)
    
    # Print results
    print(f"\n{'='*50}")
    print(f"Image: {args.image}")
    print(f"{'='*50}")
    print(f"Prediction: {result['class']}")
    print(f"Confidence: {result['confidence']:.4f} ({result['confidence']*100:.2f}%)")
    print(f"\nDetailed Probabilities:")
    print(f"  Real:          {result['probabilities']['Real']:.4f}")
    print(f"  AI-Generated:  {result['probabilities']['AI-Generated']:.4f}")
    print(f"{'='*50}\n")


if __name__ == '__main__':
    main()