import os
import json
import sys
import yaml
import argparse
import numpy as np
import torch
from torchvision import transforms
from torch.utils.data import DataLoader
from sklearn.metrics import classification_report, accuracy_score, precision_score, recall_score, f1_score, confusion_matrix
import matplotlib.pyplot as plt
import seaborn as sns
from itertools import product

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "../../")))

from src.data.dataset import AffectNetDataset
from src.models.dcnn import ProposedDCNN
from src.models.pretrained.densenet import DenseNet201
from src.models.pretrained.inception import InceptionV3
from src.models.pretrained.resnet import ResNet50
from src.models.pretrained.vgg16 import VGG16
from src.models.pretrained.vgg19 import VGG19
from src.models.pretrained.xception import Xception

def load_config(config_path):
    with open(config_path, "r") as f:
        return yaml.safe_load(f)

def get_model(model_name, num_classes):
    models = {
        "ProposedDCNN": ProposedDCNN(num_classes=num_classes),
        "DenseNet201": DenseNet201(num_classes=num_classes),
        "InceptionV3": InceptionV3(num_classes=num_classes),
        "ResNet50": ResNet50(num_classes=num_classes),
        "VGG16": VGG16(num_classes=num_classes),
        "VGG19": VGG19(num_classes=num_classes),
        "Xception": Xception(num_classes=num_classes),
    }
    return models.get(model_name, ProposedDCNN(num_classes=num_classes))

def load_models(model_dir, model_names):
    models = {}
    for model_name in model_names:
        model_path = os.path.join(model_dir, f"{model_name}.pth")
        model = get_model(model_name, num_classes=7)
        model.load_state_dict(torch.load(model_path, map_location=torch.device("cuda" if torch.cuda.is_available() else "cpu")))
        model.eval()
        models[model_name] = model
    return models

def generate_predictions(models, dataloader, device):
    predictions = {}
    true_labels = []

    for model_name, model in models.items():
        model.to(device)
        model_predictions = []

        with torch.no_grad():
            for images, labels in dataloader:
                images = images.to(device)
                outputs = model(images)
                model_predictions.extend(torch.softmax(outputs, dim=1).cpu().numpy())
                if model_name == list(models.keys())[0]:  
                    true_labels.extend(labels.cpu().numpy())

        predictions[model_name] = np.array(model_predictions)

    return predictions, np.array(true_labels)

def weighted_voting(predictions, selected_models, model_weights):
    ensemble_predictions = np.zeros_like(predictions[selected_models[0]])

    for model_name in selected_models:
        ensemble_predictions += model_weights[model_name] * predictions[model_name]

    return np.argmax(ensemble_predictions, axis=1)

def generate_weight_combinations(num_models, step):
    num_steps = int(round(1.0 / step)) + 1
    weight_values = [round(i * step, 10) for i in range(num_steps)]
    
    all_combinations = []
    
    def generate_recursive(remaining_weight, remaining_models, current_combination):
        if remaining_models == 1:
            final_weight = round(remaining_weight, 10)
            if abs(final_weight - round(final_weight / step) * step) < 1e-9:
                if 0 <= final_weight <= 1.0:
                    all_combinations.append(current_combination + [final_weight])
            return
        
        for weight in weight_values:
            if weight <= remaining_weight + 1e-9:
                generate_recursive(
                    round(remaining_weight - weight, 10),
                    remaining_models - 1,
                    current_combination + [weight]
                )
    
    generate_recursive(1.0, num_models, [])
    
    return all_combinations

def find_best_weights(predictions, true_labels, selected_models, step):
    print(f"Number of models: {len(selected_models)}")
    
    weight_combinations = generate_weight_combinations(len(selected_models), step)
    
    best_accuracy = 0.0
    best_weights = None
    best_predictions = None
    
    for i, weights in enumerate(weight_combinations):    
        weight_dict = {model: weight for model, weight in zip(selected_models, weights)}
        y_pred = weighted_voting(predictions, selected_models, weight_dict)
        accuracy = accuracy_score(true_labels, y_pred)
        
        if accuracy > best_accuracy:
            best_accuracy = accuracy
            best_weights = weight_dict.copy()
            best_predictions = y_pred
    
    return best_weights, best_accuracy, best_predictions

def evaluate_ensemble(y_true, y_pred, args, dataset_name="validation"):
    print(f"{dataset_name.upper()} SET RESULTS")
    print(classification_report(y_true, y_pred))
    print(f'Accuracy: {accuracy_score(y_true, y_pred):.4f}')
    print(f'Precision: {precision_score(y_true, y_pred, average="weighted"):.4f}')
    print(f'Recall: {recall_score(y_true, y_pred, average="weighted"):.4f}')
    print(f'F1-Score: {f1_score(y_true, y_pred, average="weighted"):.4f}')

    labels = ['angry', 'disgust', 'fear', 'happy', 'neutral', 'sad', 'surprise']
    conf_matrix = confusion_matrix(y_true, y_pred)

    plt.figure(figsize=(10, 8))
    sns.heatmap(conf_matrix, annot=True, fmt='d', cmap='OrRd', square=True, xticklabels=labels, yticklabels=labels)
    plt.title(f'Confusion Matrix - Weighted Voting ({dataset_name.capitalize()})')
    plt.xlabel('Predicted Values')
    plt.ylabel('Actual Values')

    os.makedirs('outputs', exist_ok=True)
    filename = f'outputs/weighted_voting_{"proposed" if args.use_proposed_dcnn else "baseline"}_{args.num_models}_{dataset_name}_step{args.step}.png'
    plt.savefig(filename)
    plt.close()

def save_best_weights(best_weights, best_accuracy, args):
    os.makedirs('outputs', exist_ok=True)
    
    weights_info = {
        'best_weights': best_weights,
        'validation_accuracy': best_accuracy,
        'step': args.step,
        'num_models': args.num_models,
        'use_proposed_dcnn': args.use_proposed_dcnn,
        'models': list(best_weights.keys())
    }
    
    filename = f'outputs/best_weights_{"proposed" if args.use_proposed_dcnn else "baseline"}_{args.num_models}_step{args.step}.json'
    
    with open(filename, 'w') as f:
        json.dump(weights_info, f, indent=4)
    
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--config', type=str, required=True, help='Path to YAML config file')
    parser.add_argument('--use_proposed_dcnn', type=bool, default=False, help='Include ProposedDCNN model')
    parser.add_argument('--num_models', type=int, default=2, help='Number of top models to use')
    parser.add_argument('--model_performance', type=str, default='model_performance.json', help='Path to JSON with model accuracies')
    parser.add_argument('--step', type=float, default=0.1, help='Step size for weight adjustments')

    args = parser.parse_args()

    config = load_config(args.config)
    model_dir = "checkpoints"
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    with open(args.model_performance, 'r') as f:
        model_performance = json.load(f)

    sorted_models = sorted(model_performance.items(), key=lambda x: x[1]['train_accuracy'], reverse=True)

    if args.use_proposed_dcnn:
        top_models = [model[0] for model in sorted_models[: args.num_models]]
    else:
        filtered_models = [model[0] for model in sorted_models if model[0] != "ProposedDCNN"]
        top_models = filtered_models[: args.num_models]

    print(f"Selected models: {top_models}")

    models = load_models(model_dir, top_models)

    transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ])
    

    valid_dataset = AffectNetDataset(root_dir=config['dataset']['dataset_root'], transform=transform, config=config, split='valid')
    valid_dataloader = DataLoader(valid_dataset, batch_size=config['training']['batch_size'], shuffle=False, num_workers=4)
    valid_predictions, y_valid = generate_predictions(models, valid_dataloader, device)

    best_weights, best_val_accuracy, best_valid_pred = find_best_weights(valid_predictions, y_valid, top_models, args.step)
    evaluate_ensemble(y_valid, best_valid_pred, args, dataset_name="validation")
    save_best_weights(best_weights, best_val_accuracy, args)

    test_dataset = AffectNetDataset(root_dir=config['dataset']['dataset_root'], transform=transform, config=config, split='test')
    test_dataloader = DataLoader(test_dataset, batch_size=config['training']['batch_size'], shuffle=False, num_workers=4)
    test_predictions, y_test = generate_predictions(models, test_dataloader, device)
    
    y_test_pred = weighted_voting(test_predictions, top_models, best_weights)
    evaluate_ensemble(y_test, y_test_pred, args, dataset_name="test")

if __name__ == "__main__":
    main()