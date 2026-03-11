import os
import time
import copy
import argparse
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, WeightedRandomSampler
from torchvision import datasets, models, transforms
from torchvision.models import ResNet50_Weights

def get_sampler(dataset):
    """
    Creates a WeightedRandomSampler to handle highly imbalanced datasets.
    """
    targets = dataset.targets
    class_counts = np.bincount(targets)
    print(f"Dataset class counts: {class_counts}")
    
    # Calculate weight for each class (inverse frequency)
    class_weights = 1.0 / torch.tensor(class_counts, dtype=torch.float)
    
    # Assign weight to each sample based on its class
    sample_weights = class_weights[targets]
    
    # Create sampler (num_samples = total length of dataset)
    sampler = WeightedRandomSampler(
        weights=sample_weights,
        num_samples=len(sample_weights),
        replacement=True
    )
    return sampler, class_weights

def build_model(num_classes=3):
    """
    Builds the ResNet50 architecture matching the fastAPI app.py
    """
    # Start with ImageNet pre-trained weights for faster and better convergence
    m = models.resnet50(weights=ResNet50_Weights.IMAGENET1K_V2)
    in_features = m.fc.in_features
    # Replace the final fully connected layer with our custom sequential block
    m.fc = nn.Sequential(
        nn.BatchNorm1d(in_features),
        nn.Dropout(0.45),
        nn.Linear(in_features, 512),
        nn.ReLU(),
        nn.Dropout(0.25),
        nn.Linear(512, num_classes),
    )
    return m

def train_model(data_dir, num_epochs=25, batch_size=32):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    # 1. Data Augmentation and Normalization
    # More aggressive augmentation for training helps with minority classes
    data_transforms = {
        'train': transforms.Compose([
            transforms.RandomResizedCrop(224, scale=(0.8, 1.0)),
            transforms.RandomHorizontalFlip(),
            transforms.RandomRotation(15),
            transforms.ColorJitter(brightness=0.2, contrast=0.2),
            transforms.ToTensor(),
            transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
        ]),
        'validation': transforms.Compose([
            transforms.Resize(256),
            transforms.CenterCrop(224),
            transforms.ToTensor(),
            transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
        ]),
    }

    train_dir = os.path.join(data_dir, 'train')
    val_dir = os.path.join(data_dir, 'validation')
    
    # Fallback to test dir if validation doesn't exist
    if not os.path.exists(val_dir) and os.path.exists(os.path.join(data_dir, 'test')):
        print("Validation folder not found. Using 'test' folder for validation.")
        val_dir = os.path.join(data_dir, 'test')

    if not os.path.exists(train_dir) or not os.path.exists(val_dir):
        print(f"Error: Could not find train or validation directories in {data_dir}")
        return

    image_datasets = {
        'train': datasets.ImageFolder(train_dir, data_transforms['train']),
        'validation': datasets.ImageFolder(val_dir, data_transforms['validation'])
    }
    
    # Validate classes
    classes = image_datasets['train'].classes
    print("Classes found:", classes)
    if classes != ["benign", "malignant", "normal"]:
        print("WARNING: Classes are not purely alphabetical matching user expectation.")
        print("They must be 0: benign, 1: malignant, 2: normal for app.py to work correctly.")

    # 2. Setup Sampler for Imbalanced Data
    print("Preparing WeightedRandomSampler...")
    sampler, class_weights = get_sampler(image_datasets['train'])

    # Default to 0 workers on windows to avoid issues, switch to 4 on linux/mac
    num_workers = 0 if os.name == 'nt' else 4
    
    dataloaders = {
        'train': DataLoader(image_datasets['train'], batch_size=batch_size, sampler=sampler, num_workers=num_workers, pin_memory=True),
        'validation': DataLoader(image_datasets['validation'], batch_size=batch_size, shuffle=False, num_workers=num_workers, pin_memory=True)
    }

    dataset_sizes = {x: len(image_datasets[x]) for x in ['train', 'validation']}

    # 3. Model Setup
    model = build_model(num_classes=len(classes))
    model = model.to(device)

    # 4. Loss and Optimizer
    # Label smoothing helps prevent over-confidence.
    criterion = nn.CrossEntropyLoss(label_smoothing=0.1)

    # We use a lower learning rate for the pretrained backbone, and higher for the new FC layer
    backbone_params = []
    head_params = []
    for name, param in model.named_parameters():
        if "fc" in name:
            head_params.append(param)
        else:
            backbone_params.append(param)

    optimizer = optim.AdamW([
        {'params': backbone_params, 'lr': 1e-4}, # smaller LR for backbone
        {'params': head_params, 'lr': 1e-3}      # larger LR for fc head
    ], weight_decay=1e-4)

    # Learning rate scheduler
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='max', factor=0.5, patience=3, )

    # 5. Training Loop
    best_model_wts = copy.deepcopy(model.state_dict())
    best_acc = 0.0

    print("Starting Training...")
    since = time.time()

    for epoch in range(num_epochs):
        print(f'Epoch {epoch+1}/{num_epochs}')
        print('-' * 10)

        for phase in ['train', 'validation']:
            if phase == 'train':
                model.train()
            else:
                model.eval()

            running_loss = 0.0
            running_corrects = 0

            # Iterate over data
            for inputs, labels in dataloaders[phase]:
                inputs = inputs.to(device)
                labels = labels.to(device)

                optimizer.zero_grad()

                # Forward
                with torch.set_grad_enabled(phase == 'train'):
                    outputs = model(inputs)
                    _, preds = torch.max(outputs, 1)
                    loss = criterion(outputs, labels)

                    # Backward + optimize only if in training phase
                    if phase == 'train':
                        loss.backward()
                        optimizer.step()

                running_loss += loss.item() * inputs.size(0)
                running_corrects += torch.sum(preds == labels.data)

            epoch_loss = running_loss / dataset_sizes[phase]
            epoch_acc = running_corrects.double() / dataset_sizes[phase]

            print(f'{phase} Loss: {epoch_loss:.4f} Acc: {epoch_acc:.4f}')

            # deep copy the model if it's the best validation accuracy
            if phase == 'validation':
                if isinstance(scheduler, optim.lr_scheduler.ReduceLROnPlateau):
                    scheduler.step(epoch_acc)
                else:
                    scheduler.step()
                    
                if epoch_acc >= best_acc:
                    best_acc = epoch_acc
                    best_model_wts = copy.deepcopy(model.state_dict())
                    print(f"*** New best validation accuracy: {best_acc:.4f} ***")

        print()

    time_elapsed = time.time() - since
    print(f'Training complete in {time_elapsed // 60:.0f}m {time_elapsed % 60:.0f}s')
    print(f'Best val Acc: {best_acc:4f}')

    # Load best model weights and save
    model.load_state_dict(best_model_wts)
    
    # Save in format app.py expects
    save_path = 'Resnet_fineTuning.pth'
    torch.save(model.state_dict(), save_path)
    print(f"Model saved successfully to {save_path}")
    print("You can now run 'uvicorn app:app --reload' to start the server.")

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Train ResNet50 on Imbalanced Fetal Ultrasound Dataset')
    parser.add_argument('--data_dir', type=str, required=True, help='Path to the dataset directory (should contain train/ and validation/ or test/ subfolders)')
    parser.add_argument('--epochs', type=int, default=25, help='Number of epochs to train')
    parser.add_argument('--batch_size', type=int, default=32, help='Batch size')
    
    args = parser.parse_args()
    train_model(args.data_dir, num_epochs=args.epochs, batch_size=args.batch_size)
