import torch
import torch.nn as nn
import torch.optim as optim
from torchvision import datasets, transforms, models
from torch.utils.data import random_split, DataLoader
import os
import time
from tqdm import tqdm

class TransformedDataset(torch.utils.data.Dataset):
    def __init__(self, subset, transform):
        self.subset = subset
        self.transform = transform
    def __getitem__(self, index):
        x, y = self.subset[index]
        return self.transform(x), y
    def __len__(self):
        return len(self.subset)

def train_from_best_model():
    # ============ CONFIG ============
    ### YOUR CHANGE: Correctly pointing to your new 26-letter dataset
    DATA_DIR = r"C:\Users\jeeva\live_sign_translator\my_dataset_processed"
    
    EXISTING_MODEL_PATH = r"C:\Users\jeeva\live_sign_translator\models\letter_classifier_26class.pth"
    
    ### NEW NAME: A new name to reflect it's trained on 26 classes
    MODEL_OUT = r"C:\Users\jeeva\live_sign_translator\models\letter_classifier_26classnew.pth"
    ONNX_OUT = r"C:\Users\jeeva\live_sign_translator\models\letter_classifier_26classnew.onnx"
    
    ### YOUR CHANGE: Correctly setting the number of classes
    NUM_CLASSES = 26
    
    BATCH_SIZE = 64
    FINETUNE_EPOCHS = 8 # A few more epochs might be good for the new layer
    LR_FINETUNE = 5e-5 # We can use a slightly higher LR since the last layer is new
    
    VAL_SPLIT = 0.2
    WEIGHT_DECAY = 1e-4
    # ================================

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"🚀 Using device: {device}")

    # (Data transforms and dataloaders are the same)
    train_transform = transforms.Compose([
        transforms.RandomResizedCrop(224, scale=(0.8, 1.0)),
        transforms.RandomPerspective(distortion_scale=0.2, p=0.5),
        transforms.RandomRotation(20),
        transforms.RandomHorizontalFlip(),
        transforms.ColorJitter(brightness=0.3, contrast=0.3, saturation=0.3),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
    ])
    val_transform = transforms.Compose([
        transforms.Resize(256),
        transforms.CenterCrop(224),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
    ])
    
    print(f"💿 Loading your personal 26-class dataset from: {DATA_DIR}")
    full_dataset = datasets.ImageFolder(DATA_DIR)
    found_classes = len(full_dataset.classes)
    assert found_classes == NUM_CLASSES, f"Error: Expected {NUM_CLASSES} classes, but found {found_classes} in your folder."
    train_size = int((1 - VAL_SPLIT) * len(full_dataset))
    val_size = len(full_dataset) - train_size
    train_data, val_data = random_split(full_dataset, [train_size, val_size])
    train_data = TransformedDataset(train_data, train_transform)
    val_data = TransformedDataset(val_data, val_transform)
    train_loader = DataLoader(train_data, batch_size=BATCH_SIZE, shuffle=True, num_workers=4, pin_memory=True)
    val_loader = DataLoader(val_data, batch_size=BATCH_SIZE, num_workers=4, pin_memory=True)
    print(f"✅ Training samples: {len(train_data)} | Validation samples: {len(val_data)}")

    # 3. Model Loading with the "Brain Transplant"
    print("🧠 Initializing MobileNetV2 for transfer learning...")
    model = models.mobilenet_v2() # Start with the base architecture
    
    ### CRITICAL CHANGE: The Smart Loading Logic ###
    print(f"💾 Loading weights from your previous 29-class model...")
    # Load the entire state dictionary from your old model
    pretrained_dict = torch.load(EXISTING_MODEL_PATH)
    
    # Create a new dictionary for the new model
    model_dict = model.state_dict()
    
    # 1. Filter out weights from the final classifier layer (the "brain")
    pretrained_dict = {k: v for k, v in pretrained_dict.items() if not k.startswith('classifier')}
    
    # 2. Update the new model's dictionary with the filtered weights
    model_dict.update(pretrained_dict)
    
    # 3. Load the updated dictionary into the model. It will load all matching layers.
    model.load_state_dict(model_dict)
    
    # Now, attach the new, correctly sized classifier
    model.classifier[1] = nn.Linear(model.last_channel, NUM_CLASSES)
    print("✅ Transfer complete. All layers except the classifier have been loaded.")
    
    model = model.to(device)
    criterion = nn.CrossEntropyLoss()
    
    # (The rest of the script is the fine-tuning loop, which is correct)
    print("\n🔥 Starting final fine-tuning phase...")
    optimizer = optim.Adam(model.parameters(), lr=LR_FINETUNE, weight_decay=WEIGHT_DECAY)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=FINETUNE_EPOCHS)
    
    best_acc = 0.0
    start_time = time.time()
    for epoch in range(FINETUNE_EPOCHS):
        epoch_start_time = time.time()
        print("-" * 50)
        print(f"🌟 Fine-tune Epoch [{epoch+1}/{FINETUNE_EPOCHS}]")
        
        model.train()
        train_pbar = tqdm(train_loader, desc=f"Training", unit="batch")
        total_train_loss = 0
        for imgs, labels in train_pbar:
            imgs, labels = imgs.to(device), labels.to(device)
            optimizer.zero_grad()
            outputs = model(imgs)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()
            total_train_loss += loss.item()
            train_pbar.set_postfix(loss=loss.item())

        model.eval()
        total_val_loss = 0
        correct, total = 0, 0
        val_pbar = tqdm(val_loader, desc=f"Validating", unit="batch")
        with torch.no_grad():
            for imgs, labels in val_pbar:
                imgs, labels = imgs.to(device), labels.to(device)
                outputs = model(imgs)
                loss = criterion(outputs, labels)
                total_val_loss += loss.item()
                _, predicted = torch.max(outputs.data, 1)
                total += labels.size(0)
                correct += (predicted == labels).sum().item()
        
        avg_train_loss = total_train_loss / len(train_loader)
        avg_val_loss = total_val_loss / len(val_loader)
        acc = 100 * correct / total
        epoch_time = time.time() - epoch_start_time
        
        print(f"📊 Epoch [{epoch+1}/{FINETUNE_EPOCHS}] Summary:")
        print(f"   Avg Train Loss: {avg_train_loss:.4f} | Avg Val Loss: {avg_val_loss:.4f}")
        print(f"   Validation Accuracy: {acc:.2f}% | Epoch Duration: {epoch_time:.2f}s")
        
        scheduler.step()
        
        if acc > best_acc:
            print(f"   🚀 New best accuracy! Saving model to {MODEL_OUT}")
            best_acc = acc
            os.makedirs(os.path.dirname(MODEL_OUT), exist_ok=True)
            torch.save(model.state_dict(), MODEL_OUT)
            
    total_training_time = time.time() - start_time
    print(f"\n🎉 Fine-tuning finished in {total_training_time:.2f} seconds.")
    print(f"🏆 Best Validation Accuracy: {best_acc:.2f}%")

    print(f"\n📦 Exporting best model to ONNX format...")
    model.load_state_dict(torch.load(MODEL_OUT))
    model.eval()
    
    dummy_input = torch.randn(1, 3, 224, 224).to(device)
    torch.onnx.export(model, dummy_input, ONNX_OUT, input_names=["input"], output_names=["output"], dynamic_axes={"input": {0: "batch_size"}, "output": {0: "batch_size"}}, opset_version=11)
    print(f"✅ ONNX model exported at {ONNX_OUT}")


if __name__ == '__main__':
    train_from_best_model()