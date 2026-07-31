import os
import numpy as np
import cv2
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
from PIL import Image
import sys

# 1. Custom Image Transformation (Manual replacement for torchvision transforms)
def transform_image(pil_img):
    # Resize to 64x64
    pil_img = pil_img.resize((64, 64))
    # Convert to numpy array and scale to [0.0, 1.0]
    img_np = np.array(pil_img, dtype=np.float32) / 255.0
    
    # ImageNet Mean & Std normalization
    mean = np.array([0.485, 0.456, 0.406], dtype=np.float32)
    std = np.array([0.229, 0.224, 0.225], dtype=np.float32)
    img_np = (img_np - mean) / std
    
    # Transpose dimensions from HWC (64, 64, 3) to CHW (3, 64, 64)
    img_tensor = img_np.transpose((2, 0, 1))
    
    # Return as PyTorch Float Tensor
    return torch.from_numpy(img_tensor).float()

# 2. Synthetic Data Generation Utility
def generate_synthetic_gestures():
    base_dir = 'Task 4'
    train_dir = os.path.join(base_dir, 'Train')
    test_dir = os.path.join(base_dir, 'Test')
    
    if os.path.exists(train_dir) and os.path.exists(test_dir):
        print("Dataset folders already exist. Skipping synthetic data generation.")
        return
        
    print("Generating synthetic hand gesture dataset (fist, palm, thumbs_up)...")
    gestures = ['fist', 'palm', 'thumbs_up']
    
    for split, path in [('Train', train_dir), ('Test', test_dir)]:
        num_samples = 50 if split == 'Train' else 15
        for idx, gesture in enumerate(gestures):
            g_path = os.path.join(path, gesture)
            os.makedirs(g_path, exist_ok=True)
            
            for s in range(num_samples):
                # Create a blank black image
                img = np.zeros((64, 64, 3), dtype=np.uint8)
                
                # Draw distinctive shapes representing the gestures
                if gesture == 'fist':
                    center = (32 + np.random.randint(-4, 5), 32 + np.random.randint(-4, 5))
                    radius = 18 + np.random.randint(-2, 3)
                    cv2.circle(img, center, radius, (255, 255, 255), -1)
                elif gesture == 'palm':
                    center = (32 + np.random.randint(-4, 5), 38 + np.random.randint(-3, 3))
                    radius = 12 + np.random.randint(-2, 3)
                    cv2.circle(img, center, radius, (255, 255, 255), -1)
                    # Radiating fingers
                    cv2.line(img, center, (12, 12), (255, 255, 255), 4) # pinky
                    cv2.line(img, center, (22, 6), (255, 255, 255), 4)  # ring
                    cv2.line(img, center, (32, 4), (255, 255, 255), 4)  # middle
                    cv2.line(img, center, (42, 6), (255, 255, 255), 4)  # index
                    cv2.line(img, center, (52, 22), (255, 255, 255), 4) # thumb
                elif gesture == 'thumbs_up':
                    center = (32 + np.random.randint(-3, 4), 38 + np.random.randint(-3, 4))
                    radius = 12
                    cv2.circle(img, center, radius, (255, 255, 255), -1)
                    # Vertical thumb finger pointing up
                    cv2.line(
                        img, 
                        (22 + np.random.randint(-2, 3), 38), 
                        (22 + np.random.randint(-2, 3), 10), 
                        (255, 255, 255), 
                        5
                    )
                
                # Add random noise and brightness variations
                noise = np.random.normal(0, 10, img.shape).astype(np.int16)
                img = np.clip(img.astype(np.int16) + noise, 0, 255).astype(np.uint8)
                
                # Save the image
                img_name = f"{gesture}_{s}.png"
                cv2.imwrite(os.path.join(g_path, img_name), img)
                
    print("Synthetic dataset generated successfully!")

# 3. Custom PyTorch Dataset Loader
class GestureDataset(Dataset):
    def __init__(self, directory):
        self.directory = directory
        self.images = []
        self.labels = []
        self.class_names = sorted(os.listdir(directory))
        self.class_to_idx = {name: idx for idx, name in enumerate(self.class_names)}
        
        for class_name in self.class_names:
            class_dir = os.path.join(directory, class_name)
            if not os.path.isdir(class_dir):
                continue
            for img_name in os.listdir(class_dir):
                img_path = os.path.join(class_dir, img_name)
                self.images.append(img_path)
                self.labels.append(self.class_to_idx[class_name])
                
    def __len__(self):
        return len(self.images)
        
    def __getitem__(self, idx):
        img_path = self.images[idx]
        image = Image.open(img_path).convert('RGB')
        label = self.labels[idx]
        
        image_tensor = transform_image(image)
        return image_tensor, label

# 4. PyTorch Convolutional Neural Network (CNN) Model
class GestureCNN(nn.Module):
    def __init__(self, num_classes):
        super(GestureCNN, self).__init__()
        self.features = nn.Sequential(
            nn.Conv2d(3, 16, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2, 2), # Output: 16 x 32 x 32
            
            nn.Conv2d(16, 32, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2, 2), # Output: 32 x 16 x 16
        )
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(32 * 16 * 16, 64),
            nn.ReLU(),
            nn.Dropout(0.5),
            nn.Linear(64, num_classes)
        )
        
    def forward(self, x):
        x = self.features(x)
        x = self.classifier(x)
        return x

# 5. Model Training Pipeline
def train_model():
    train_dataset = GestureDataset('Task 4/Train')
    test_dataset = GestureDataset('Task 4/Test')
    
    train_loader = DataLoader(train_dataset, batch_size=8, shuffle=True)
    test_loader = DataLoader(test_dataset, batch_size=8, shuffle=False)
    
    model = GestureCNN(len(train_dataset.class_names))
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=0.001)
    
    epochs = 10
    print("\nTraining PyTorch CNN Model...")
    for epoch in range(epochs):
        model.train()
        running_loss = 0.0
        correct = 0
        total = 0
        
        for images, labels in train_loader:
            optimizer.zero_grad()
            outputs = model(images)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()
            
            running_loss += loss.item() * images.size(0)
            _, predicted = outputs.max(1)
            total += labels.size(0)
            correct += predicted.eq(labels).sum().item()
            
        epoch_loss = running_loss / len(train_dataset)
        epoch_acc = correct / total
        
        # Test evaluation
        model.eval()
        val_correct = 0
        val_total = 0
        with torch.no_grad():
            for val_images, val_labels in test_loader:
                val_outputs = model(val_images)
                _, val_predicted = val_outputs.max(1)
                val_total += val_labels.size(0)
                val_correct += val_predicted.eq(val_labels).sum().item()
        val_acc = val_correct / val_total if val_total > 0 else 0.0
        
        print(f"Epoch {epoch+1}/{epochs} - Loss: {epoch_loss:.4f} - Train Acc: {epoch_acc*100:.1f}% - Val Acc: {val_acc*100:.1f}%")
        
    torch.save(model.state_dict(), 'Task 4/gesture_model.pth')
    print("Saved trained PyTorch model weights to: Task 4/gesture_model.pth")
    return model, train_dataset.class_names

# 6. Real-Time Webcam Inference Demo
def run_webcam_demo(model, class_labels):
    model.eval()
    
    print("\nInitializing Video Capture (Webcam)...")
    cap = cv2.VideoCapture(0)
    
    if not cap.isOpened():
        print("\nWarning: Could not open video device / webcam. Skipping real-time demo.")
        print("Task 4 completed successfully (Synthetic Data generated & PyTorch CNN trained).")
        return
        
    print("\nWebcam successfully opened! Press 'q' inside the camera window to exit.")
    
    while True:
        ret, frame = cap.read()
        if not ret:
            print("Failed to grab frame.")
            break
            
        # Convert BGR (OpenCV) frame to RGB and Pillow Image
        frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        pil_img = Image.fromarray(frame_rgb)
        
        input_tensor = transform_image(pil_img).unsqueeze(0)
        
        with torch.no_grad():
            outputs = model(input_tensor)
            probabilities = torch.softmax(outputs, dim=1)
            confidence, class_idx = probabilities.max(1)
            gesture = class_labels[class_idx.item()]
            conf_val = confidence.item()
            
        # Draw the prediction labels on the live frame
        label_text = f"Gesture: {gesture} ({conf_val*100:.1f}%)"
        cv2.putText(frame, label_text, (20, 50), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
        cv2.imshow('Hand Gesture Recognition (PyTorch CNN)', frame)
        
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break
            
    cap.release()
    cv2.destroyAllWindows()
    print("Webcam session closed.")

if __name__ == '__main__':
    generate_synthetic_gestures()
    trained_model, labels = train_model()
    
    # Check if --webcam flag is passed
    if '--webcam' in sys.argv:
        run_webcam_demo(trained_model, labels)
    else:
        print("\nModel trained successfully. Saved to: Task 4/gesture_model.pth")
        print("To run the live webcam gesture recognition demo, run: python task4.py --webcam")
        
        # Run a self-test validation prediction
        test_dir = 'Task 4/Test'
        test_classes = sorted(os.listdir(test_dir))
        if test_classes:
            sample_class = test_classes[0]
            class_path = os.path.join(test_dir, sample_class)
            sample_imgs = os.listdir(class_path)
            if sample_imgs:
                sample_img_path = os.path.join(class_path, sample_imgs[0])
                img = Image.open(sample_img_path).convert('RGB')
                tensor = transform_image(img).unsqueeze(0)
                trained_model.eval()
                with torch.no_grad():
                    out = trained_model(tensor)
                    pred_idx = torch.argmax(out, dim=1).item()
                print(f"Self-Test Prediction on '{sample_img_path}' (True Class: {sample_class}): Predicted: {labels[pred_idx]}")
