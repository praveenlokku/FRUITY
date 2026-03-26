
# In[ ]:


import torch
import torch.nn as nn
from torch.utils.data import DataLoader, random_split
from torchvision import datasets, transforms, models
import torch.optim as optim
from tqdm import tqdm
import numpy as np
import matplotlib.pyplot as plt
import cv2
import os
import timm


# In[14]:


device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("✅ Device:", device)


# In[15]:


dataset_dir = "ds2"


# In[16]:


transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.RandomHorizontalFlip(),
    transforms.RandomRotation(10),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406],
                         [0.229, 0.224, 0.225])
])


# In[17]:


full_dataset = datasets.ImageFolder(dataset_dir, transform=transform)
class_names = full_dataset.classes
print("Classes:", class_names)


# In[18]:


train_size = int(0.8 * len(full_dataset))
val_size = len(full_dataset) - train_size
train_dataset, val_dataset = random_split(full_dataset, [train_size, val_size])


# In[19]:


train_loader = DataLoader(train_dataset, batch_size=32, shuffle=True)
val_loader = DataLoader(val_dataset, batch_size=32, shuffle=False)


# In[20]:


model = timm.create_model('efficientnet_b0', pretrained=True, num_classes=len(class_names))
model = model.to(device)


# In[21]:


criterion = nn.CrossEntropyLoss()
optimizer = optim.Adam(model.parameters(), lr=1e-4)


# In[ ]:


epochs = 10
train_losses, val_losses, val_accuracies = [], [], []


# In[12]:


for epoch in range(epochs):
    model.train()
    running_loss = 0.0

    for images, labels in tqdm(train_loader, desc=f"Epoch {epoch+1}/{epochs}"):
        images, labels = images.to(device), labels.to(device)
        optimizer.zero_grad()
        outputs = model(images)
        loss = criterion(outputs, labels)
        loss.backward()
        optimizer.step()
        running_loss += loss.item()

    # Validation
    model.eval()
    val_loss = 0.0
    correct = 0
    total = 0

    with torch.no_grad():
        for images, labels in val_loader:
            images, labels = images.to(device), labels.to(device)
            outputs = model(images)
            loss = criterion(outputs, labels)
            val_loss += loss.item()
            _, preds = torch.max(outputs, 1)
            correct += (preds == labels).sum().item()
            total += labels.size(0)

    train_losses.append(running_loss / len(train_loader))
    val_losses.append(val_loss / len(val_loader))
    val_accuracies.append(100 * correct / total)

    print(f"Epoch [{epoch+1}/{epochs}] | Train Loss: {train_losses[-1]:.4f} | Val Loss: {val_losses[-1]:.4f} | Val Acc: {val_accuracies[-1]:.2f}%")


# In[23]:


plt.figure(figsize=(10,4))
plt.subplot(1,2,1)
plt.plot(train_losses, label='Train Loss')
plt.plot(val_losses, label='Val Loss')
plt.legend()
plt.title('Loss Curve')

plt.subplot(1,2,2)
plt.plot(val_accuracies, label='Val Accuracy', color='green')
plt.legend()
plt.title('Accuracy Curve')
plt.show()


# In[24]:


torch.save(model.state_dict(), "fruit_quality_model_torch.pth")
print("✅ Model saved as fruit_quality_model_torch.pth")


# In[48]:


from torch.nn import functional as F
from PIL import Image


# In[49]:


def generate_gradcam(model, img_path, target_layer='conv_head', size=(224, 224)):
    model.eval()

    # Load and preprocess image
    img = cv2.imread(img_path)
    img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    img_resized = cv2.resize(img_rgb, size)
    pil_image = Image.fromarray(img_resized)        # Convert NumPy → PIL
    input_tensor = transform(pil_image).unsqueeze(0).to(device)

    # Hook to get gradients
    gradients = []
    activations = []

    def backward_hook(module, grad_in, grad_out):
        gradients.append(grad_out[0])

    def forward_hook(module, input, output):
        activations.append(output)

    # Register hooks on last conv layer
    layer = dict([*model.named_modules()])[target_layer]
    layer.register_forward_hook(forward_hook)
    layer.register_backward_hook(backward_hook)

    # Forward + backward pass
    output = model(input_tensor)
    pred_class = output.argmax(dim=1).item()
    pred_label = class_names[pred_class]
    print(f"Predicted Quality: {pred_label}")

    model.zero_grad()
    class_score = output[0, pred_class]
    class_score.backward()

    # Compute Grad-CAM
    grads = gradients[0].cpu().data.numpy()[0]
    acts = activations[0].cpu().data.numpy()[0]
    weights = np.mean(grads, axis=(1, 2))
    cam = np.zeros(acts.shape[1:], dtype=np.float32)

    for i, w in enumerate(weights):
        cam += w * acts[i, :, :]

    cam = np.maximum(cam, 0)
    cam = cv2.resize(cam, (img.shape[1], img.shape[0]))
    cam = cam - np.min(cam)
    cam = cam / np.max(cam)

    # Overlay heatmap
    heatmap = cv2.applyColorMap(np.uint8(255 * cam), cv2.COLORMAP_JET)
    overlay = cv2.addWeighted(img, 0.6, heatmap, 0.4, 0)

    plt.figure(figsize=(6,6))
    plt.imshow(cv2.cvtColor(overlay, cv2.COLOR_BGR2RGB))
    plt.title(f"Predicted: {pred_label}")
    plt.axis("off")
    plt.show()




test_image_path = input("Enter path: ") 
generate_gradcam(model, test_image_path)





