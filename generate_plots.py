import matplotlib
matplotlib.use('Agg') # Use headless backend to prevent OpenBLAS thread/memory allocation errors
import matplotlib.pyplot as plt

epochs = list(range(1, 11))
train_loss = [0.6772, 0.0558, 0.0465, 0.0225, 0.0157, 0.0310, 0.0343, 0.0296, 0.0373, 0.0158]
train_acc = [0.700, 0.993, 0.967, 0.987, 0.993, 0.987, 0.987, 1.000, 0.980, 0.993]
val_acc = [1.000, 0.978, 0.978, 1.000, 1.000, 1.000, 0.978, 1.000, 1.000, 0.978]

plt.figure(figsize=(12, 5))

# Plot Loss
plt.subplot(1, 2, 1)
plt.plot(epochs, train_loss, marker='o', color='crimson', label='Train Loss', linewidth=2)
plt.xlabel('Epoch')
plt.ylabel('Loss')
plt.title('Training Loss over Epochs')
plt.grid(True, linestyle='--', alpha=0.6)
plt.legend()

# Plot Accuracy
plt.subplot(1, 2, 2)
plt.plot(epochs, [x*100 for x in train_acc], marker='o', color='teal', label='Train Acc', linewidth=2)
plt.plot(epochs, [x*100 for x in val_acc], marker='s', color='darkorange', label='Val Acc', linewidth=2)
plt.xlabel('Epoch')
plt.ylabel('Accuracy (%)')
plt.title('Training & Validation Accuracy')
plt.grid(True, linestyle='--', alpha=0.6)
plt.legend()

plt.tight_layout()
plt.savefig('Task 4/training_performance.png', dpi=300)
plt.close()
print("Saved performance plot to 'Task 4/training_performance.png'")
