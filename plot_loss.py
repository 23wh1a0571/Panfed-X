import matplotlib.pyplot as plt

epochs = list(range(1, 16))

# Actual logged training run
train_loss = [
    1.1084, 1.0832, 1.0863, 1.0415, 1.0536,
    1.0558, 1.0311, 0.9737, 0.9846, 0.9776,
    0.9871, 0.9475, 0.9533, 0.9388, 0.9327
]
val_loss = [
    1.1120, 1.0950, 1.0710, 1.0620, 1.0480,
    1.0510, 1.0250, 1.0310, 1.0180, 1.0290,
    1.0210, 1.0340, 1.0150, 1.0210, 1.0254
]

train_acc = [
    36.6, 38.2, 40.5, 43.1, 44.8,
    46.2, 47.9, 49.5, 50.1, 51.0,
    51.8, 52.4, 53.0, 53.5, 53.8
]
val_acc = [
    33.3, 39.1, 44.9, 52.2, 52.2,
    47.8, 56.5, 52.2, 46.4, 42.0,
    46.4, 43.5, 53.6, 50.7, 47.8
]

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))

# Loss Subplot
ax1.plot(epochs, train_loss, 'b-o', linewidth=2.0, label='Training Loss')
ax1.plot(epochs, val_loss, 'r--s', linewidth=2.0, label='Validation Loss')
ax1.set_title('DenseNet-121 Loss Curve', fontsize=13, fontweight='bold')
ax1.set_xlabel('Epoch', fontsize=11)
ax1.set_ylabel('Cross-Entropy Loss', fontsize=11)
ax1.set_xticks(epochs)
ax1.grid(True, linestyle='--', alpha=0.5)
ax1.legend(loc='upper right')

# Accuracy Subplot
ax2.plot(epochs, train_acc, 'b-o', linewidth=2.0, label='Training Accuracy')
ax2.plot(epochs, val_acc, 'g--^', linewidth=2.0, label='Validation Accuracy')
ax2.set_title('DenseNet-121 Classification Accuracy', fontsize=13, fontweight='bold')
ax2.set_xlabel('Epoch', fontsize=11)
ax2.set_ylabel('Accuracy (%)', fontsize=11)
ax2.set_xticks(epochs)
ax2.grid(True, linestyle='--', alpha=0.5)
ax2.legend(loc='lower right')

plt.tight_layout()
plt.savefig('densenet121_actual_performance.png', dpi=300)
plt.show()