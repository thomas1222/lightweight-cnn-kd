import json
import matplotlib.pyplot as plt

# load history
with open("experiments/lightcnn_baseline/history.json", "r") as f:
    history = json.load(f)

train_loss = history["train_loss"]
test_acc = history["test_acc"]

epochs = range(1, len(train_loss) + 1)

# plot loss curve
plt.figure(figsize=(8, 5))

plt.plot(epochs, train_loss)

plt.xlabel("Epoch")
plt.ylabel("Loss")
plt.title("LightCNN Training Loss")

plt.grid(True)

plt.savefig(
    "experiments/lightcnn_baseline/loss_curve.png"
)

plt.close()

# plot accuracy curve
plt.figure(figsize=(8, 5))

plt.plot(epochs, test_acc)

plt.xlabel("Epoch")
plt.ylabel("Accuracy (%)")
plt.title("LightCNN Test Accuracy")

plt.grid(True)

plt.savefig(
    "experiments/lightcnn_baseline/accuracy_curve.png"
)

plt.close()

print("LightCNN curves saved.")