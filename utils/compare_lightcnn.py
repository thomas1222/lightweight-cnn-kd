import json
import matplotlib.pyplot as plt

# load baseline history
with open("experiments/lightcnn_baseline/history.json", "r") as f:
    baseline_history = json.load(f)

# load KD history
with open("experiments/lightcnn_kd/history.json", "r") as f:
    kd_history = json.load(f)

baseline_acc = baseline_history["test_acc"]
kd_acc = kd_history["test_acc"]

epochs = range(1, len(baseline_acc) + 1)

# plot comparison
plt.figure(figsize=(8, 5))

plt.plot(epochs, baseline_acc, label="Baseline")
plt.plot(epochs, kd_acc, label="Knowledge Distillation")

plt.xlabel("Epoch")
plt.ylabel("Accuracy (%)")
plt.title("LightCNN: Baseline vs KD")

plt.legend()
plt.grid(True)

plt.savefig(
    "experiments/lightcnn_kd/baseline_vs_kd.png"
)

plt.close()

print("LightCNN comparison curve saved.")