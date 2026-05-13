import json
import matplotlib.pyplot as plt

with open("experiments/deepcnn_baseline/history.json", "r") as f:
    baseline_history = json.load(f)

with open("experiments/deepcnn_kd/history.json", "r") as f:
    kd_history = json.load(f)


baseline_acc = baseline_history['test_acc']
kd_acc = kd_history["test_acc"]

epochs = range(1, len(baseline_acc) + 1)


plt.figure(figsize=(8, 5))

plt.plot(epochs, baseline_acc, label="Baseline")
plt.plot(epochs, kd_acc, label="Knowledge Distillation")

plt.xlabel("Epoch")
plt.ylabel("Accuracy (%)")
plt.title("DeepCNN: Baseline vs KD")

plt.legend()
plt.grid(True)

plt.savefig("experiments/deepcnn_kd/baseline_vs_kd.png")

plt.close()

print("Comparison curve saved.")