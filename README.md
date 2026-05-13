# Investigating Vanilla Knowledge Distillation on Lightweight CNNs for CIFAR-10

## Project Overview

This project investigates whether vanilla knowledge distillation can improve lightweight CNN models on the CIFAR-10 image classification task.
A ResNet18 is used as the teacher network, while two custom CNN architectures are used as student models.


1. Motivation
2. Benchmark Setup
3. Model Architectures
4. Knowledge Distillation Method
5. Experimental Results
    5.1 Baseline Performance
    5.2 DeepCNN Distillation Experiments
    5.3 LightCNN Distillation Experiments
    5.4 Overall Discussion
6. Future Work
7. References


## 1. Motivation
My interest in knowledge distillation began after studying the original KD paper, *Distilling the Knowledge in a Neural Network* by Hinton et al.

After reproducing a Pytorch knowledge distillation tutorial, I observed that the tutorial teacher model achieved relatively limited accuracy on CIFAR-10. This raised an important question:
> Would a stronger teacher model significantly improve the effectiveness of vanilla KD on lightweight CNNs?

To investigate this, I first attemped to improve the tutorial CNN architecture through architectural modifications, data augmentation, and training refinements inspired by *Bag of Tricks for Image Classification with Convolutional Neural Networks*. These improvements increased the model accuracy from 75.36% to 86.60%.

However, since the performance was still below standard benchmark CNNs, I further studied architectures such as ResNet and MobileNet to better understand modern CNN design principles for efficient image classification.
Considering the computational limitations of my local hardware(GTX 1650 4GB), I selected ResNet18 as the teacher model and trained it to 93.44% accuracy on cifar-10.

This project was then developed to systematically investigate the effectiveness and limitations of vanilla KD on lightweight CNN architectures.


## 2. Benchmark Setup

To ensure fair comparison across different models and distillation settings, all experiments were conducted under a consistent training setup.

### Dataset

- CIFAR-10
- 10 image classes
- 50,000 training images
- 10,000 test images
- Image size: 32×32 RGB

### Training Configuration

| Setting | Value |
|---|---|
| Epochs | 50 |
| Batch Size | 128 |
| Optimizer | AdamW |
| Learning Rate | 0.001 |
| Weight Decay | 1e-4 |
| Scheduler | CosineAnnealingLR |
| Minimum LR | 1e-5 |
| Loss Function | CrossEntropyLoss |
| Label Smoothing | 0.05 |
| Random Seed | 42 |

### Data Augmentation

The following augmentation techniques were applied during training:

- RandomCrop(32, padding=4)
- RandomHorizontalFlip()

### Hardware

All experiments were trained locally using:

- NVIDIA GTX 1650 4GB GPU
- Windows 11
- PyTorch 2.5.1

### Reproducibility

To improve reproducibility, all experiments used fixed random seeds for:

- PyTorch
- CUDA
- NumPy
- Python random module

Additionally:

```python
torch.backends.cudnn.deterministic = True
torch.backends.cudnn.benchmark = False
```


## 3. Model Architectures

Three different CNN architectures were used in this project.

### 3.1 ResNet18 (Teacher Model)

ResNet18 was selected as the teacher model due to its strong image classification performance and relatively manageable computational cost on consumer-grade hardware.

To better fit the CIFAR-10 dataset, the original ImageNet-oriented stem was modified:

- Replaced the initial `7×7 stride=2` convolution with `3×3 stride=1`
- Removed the initial max pooling layer

This teacher model achieved:

- **93.44%** accuracy on CIFAR-10

Parameters:

- **11,173,962**

Role:

- Strong benchmark teacher network for knowledge distillation

---

### 3.2 DeepCNN (Lightweight Student)

DeepCNN is a custom lightweight CNN architecture developed from the original tutorial's teacher model implementation.
(Despite the name "DeepCNN", this model is still considered a lightweight CNN architecture in modern CNN benchmarks. 
The name mainly reflects that it is deeper than the original tutorial implementation.)

The architecture was progressively improved through:

- Additional convolution layers
- Data augmentation
- Cosine learning rate scheduling
- Label smoothing
- AdamW optimization

This model achieved:

- **86.60%** accuracy on CIFAR-10

Parameters:

- **423,498**

Role:

- Main lightweight student model

---

### 3.3 LightCNN (Smaller Lightweight Student)

LightCNN is a smaller CNN architecture with reduced model capacity compared to DeepCNN.

This model was introduced to investigate whether vanilla knowledge distillation becomes more effective under lower-capacity settings.

This model achieved:

- **76.69%** accuracy on CIFAR-10

Parameters:

- **267,738**

Role:

- Smaller lightweight student model for KD experiments


## 4. Knowledge Distillation Method

This project uses vanilla knowledge distillation based on the method proposed in *Distilling the Knowledge in a Neural Network* by Hinton et al.

The student model is trained using two sources of supervision:

1. Ground-truth labels
2. Soft probability distributions produced by the teacher model

The total training loss combines:

- Standard cross-entropy loss
- KL-divergence distillation loss

The loss function is:

```text
Loss =
alpha * CrossEntropy(student_logits, labels)
+
(1 - alpha) * KLDiv(
    softmax(student_logits / T),
    softmax(teacher_logits / T)
)
```

Where:
Parameters:
T-Temperature used to soften the probability distribution
alpha-Balance between ground-truth supervision and teacher supervision


Distillation Settings

Several temperature and alpha settings were tested during the experiments.

Examples:
Temperature (T), Alpha
4, 0.7
4, 0.9
8, 0.3


## 5. Experimental Results

### 5.1 Baseline Performance

| Model | Parameters | Accuracy |
|---|---:|---:|
| LightCNN | 267,738 | 76.69% |
| DeepCNN | 423,498 | 86.60% |
| ResNet18 (Teacher) | 11,173,962 | 93.44% |

The baseline experiments show a substantial performance gap between the lightweight CNN architectures and the ResNet18 teacher model.

DeepCNN achieved significantly higher accuracy than LightCNN while maintaining a relatively small parameter count compared to ResNet18. This suggests that additional convolutional layers and training refinements considerably improved representation capacity under the CIFAR-10 setting.

ResNet18 achieved the highest performance among all evaluated models and was therefore selected as the teacher model for subsequent distillation experiments.

---

### 5.2 DeepCNN Distillation Experiments

#### KD Results

| Teacher | Student | Temperature | Alpha | Accuracy |
|---|---|---:|---:|---:|
| ResNet18 | DeepCNN | 4 | 0.7 | 86.28% |
| ResNet18 | DeepCNN | 8 | 0.3 | 85.91% |
| ResNet18 | DeepCNN | 4 | 0.9 | 86.50% |

Under the current setup, vanilla knowledge distillation did not significantly improve the final performance of DeepCNN.

Higher temperature settings did not improve accuracy and occasionally produced slightly worse results.

---

#### Baseline Training Curves

##### Training Loss

![DeepCNN Loss](experiments/deepcnn_baseline/loss_curve.png)

##### Test Accuracy

![DeepCNN Accuracy](experiments/deepcnn_baseline/accuracy_curve.png)

The baseline training curves show stable optimization behavior throughout the 50 training epochs.

Training loss decreased consistently while test accuracy gradually converged near 86.60%, suggesting that the model approached its performance limit under the current architecture and training configuration.

---

#### Baseline vs Knowledge Distillation

![DeepCNN KD](experiments/deepcnn_kd/baseline_vs_kd.png)

The comparison between baseline training and KD training shows that both models eventually converged to a very similar accuracy range.

However, KD appeared to slightly improve early-stage convergence behavior during training.

These results suggest that vanilla KD may provide limited optimization benefits, but was insufficient for producing meaningful final accuracy improvement on DeepCNN.

---

### 5.3 LightCNN Distillation Experiments

#### KD Results

| Teacher | Student | Temperature | Alpha | Accuracy |
|---|---|---:|---:|---:|
| ResNet18 | LightCNN | 4 | 0.7 | 76.93% |

Vanilla knowledge distillation slightly improved the final performance of LightCNN from 76.69% to 76.93%.

Although the improvement remained limited, the smaller student model appeared slightly more responsive to KD supervision compared to DeepCNN.

---

#### Baseline Training Curves

##### Training Loss

![LightCNN Loss](experiments/lightcnn_baseline/loss_curve.png)

##### Test Accuracy

![LightCNN Accuracy](experiments/lightcnn_baseline/accuracy_curve.png)

Compared to DeepCNN, LightCNN exhibited slower convergence behavior and substantially lower final accuracy, indicating more limited representational capacity.

---

#### Baseline vs Knowledge Distillation

![LightCNN KD](experiments/lightcnn_kd/baseline_vs_kd.png)

The KD comparison curves show that LightCNN received modest benefit from teacher supervision during training.

However, the overall performance gain remained relatively small, suggesting that vanilla logit-based distillation alone may not be sufficient for significantly improving very lightweight CNN architectures.

---

### 5.4 Overall Discussion

The experimental results suggest that vanilla knowledge distillation alone may not be sufficient for substantially improving lightweight CNN architectures under the current setup.

Although ResNet18 achieved significantly higher accuracy than both student models, the transferred knowledge only resulted in marginal performance improvement.

Several possible explanations are considered:

- Lightweight CNNs may have insufficient representational capacity to fully absorb teacher knowledge
- Architectural differences between residual networks and plain CNNs may limit effective knowledge transfer
- Vanilla KD only transfers softened output logits and does not explicitly transfer intermediate feature representations

Additionally, the experiments suggest that student model capacity may influence KD effectiveness.

While LightCNN showed slightly larger relative improvement compared to DeepCNN, the overall gain remained limited in both cases.

These observations indicate that more advanced distillation strategies, such as feature-based distillation or attention transfer, may be required for achieving meaningful improvements on lightweight CNN architectures.


## 6. Future Work

Several directions may be explored in future work:

- Feature-based distillation methods
- Attention transfer techniques
- Distillation using lightweight teacher models
- MobileNet-based student architectures
- Edge-device-oriented inference optimization
- Quantization and deployment experiments


## 7. References

1. Hinton, G., Vinyals, O., & Dean, J.  
   Distilling the Knowledge in a Neural Network (2015)  
   https://arxiv.org/abs/1503.02531

2. He, K., Zhang, X., Ren, S., & Sun, J.  
   Deep Residual Learning for Image Recognition (2015)  
   https://arxiv.org/abs/1512.03385

3. He, T., et al.  
   Bag of Tricks for Image Classification with Convolutional Neural Networks (2018)  
   https://arxiv.org/abs/1812.01187

4. Howard, A. G., et al.  
   MobileNets: Efficient Convolutional Neural Networks for Mobile Vision Applications (2017)  
   https://arxiv.org/abs/1704.04861

5. PyTorch Knowledge Distillation Tutorial  
   https://pytorch.org/tutorials/beginner/knowledge_distillation_tutorial.html