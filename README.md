# An Advanced Data Fabric Architecture Leveraging Homomorphic Encryption and Federated Learning

[![Paper](https://img.shields.io/badge/Paper-Information%20Fusion%202024-orange)](https://www.sciencedirect.com/science/article/abs/pii/S1566253523003202)
[![DOI](https://img.shields.io/badge/DOI-10.1016%2Fj.inffus.2023.102004-blue)](https://doi.org/10.1016/j.inffus.2023.102004)
[![arXiv](https://img.shields.io/badge/arXiv-2402.09795-b31b1b)](https://arxiv.org/abs/2402.09795)

Code for our paper published in **Information Fusion, Vol. 102, Article 102004 (2024)**. The work began as an undergraduate thesis at BRAC University.

**Authors:** Sakib Anwar Rieyan, Md. Raisul Kabir News, A B M Muntasir Rahman, Sadia Afrin Khan, Sultan Tasneem Jawad Zaarif, Md. Golam Rabiul Alam, Mohammad Mehedi Hassan, Michele Ianni, Giancarlo Fortino

Healthcare data is valuable for AI but too sensitive to pool in one place. This work proposes a **data fabric architecture** that lets multiple healthcare centres train machine-learning models together **without moving or revealing their raw data**. It works as follows:

- 🔐 Each client encrypts its medical images with **Partially Homomorphic Encryption (Paillier)** before any processing.
- 🤝 Models are trained locally with **federated learning**. Only model updates are shared, and a **FedMax** strategy selects the best local weights for the global model.
- 🗄️ Weights are catalogued by model type and stored in a **data lake**, which makes the design compliant with **HIPAA** and **GDPR**, including the right to be forgotten.

The case study is **pituitary tumor vs. no-tumor classification** from brain MRI. On homomorphically encrypted data, the proposed **Custom CNN reaches 83.31% accuracy and an 83.13% F1-score**, outperforming VGG16, VGG19, ResNet50 and ResNet152.

<p align="center">
  <img src="assets/proposed_architecture.png" width="85%" alt="Proposed data fabric architecture leveraging federated learning and homomorphic encryption"/>
  <br/><em>The proposed data fabric architecture: accessing data → managing the data lifecycle → exposing data.</em>
</p>

---

## Contents

- [What's in this repository](#whats-in-this-repository)
- [Dataset](#dataset)
- [Methodology](#methodology)
  - [Paillier homomorphic encryption](#1-paillier-homomorphic-encryption)
  - [Data fabric architecture](#2-data-fabric-architecture)
  - [Federated learning with FedMax](#3-federated-learning-with-fedmax)
  - [Models](#4-models)
- [Results](#results)
- [How to run](#how-to-run)
- [Notes and limitations](#notes-and-limitations)
- [Citation](#citation)

---

## What's in this repository

This repository contains the **homomorphic image-encryption pipeline** and the **classical machine-learning experiments** on encrypted and unencrypted MRI data.

```
.
├── Paillier.py                              # Paillier cryptosystem: key generation, encrypt/decrypt, homomorphic ops
├── ImageCryptography.py                     # Pixel-wise image encryption/decryption, save/load encrypted images
├── ModularArithmetic.py                     # Extended GCD, LCM, modular inverse, binary exponentiation
├── RabinMiller.py                           # Rabin–Miller primality test & prime generation
├── public_key.txt                           # Public key used to encrypt the dataset
├── HomomorphicEncryptionOfDataset.ipynb     # Encrypts the training set + ML on raw ciphertexts
├── DataPreprocessingAndMLModelRun.ipynb     # ML on preprocessed encrypted data (incl. PCA + Gaussian NB)
├── ModelOnUnencryptedData.ipynb             # Baseline: same ML models on plain (unencrypted) images
├── Brain_Tumor_Dataset/                     # Original MRI images (Training / Testing)
└── encrypted-images/Training/               # Paillier-encrypted training images (*.HE, pickled arrays)
```

| File | What it does |
|---|---|
| `Paillier.py` | Implements the Paillier cryptosystem: `generate_keys`, `Encrypt`, `Decrypt`, plus the homomorphic operations `homomorphic_add`, `homomorphic_add_constant` and `homomorphic_mult_constant`. |
| `ImageCryptography.py` | Encrypts every pixel of an image with the public key (`ImgEncrypt`) and decrypts it back (`ImgDecrypt`). Includes a homomorphic brightness-adjustment demo that works directly on encrypted pixels. |
| `HomomorphicEncryptionOfDataset.ipynb` | Generates a key pair and converts each training image to 124×124 grayscale. Encrypts it pixel-by-pixel, saves it as `encrypted-images/Training/<class>/<name>.HE`, then trains classifiers directly on the ciphertexts. |
| `DataPreprocessingAndMLModelRun.ipynb` | Loads the encrypted images, preprocesses them (resize, Min-Max scaling, optional PCA) and evaluates Logistic Regression, SVM, Random Forest and Gaussian Naive Bayes. |
| `ModelOnUnencryptedData.ipynb` | Runs the same classifiers on the original, unencrypted images for comparison. |

> The federated deep-learning experiments in the paper (VGG16, VGG19, ResNet50, ResNet152, Custom CNN with FedMax) are described below, along with their results, for completeness.

---

## Dataset

The MRI images are a two-class subset of the [Brain Tumor MRI Dataset](https://www.kaggle.com/datasets/masoudnickparvar/brain-tumor-mri-dataset) (Nickparvar, 2021) on Kaggle.

| Split | Pituitary tumor | No tumor | Total |
|---|---|---|---|
| `Training/` (encrypted) | 827 | 395 | 1,222 |
| `Testing/` | 74 | 105 | 179 |

<p align="center">
  <img src="assets/dataset_samples.png" width="85%" alt="Sample MRI images from both classes"/>
</p>

---

## Methodology

### 1. Paillier homomorphic encryption

Homomorphic encryption allows computation on ciphertexts without decrypting them. We use **Paillier**, a *partially* homomorphic scheme. It supports addition of ciphertexts and multiplication by a plaintext constant, which makes it much lighter than fully homomorphic encryption.

<p align="center">
  <img src="assets/homomorphic_encryption.png" width="45%" alt="Overview of homomorphic encryption"/>
</p>

| | Partially HE (PHE) | Somewhat HE (SHE) | Fully HE (FHE) |
|---|---|---|---|
| Supported operations | Addition **or** multiplication | Addition & multiplication (limited) | Arbitrary computation |
| Computational efficiency | High | Moderate | Low |
| Encryption overhead | Low | Moderate | High |
| Implementation | Easy | Moderate | Difficult |

**Paillier in brief** (as implemented in `Paillier.py`):

- **Key generation:** pick primes *p*, *q*. The public key is *n = pq* with *g = n + 1*. The private key is *λ = lcm(p − 1, q − 1)* and *μ = λ⁻¹ mod n*.
- **Encryption:** *c = gᵐ · rⁿ mod n²*, where *r* is random and coprime with *n*.
- **Decryption:** *m = L(c^λ mod n²) · μ mod n*, with *L(x) = (x − 1) / n*.
- **Homomorphic addition:** *E(a) · E(b) mod n² = E(a + b)*.

**Image encryption pipeline:** each MRI image is converted to grayscale and resized to 124 × 124. Every pixel value is then encrypted independently with the public key. The result is a 124 × 124 array of ciphertexts, which flattens to 15,376 features per image.

<p align="center">
  <img src="assets/encryption_pipeline.png" width="75%" alt="Image → NumPy array → homomorphically encrypted array"/>
</p>

### 2. Data fabric architecture

The architecture follows the three layers of a data fabric.

**i) Accessing data.** Each client encrypts its own medical images with PHE. It trains local models (VGG16, VGG19, ResNet50, ResNet152, Custom CNN) on the encrypted data and produces local weight updates. Raw data never leaves the client.

<p align="center"><img src="assets/accessing_data.png" width="75%" alt="Accessing data"/></p>

**ii) Managing the data lifecycle.** The local updates are combined, and **FedMax** selects the most relevant weights as the *master data*. The selected, already-encrypted weights are catalogued by the model they belong to (e.g. all VGG16 updates under "VGG16"). This supports governance and HIPAA/GDPR compliance.

<p align="center"><img src="assets/data_lifecycle.png" width="45%" alt="Data lifecycle management"/></p>

**iii) Exposing data.** The catalogued weights are stored in a **data lake** in their native format. The global federated models are built from the data lake, and clients can compare global weights against their local weights to generate outputs.

<p align="center"><img src="assets/exposing_data.png" width="55%" alt="Exposing data through a data lake"/></p>

### 3. Federated learning with FedMax

Unlike standard FL frameworks that exchange local and global updates in real time, this framework **stores local updates first**. Updates can then be modified, scaled, merged or selected before they go into the global model.

<p align="center">
  <img src="assets/local_federated_learning.png" width="45%" alt="Local federated learning model"/>
  <img src="assets/global_federated_learning.png" width="45%" alt="Global federated learning model"/>
</p>

```
Initialize global model
Split data into shards and distribute among clients
for each communication round:
    Send the global model to each client
    for each client:
        client.model.train(client.data)
    Clients send updates
    Scale updates by the weight-scaling factor
    Aggregate with FedMax  →  global_model.update_weights(max(updates) × scaling_factors)
```

Three aggregation strategies were compared:
- **FedAvg** averages all client models.
- **FedMin** picks the model with the lowest loss.
- **FedMax** picks the model with the highest accuracy.

**FedMax** gave the best accuracy and efficiency, so it was used throughout.

### 4. Models

Four ImageNet-pretrained backbones (**VGG16, VGG19, ResNet50, ResNet152**) and a **Custom CNN** were trained on the encrypted MRI data.

The **Custom CNN** is a VGG-style network that takes a smaller 128 × 128 × 1 input. It is built from stacked Conv2D and DepthwiseConv2D blocks with max-pooling, followed by two 4096-unit dense layers (dropout 0.5 each) and a sigmoid output. It has **about 15M parameters, compared with 138M for VGG16**, which makes it far cheaper to run alongside PHE.

<p align="center"><img src="assets/custom_cnn.png" width="85%" alt="Custom CNN architecture"/></p>

---

## Results

### Federated deep learning on encrypted MRI (global models)

| Model | Accuracy | F1-score | Precision (Pituitary) | Precision (No tumor) | Recall (Pituitary) | Recall (No tumor) |
|---|---|---|---|---|---|---|
| VGG16 | 77.25% | 77.11% | 75.28% | 79.22% | 80.72% | 73.49% |
| VGG19 | 78.58% | 78.31% | 75.82% | 81.33% | 83.13% | 73.49% |
| ResNet50 | 61.51% | 61.45% | 62.38% | 60.67% | 57.83% | 65.06% |
| ResNet152 | 65.09% | 64.46% | 68.18% | 62.00% | 54.22% | 74.70% |
| **Custom CNN** | **83.31%** | **83.13%** | **85.71%** | 80.90% | 79.52% | **86.75%** |

- The **Custom CNN** is the best model on almost every metric, despite having about 9× fewer parameters than VGG16. A lighter architecture suits encrypted inputs better.
- The VGG models clearly beat the deeper ResNets on this task.

<p align="center">
  <img src="assets/custom_cnn_confusion_matrix.png" width="38%" alt="Custom CNN confusion matrix"/>
  <img src="assets/roc_custom_cnn.png" width="38%" alt="Custom CNN ROC curve (AUC 0.83)"/>
  <br/><em>Custom CNN: confusion matrix and ROC curve (AUC = 0.83).</em>
</p>

<p align="center">
  <img src="assets/roc_pretrained_models.png" width="45%" alt="ROC curves of the pretrained models"/>
  <br/><em>Pretrained models: VGG19 (AUC 0.78), VGG16 (0.77), ResNet152 (0.64), ResNet50 (0.61).</em>
</p>

<details>
<summary><b>Confusion matrices and training loss for every model</b></summary>

| Model | Confusion matrix | Training loss |
|---|---|---|
| VGG16 | <img src="assets/vgg16_confusion_matrix.png" width="260"/> | <img src="assets/vgg16_training_loss.png" width="300"/> |
| VGG19 | <img src="assets/vgg19_confusion_matrix.png" width="260"/> | <img src="assets/vgg19_training_loss.png" width="300"/> |
| ResNet50 | <img src="assets/resnet50_confusion_matrix.png" width="260"/> | <img src="assets/resnet50_training_loss.png" width="300"/> |
| ResNet152 | <img src="assets/resnet152_confusion_matrix.png" width="260"/> | <img src="assets/resnet152_training_loss.png" width="300"/> |
| Custom CNN | <img src="assets/custom_cnn_confusion_matrix.png" width="260"/> | <img src="assets/custom_cnn_training_loss.png" width="300"/> |
</details>

### Classical ML: encrypted vs. unencrypted data (notebooks in this repo)

These are the test accuracies saved in the notebook outputs.

| Model | Unencrypted<br/>(`ModelOnUnencryptedData`) | Encrypted, preprocessed<br/>(`DataPreprocessingAndMLModelRun`) | Encrypted, raw ciphertext<br/>(`HomomorphicEncryptionOfDataset`) |
|---|---|---|---|
| Logistic Regression | 96.19% | 64.67% | 51.02% |
| SVM | 95.64% | 64.67% | 66.53% |
| Random Forest | **97.82%** | 64.67% | 66.53% |
| Gaussian Naive Bayes | 91.55% | 64.67% | 66.12% |
| Gaussian NB + PCA (7 components) | – | **70.61%** | – |
| Decision Tree | – | – | 57.55% |
| k-NN | – | – | 64.49% |

<p align="center">
  <img src="assets/ml_unencrypted_accuracy.png" width="40%" alt="Accuracy on unencrypted data"/>
  <img src="assets/ml_encrypted_accuracy.png" width="40%" alt="Accuracy on encrypted data"/>
</p>

Simple classifiers do very well on plain images, at up to about 98%. Their accuracy drops sharply on Paillier ciphertexts, because encryption randomises the pixel values. This gap is what motivates the deep-learning and federated approach above.

### Comparison with related architectures

| Architecture | Technology | Access level | HIPAA | GDPR | Privacy-preserving | Performance evaluated |
|---|---|---|---|---|---|---|
| PREHEALTH | Hyperledger Fabric | Private | Not mentioned | ✅ | ✅ | ✅ |
| OmniPHR | Peer-to-peer | Private | ❌ | ❌ | ❌ | ✅ |
| MeDShare | Agnostic | Open | ❌ | ❌ | ❌ | ✅ |
| Access-control-based EHR | AC scheme | Private | ❌ | ❌ | ✅ | ✅ |
| **This work** | **Data fabric** | **Private** | ✅ | ✅ | ✅ | ✅ |

---

## How to run

```bash
git clone https://github.com/muntasirrb/Data-Fabric-Architecture.git
cd Data-Fabric-Architecture
pip install numpy pandas opencv-python pillow scikit-learn matplotlib jupyter
```

1. **Encrypt the dataset:** open `HomomorphicEncryptionOfDataset.ipynb`. It generates a Paillier key pair, writes `public_key.txt` and saves encrypted images to `encrypted-images/Training/`. Pixel-wise encryption is slow, so expect this step to take a while. The repo already includes the encrypted training set.
2. **Train on encrypted data:** run `DataPreprocessingAndMLModelRun.ipynb`.
3. **Unencrypted baseline:** run `ModelOnUnencryptedData.ipynb`.

> ⚠️ The notebooks contain absolute Windows paths (`C:\Users\Administrator\...`). Change them to point at your local `Brain_Tumor_Dataset/` and `encrypted-images/` folders before running.

**Quick example: encrypting, editing and decrypting an image**

```python
import numpy as np, cv2
import Paillier, ImageCryptography

pub, priv = Paillier.generate_keys(bitlen=16)            # demo-sized key
img = cv2.imread("Brain_Tumor_Dataset/Testing/no_tumor/image(1).jpg", 0)
img = cv2.resize(img, (124, 124))

enc = ImageCryptography.ImgEncrypt(pub, img)                         # encrypt every pixel
enc = ImageCryptography.homomorphicBrightness(pub, enc, 40)          # brighten while encrypted
out = ImageCryptography.ImgDecrypt(pub, priv, enc)                   # PIL image, +40 brightness
```

---

## Notes and limitations

- **Demo key size.** The dataset was encrypted with 16-bit primes (`bitlen=16`), which keeps per-pixel encryption fast enough for experiments. This is for research only: real deployments need much larger keys (a modulus of ≥2048 bits).
- **Encrypted test set.** Only `Training/` is encrypted in this repo. The notebooks build their test sets by splitting the encrypted training images.
- **PHE vs. FHE.** Fully homomorphic encryption would allow richer computation on encrypted data, but it would greatly increase image size and storage needs.
- **Homogeneous models.** The same model architecture is used for local and global training. Heterogeneous federated learning is left for future work.

---

## Citation

If you find this work useful, please cite:

```bibtex
@article{rieyan2024datafabric,
  title   = {An advanced data fabric architecture leveraging homomorphic encryption and federated learning},
  author  = {Rieyan, Sakib Anwar and News, Md. Raisul Kabir and Rahman, A. B. M. Muntasir and
             Khan, Sadia Afrin and Zaarif, Sultan Tasneem Jawad and Alam, Md. Golam Rabiul and
             Hassan, Mohammad Mehedi and Ianni, Michele and Fortino, Giancarlo},
  journal = {Information Fusion},
  volume  = {102},
  pages   = {102004},
  year    = {2024},
  doi     = {10.1016/j.inffus.2023.102004}
}
```

Preprint: [arXiv:2402.09795](https://arxiv.org/abs/2402.09795)
Undergraduate thesis: [BRAC University Institutional Repository](https://dspace.bracu.ac.bd/xmlui/handle/10361/20203)

## Acknowledgement

This work was supported by King Saud University, Riyadh, Saudi Arabia, through the Researchers Supporting Project (RSP2023R18). It was also supported by the PNRR project FAIR – Future AI Research (PE00000013), Spoke 9 – Green-aware AI, under the NRRP MUR program funded by NextGenerationEU.
