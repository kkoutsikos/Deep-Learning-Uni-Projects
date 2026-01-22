# Deep Learning Course Projects

This repository contains two extensive deep learning projects focusing on **Computer Vision (WideResNet & Robustness)** and **Natural Language Processing (Transfer Learning & Common Sense Reasoning)**. Both projects utilize **PyTorch** and the **Hugging Face** ecosystem.

## Table of Contents
1. [Project 1: Wide ResNet, Dropout & Mixup on CIFAR-10](#project-1-wide-resnet-dropout--mixup-on-cifar-10)
2. [Project 2: Transformers - Sentiment Analysis & Winogrande](#project-2-transformers---sentiment-analysis--winogrande)
    - [Part A: Sentiment Analysis (Yelp)](#part-a-fine-tuning-roberta-for-sentiment-analysis)
    - [Part B: Winogrande Schema Challenge](#part-b-winogrande-schema-challenge--model-comparison)
3. [Requirements & Setup](#requirements--setup)

---

## Project 1: Wide ResNet, Dropout & Mixup on CIFAR-10
**File:** `DeepLearning1.ipynb`

### Overview
Implementation and evaluation of **Wide Residual Networks (WideResNet)** on the **CIFAR-10** dataset. The project explores architecture search, regularization, and data augmentation to improve robustness against distribution shifts (CIFAR-C).

### Key Results
* **Architecture:** **WRN-28-10** proved to be the most stable configuration compared to WRN-40-4 and WRN-16-8.
* **Regularization:** **Dropout (0.3)** improved convergence speed and reduced overfitting risks.
* **Robustness:** **Mixup Data Augmentation** was implemented to create virtual training examples. Models trained with Mixup showed realistic confidence distributions (avoiding overconfidence on incorrect predictions) and better generalization on corrupted data.

---

## Project 2: Transformers - Sentiment Analysis & Winogrande
**File:** `DeepLearning2.ipynb`

This project is divided into two distinct parts exploring different capabilities of Transformer architectures.

### Part A: Fine-Tuning RoBERTa for Sentiment Analysis

#### Overview
Fine-tuning a pre-trained **RoBERTa** (`roberta-base`) model on the **Yelp Polarity** dataset for binary sentiment classification.

#### Methodology
* **Grid Search:** Optimized hyperparameters (Learning Rate, Batch Size, Weight Decay) using the Hugging Face `Trainer`.
* **Best Configuration:** Achieved **~92.3% Accuracy** with `Learning Rate: 5e-5` and `Batch Size: 32`.
* **Findings:** Larger batch sizes (64) degraded performance significantly when paired with low learning rates, emphasizing the need to scale LR with batch size.

### Part B: Winogrande Schema Challenge & Model Comparison

#### Overview
Evaluation of multiple Transformer architectures on the **Winogrande** dataset, a benchmark for Common Sense Reasoning requiring the model to fill in a blank based on context.

#### Approaches & Results
Three categories of models were tested to analyze their suitability for fill-mask tasks:

**1. Autoregressive Models (Falcon, GPT-Neo)**
* **Mechanism:** Predict the next token sequentially, focusing only on the context preceding the blank.
* **Performance:** Moderate accuracy (**50-51%**).
* **Conclusion:** While excellent for text generation, these models struggle with specific fill-mask tasks due to the lack of bidirectional context and focus on the target token. Falcon-1B slightly outperformed GPT-Neo-2.7B due to architectural optimizations.

**2. Zero-Shot Classification (BART-large-MNLI)**
* **Mechanism:** Uses Natural Language Inference (NLI) to determine which candidate word logically follows the premise.
* **Performance:** Good accuracy (**53%**) without any fine-tuning.
* **Conclusion:** A flexible approach, but performance is highly sensitive to the prompt template used (e.g., "The correct word is '{}'.").

**3. Masked Language Models (RoBERTa, BERT, DistilBERT)**
* **Mechanism:** Replace the target word with `[MASK]` and predict it using bidirectional context.
* **Performance:** Best overall performance.
    * **RoBERTa-base (55%):** Achieved the highest accuracy due to dynamic masking and larger training corpus.
    * **BERT/DistilBERT (52%):** BERT lagged slightly due to static masking. DistilBERT offered an excellent speed/accuracy balance.

#### Summary & Recommendations
* **For Maximum Accuracy:** Use **RoBERTa** (or similar MLMs) as they are natively optimized for fill-mask tasks.
* **For Prototyping/Speed:** Use **DistilBERT** or **Zero-Shot (BART)** if no training data is available.
* **Key Insight:** The choice of architecture depends on the trade-off between accuracy and resources. Masked Language Models remain the optimal solution for tasks requiring deep bidirectional context understanding.

---

## Requirements & Setup

The code requires **Python 3.10+** and the following libraries.

### Installation
```bash
pip install torch torchvision torchaudio
pip install transformers datasets evaluate sentence-transformers
pip install scikit-learn pandas matplotlib seaborn
