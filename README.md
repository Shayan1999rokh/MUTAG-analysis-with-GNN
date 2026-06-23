# Analysing MUTAG with Graph Neural Networks

This repository presents an end-to-end graph classification pipeline on the **MUTAG** dataset using **PyTorch Geometric (PyG)**. The project covers dataset exploration, graph visualization, model construction, training, hyperparameter selection, and performance analysis.

The implementation is organized as a compact yet complete workflow for molecular graph classification and serves as a practical example of applying modern Graph Neural Networks (GNNs) to small-scale graph datasets.

---

## Overview

**MUTAG** is a benchmark dataset consisting of 188 molecular graphs. Each graph represents a nitroaromatic compound where:

* Nodes correspond to atoms.
* Edges correspond to chemical bonds.
* Node features encode atom types.
* The target is a binary graph-level label indicating whether the compound is mutagenic or not.

The objective of this project is to learn graph representations that enable accurate classification of molecular structures.

---

## Repository Contents

The notebook includes the following stages:

* Environment setup and dependency installation
* Introduction to graph representation in PyG
* Construction and visualization of toy graphs
* Loading and inspecting the MUTAG dataset
* Graph visualization utilities
* Train/test split and mini-batch processing
* Transformer-based GNN architecture
* Forward and backward pass verification
* Learning rate exploration
* Model training and checkpointing
* Loss and accuracy visualization
* Analysis of overfitting behavior

---

## Dataset

The experiments are conducted on the **MUTAG** dataset available through PyTorch Geometric's `TUDataset` interface.

| Property                |            Value |
| ----------------------- | ---------------: |
| Number of graphs        |              188 |
| Classification type     |           Binary |
| Node features           |                7 |
| Average nodes per graph |              ~18 |
| Domain                  | Molecular graphs |

Because MUTAG is relatively small, the model can quickly fit the training data, making it a suitable benchmark for studying representation learning and generalization in graph neural networks.

---

## Model Architecture

The core model is based on **TransformerConv**, a graph convolution operator that incorporates attention mechanisms to aggregate information from neighboring nodes.

The architecture follows the pipeline:

```text
Input Graph
      ↓
TransformerConv
      ↓
ReLU
      ↓
TransformerConv
      ↓
ReLU
      ↓
Global Mean Pooling
      ↓
Linear Layer
      ↓
Softmax
      ↓
Graph Classification
```

### TransformerConv

Unlike conventional graph convolution layers that aggregate neighboring features uniformly, `TransformerConv` learns attention weights over local neighborhoods. For each node, neighboring representations are weighted according to their relevance before aggregation.

This allows the model to capture:

* Heterogeneous importance of neighboring nodes
* Richer local structural information
* More expressive graph representations

The attention mechanism is conceptually similar to transformers used in natural language processing, but adapted to graph-structured data.

---

## Graph-Level Representation

Since the task is **graph classification**, node embeddings produced by the convolution layers must be transformed into a single graph embedding.

This is achieved using **Global Mean Pooling**, which computes:

* The mean of all node embeddings within a graph
* A fixed-size representation regardless of graph size

The resulting graph-level embedding is then passed through a fully connected layer to produce the final prediction.

---

## Training Procedure

The training pipeline consists of:

1. Forward propagation through the GNN
2. Graph-level pooling
3. Cross-entropy loss computation
4. Backpropagation
5. Parameter updates using gradient-based optimization

Several learning rates are explored experimentally before selecting the final configuration.

The model is trained for **150 epochs**, while monitoring:

* Training loss
* Validation loss
* Training accuracy
* Validation accuracy

The best-performing checkpoint is saved during training.

---

## Results and Observations

The model achieves strong performance on the training set and demonstrates the ability of attention-based GNNs to learn meaningful representations from molecular graphs.

However, due to the small size of MUTAG (188 graphs), the experiments also exhibit signs of **overfitting**:

* Training accuracy continues to improve.
* Validation performance saturates earlier.
* The gap between training and validation metrics increases over time.

This behavior is expected for small graph datasets and highlights the importance of careful model selection and regularization.

---

## Dependencies

* Python
* PyTorch
* PyTorch Geometric
* NetworkX
* TorchMetrics
* Matplotlib
* NumPy

---

## Running the Notebook

Clone the repository and open the notebook:

```bash
git clone <repository-url>
cd <repository>
jupyter notebook
```

Alternatively, the notebook can be executed directly in **Google Colab** after installing the required dependencies.

---

## Future Directions

Possible extensions of this work include:

* Comparison with GCN, GAT, and GraphSAGE architectures
* Cross-validation instead of a fixed train/test split
* Hyperparameter optimization
* Incorporating edge features
* Applying the framework to larger molecular datasets such as PROTEINS, NCI1, or ENZYMES

---

## ReadMe is generated by GPT. Check the important info
