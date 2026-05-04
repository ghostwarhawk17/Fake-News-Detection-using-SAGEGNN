# GNN-Based Fake News Detection — Complete Project Explanation

## 1. Problem Statement

This project tackles **fake news detection on social media** using **Graph Neural Networks (GNNs)**. Rather than analyzing news text alone, it models the **social propagation pattern** of news — who retweeted it, how it spread — as a graph, and classifies the graph as **REAL (0)** or **FAKE (1)**.

The core insight: **fake news spreads differently than real news**. The structure of the retweet network carries discriminative signal.

---

## 2. The UPFD Framework

The project implements the **User Preference-aware Fake News Detection (UPFD)** framework from [SIGIR 2021](https://arxiv.org/pdf/2104.12259.pdf).

![UPFD Framework Overview](C:\Users\aveng\.gemini\antigravity\brain\c3f89ee7-61f4-4c06-a4d4-599971674f17\overview.png)

**Key idea**: Each news article is represented as a **graph**, and the detection problem becomes a **graph classification** task (binary: fake vs. real).

---



### Dataset Statistics

| Property | Politifact | Gossipcop |
|---|---|---|
| **Total Graphs** | 314 | 5,464 |
| **Fake News** | 157 (50%) | 2,732 (50%) |
| **Real News** | 157 (50%) | 2,732 (50%) |
| **Total Nodes** | 41,054 | 314,262 |
| **Total Edges** | 40,740 | 308,798 |
| **Avg. Nodes/Graph** | 131 | 58 |

- **Politifact**: Political news fact-checked by PolitiFact.com — smaller but higher quality
- **Gossipcop**: Celebrity/entertainment gossip rated by GossipCop.com — much larger

### Data Split
- **Training**: 20%
- **Validation**: 10%
- **Test**: 70%

### Raw Data Files (per dataset)

Located in `data/{dataset_name}/`:

| File | Description |
|---|---|
| `A.txt` | **Adjacency list** — edge list defining the graph structure (node_i, node_j pairs) |
| `graph_labels.npy` | **Labels** — 0 (real) or 1 (fake) for each graph |
| `node_graph_id.npy` | **Node-to-graph mapping** — which graph each node belongs to |
| `new_bert_feature.npz` | 768-dim BERT embeddings for each node |
| `new_spacy_feature.npz` | 300-dim spaCy word2vec embeddings for each node |
| `new_profile_feature.npz` | 10-dim Twitter profile features for each node |
| `new_content_feature.npz` | 310-dim content features (300 spaCy + 10 profile) |
| `train_idx.npy` / `val_idx.npy` / `test_idx.npy` | Fixed benchmark split indices |

---

## 4. Graph Structure — How News Becomes a Graph

Each news article is modeled as a **tree-structured propagation graph**:

```
        [NEWS ROOT]           ← The original news tweet (root node)
       /     |     \
    [User1] [User2] [User3]   ← Users who directly retweeted the news
     / \       |
  [U4] [U5]  [U6]            ← Users who retweeted from other users
```

- **Root node** = the news article/tweet
- **Leaf nodes** = Twitter users who retweeted
- **Edges** = retweet relationships (user A retweeted from user B)
- The graph is converted to **undirected** via the `ToUndirected` transform

### Node Features (4 types available)

| Feature | Dimensions | Source | Description |
|---|---|---|---|
| `bert` | 768 | Pre-trained BERT | Semantic embedding of user's tweet text |
| `spacy` | 300 | spaCy word2vec | Word vector embedding of user's tweet text |
| `profile` | 10 | Twitter API | Account-level features (followers, following, verified, etc.) |
| `content` | 310 | spaCy + Profile | Concatenation of 300-dim spaCy + 10-dim profile |

The **current configuration uses `bert` features** (768 dimensions) for all three models.

---

## 5. The Data Loading Pipeline

### `utils/data_loader.py`

This is the data ingestion engine:

```python
class FNNDataset(InMemoryDataset):
```

**`FNNDataset`** is a PyTorch-Geometric `InMemoryDataset` subclass that:

1. **Reads raw files**: `read_graph_data()` loads the adjacency list (`A.txt`), node features (`.npz`), graph labels (`.npy`), and node-to-graph mappings
2. **Constructs PyG Data objects**: Creates `Data(x=features, edge_index=edges, y=labels)` 
3. **Splits into individual graphs**: The `split()` function uses `node_graph_id` to separate the big combined graph into individual news graphs
4. **Applies transforms**: `ToUndirected()` makes edges bidirectional and `coalesce()` removes duplicates
5. **Caches to disk**: Processed data is saved as `.pt` files for fast reloading

```python
# Key transform
class ToUndirected:
    def __call__(self, data):
        edge_index = to_undirected(data.edge_index, data.x.size(0))
        edge_index, edge_attr = coalesce(edge_index, edge_attr, num_nodes, num_nodes)
        data.edge_index = edge_index
        return data
```

---

## 6. The Three GNN Models (`gnn_model/gnn.py`)

All three models share the **same architecture** — they differ only in the **graph convolution layer** used. This is the `Model` class:

### Architecture Overview

```
Input Graph
    │
    ▼
┌─────────────────────┐
│  Graph Convolution   │  ← GCNConv / SAGEConv / GATConv
│  (num_features → 128)│
│  + ReLU activation   │
└─────────────────────┘
    │
    ▼
┌─────────────────────┐
│  Global Max Pooling  │  ← Aggregates all node features into 1 graph vector
│  (per graph)         │
└─────────────────────┘
    │
    ▼  (if concat=True)
┌─────────────────────┐
│  News Root Concat    │  ← Extracts root node feature, projects it,
│  lin0 + lin1         │     concatenates with graph embedding
└─────────────────────┘
    │
    ▼
┌─────────────────────┐
│  Linear Classifier   │  ← lin2: 128 → 2 classes
│  + Log Softmax       │
└─────────────────────┘
    │
    ▼
  Output: [P(real), P(fake)]
```

### Model 1: UPFD-GCN (Graph Convolutional Network)

```python
self.conv1 = GCNConv(self.num_features, self.nhid)
```

- Based on [Kipf & Welling, 2017](https://arxiv.org/pdf/1609.02907.pdf)
- **How it works**: Each node's new feature = weighted average of its neighbors' features, followed by a linear transform
- **Formula**: `H' = σ(D̃⁻¹/²ÃD̃⁻¹/²HW)` where Ã is adjacency + self-loops
- **Strength**: Simple, fast, effective for homogeneous graphs
- **Limitation**: All neighbors are treated equally (no attention)

### Model 2: UPFD-GAT (Graph Attention Network)

```python
self.conv1 = GATConv(self.num_features, self.nhid)
```

- Based on [Veličković et al., 2018](https://arxiv.org/pdf/1710.10903.pdf)
- **How it works**: Uses **attention mechanism** to learn importance weights for each neighbor
- **Formula**: `α_ij = softmax(LeakyReLU(a^T[Wh_i || Wh_j]))` — attention coefficient between nodes i and j
- **Strength**: Automatically learns which neighbors matter more
- **Key advantage**: Can distinguish between important and unimportant propagation paths

### Model 3: UPFD-SAGE (GraphSAGE)

```python
self.conv1 = SAGEConv(self.num_features, self.nhid)
```

- Based on [Hamilton et al., 2017](https://cs.stanford.edu/people/jure/pubs/graphsage-nips17.pdf)
- **How it works**: **Samples** a fixed number of neighbors, then **aggregates** their features (mean/LSTM/pool)
- **Strength**: Scalable to large graphs — doesn't need full neighborhood
- **Key advantage**: Inductive — can generalize to unseen graphs (critical for new news articles)

### The `concat` Feature (News Root Concatenation)

When `concat=True` (default), the model also:
1. Extracts the **root node** feature (the news article itself)
2. Projects it through `lin0` to 128 dimensions
3. **Concatenates** it with the graph-level embedding
4. Passes through `lin1` to fuse both signals

This gives the model both the **propagation pattern** (graph embedding) and the **news content** (root feature).

### Code Walkthrough — `gnn.py`

```python
# Forward pass
def forward(self, data):
    x, edge_index, batch = data.x, data.edge_index, data.batch

    # Step 1: Graph convolution — message passing between nodes
    x = F.relu(self.conv1(x, edge_index, edge_attr))
    
    # Step 2: Global max pool — one vector per graph
    x = gmp(x, batch)
    
    # Step 3: (Optional) Concat news root embedding
    if self.concat:
        news = torch.stack([data.x[(data.batch == idx).nonzero().squeeze()[0]] 
                           for idx in range(data.num_graphs)])
        news = F.relu(self.lin0(news))
        x = torch.cat([x, news], dim=1)
        x = F.relu(self.lin1(x))
    
    # Step 4: Classification
    x = F.log_softmax(self.lin2(x), dim=-1)
    return x
```

---

## 7. Training Pipeline (`gnn.py` main block)

### Hyperparameters

| Parameter | Value |
|---|---|
| Hidden size (`nhid`) | 128 |
| Epochs | 35 |
| Learning rate | 0.01 |
| Weight decay | 0.01 |
| Batch size | 128 |
| Dropout | 0.0 |
| Feature type | BERT (768-dim) |
| Concat mode | True |
| Optimizer | Adam |
| Loss function | Negative Log-Likelihood (NLL) |

### Training Loop

```python
for epoch in tqdm(range(args.epochs)):
    for i, data in enumerate(train_loader):
        optimizer.zero_grad()
        out = model(data)                    # Forward pass
        loss = F.nll_loss(out, data.y)       # Compute loss
        loss.backward()                      # Backpropagation
        optimizer.step()                     # Update weights
    
    # Evaluate on validation set each epoch
    [acc_val, ...], loss_val = compute_test(val_loader)
```

---

## 8. Evaluation Metrics (`utils/eval_helper.py`)

The `eval_deep()` function computes **7 metrics** across mini-batches:

| Metric | Description |
|---|---|
| **Accuracy** | % of correct predictions |
| **F1-Macro** | Average F1 across both classes (handles class imbalance) |
| **F1-Micro** | Global F1 (same as accuracy for binary) |
| **Precision** | Of predicted fakes, how many are actually fake |
| **Recall** | Of actual fakes, how many were detected |
| **AUC** | Area Under ROC Curve — discrimination ability |
| **AP** | Average Precision — area under precision-recall curve |

---

## 9. Inference Pipeline (`inference.py`)

A standalone script with two modes:

### Mode 1: `--mode train`
Trains all 3 models (UPFD-GCN, UPFD-GAT, UPFD-SAGE) and saves checkpoints to `saved_models/{dataset}/`:

```python
torch.save({
    'model_state_dict': model.state_dict(),
    'num_features': dataset.num_features,
    'num_classes': dataset.num_classes,
    'config': cfg,
}, path)
```

### Mode 2: `--mode infer`
Loads saved checkpoints and runs prediction on the test set:

```python
# Load checkpoint
ckpt = torch.load(ckpt_path)
model = build_model(model_name, num_features, num_classes, cfg)
model.load_state_dict(ckpt['model_state_dict'])
model.eval()

# Predict
for data in test_loader:
    out = model(data)
    probs = F.softmax(out, dim=1)
    preds = probs.argmax(dim=1)
```

### Single Sample Inference
```bash
python inference.py --mode infer --dataset politifact --device cpu --sample_idx 5
```
This predicts a single test sample and shows confidence scores.

---

## 10. Benchmarking & Visualization (`plot_results.py`)

This script **automates the entire benchmarking pipeline**:

1. **Runs all 3 models** on both datasets via `subprocess`
2. **Parses test results** using regex from stdout
3. **Generates 6 plots** (3 types × 2 datasets):

### Plot Types

| Plot | Description |
|---|---|
| **Grouped Bar Chart** | Side-by-side comparison of key metrics per model |
| **Radar Chart** | Spider/radar plot showing model strengths across 6 metrics |
| **Heatmap** | Color-coded matrix of all metrics for quick visual comparison |

### Example Results

![Politifact Grouped Bar Chart](C:\Users\aveng\.gemini\antigravity\brain\c3f89ee7-61f4-4c06-a4d4-599971674f17\results_politifact_grouped.png)

![Gossipcop Heatmap](C:\Users\aveng\.gemini\antigravity\brain\c3f89ee7-61f4-4c06-a4d4-599971674f17\results_gossipcop_heatmap.png)

---

## 11. Complete Project File Structure

```
GNN-FakeNews/
├── gnn_model/
│   └── gnn.py              # 3 GNN models (GCN, GAT, SAGE) + training loop
├── utils/
│   ├── data_loader.py       # FNNDataset class, graph loading, transforms
│   ├── eval_helper.py       # eval_deep() — metric computation
│   ├── profile_feature.py   # Twitter profile feature extraction
│   └── twitter_crawler.py   # Twitter API crawler
├── data/
│   ├── politifact/          # Politifact dataset (314 graphs)
│   │   ├── A.txt            # Edge list
│   │   ├── graph_labels.npy # Fake/real labels
│   │   ├── node_graph_id.npy# Node-to-graph mapping
│   │   ├── new_bert_feature.npz    # 768-dim features
│   │   ├── new_spacy_feature.npz   # 300-dim features
│   │   ├── new_profile_feature.npz # 10-dim features
│   │   ├── new_content_feature.npz # 310-dim features
│   │   └── train/val/test_idx.npy  # Split indices
│   └── gossipcop/           # Gossipcop dataset (5464 graphs)
│       └── (same structure)
├── saved_models/            # Trained model checkpoints (.pt)
├── inference.py             # Train/save + load/predict pipeline
├── plot_results.py          # Benchmark runner + visualization
├── upfd_source.py           # UPFD data source utilities
└── requirements.txt         # Python dependencies
```

---

## 12. End-to-End Pipeline Summary

```mermaid
graph LR
    A["Raw Twitter Data<br/>(tweets, retweets, users)"] --> B["FakeNewsNet<br/>(news + propagation)"]
    B --> C["Graph Construction<br/>(A.txt + features)"]
    C --> D["FNNDataset<br/>(PyG InMemoryDataset)"]
    D --> E["Data Splits<br/>(20% train, 10% val, 70% test)"]
    E --> F["GNN Models<br/>(GCN / GAT / SAGE)"]
    F --> G["Training<br/>(35 epochs, NLL loss)"]
    G --> H["Evaluation<br/>(7 metrics)"]
    H --> I["Visualization<br/>(bar, radar, heatmap)"]
```

---

## 13. Key Technical Decisions

| Decision | Choice | Rationale |
|---|---|---|
| **Task formulation** | Graph classification | Each news = one graph, classify entire propagation pattern |
| **Pooling** | Global Max Pool | Captures most activated features across all nodes |
| **Feature type** | BERT (768-dim) | Best semantic representation of tweet text |
| **Concat mode** | ON | Combines propagation pattern with news content signal |
| **Loss function** | NLL Loss | Standard for log-softmax classification output |
| **Optimizer** | Adam (lr=0.01) | Fast convergence with adaptive learning rates |
| **Graph direction** | Undirected | Allows information flow in both directions |
