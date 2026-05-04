import numpy as np
import scipy.sparse as sp
import os

# Create directory structure
base_dir = "data/sample_news/raw"
os.makedirs(base_dir, exist_ok=True)

print(f"Creating sample data in {base_dir}...")

# 1. Adjacency List (A.txt)
# Graph 0: Node 0 (root), Nodes 1 & 2 (children)
# Graph 1: Node 3 (root), Nodes 4 & 5 (children)
# Format: node_i, node_j
edges = [
    [0, 1], [0, 2], # Graph 0
    [3, 4], [3, 5]  # Graph 1
]
with open(os.path.join(base_dir, "A.txt"), "w") as f:
    for edge in edges:
        f.write(f"{edge[0]},{edge[1]}\n")

# 2. Node-to-Graph ID (node_graph_id.npy)
# Nodes 0,1,2 belong to Graph 0. Nodes 3,4,5 belong to Graph 1.
node_graph_id = np.array([0, 0, 0, 1, 1, 1])
np.save(os.path.join(base_dir, "node_graph_id.npy"), node_graph_id)

# 3. Graph Labels (graph_labels.npy)
# Graph 0 = REAL (0), Graph 1 = FAKE (1)
graph_labels = np.array([0, 1])
np.save(os.path.join(base_dir, "graph_labels.npy"), graph_labels)

# 4. BERT Features (new_bert_feature.npz)
# 6 nodes total, 768 features each
num_nodes = 6
num_features = 768
features = np.random.rand(num_nodes, num_features).astype(np.float32)
# Must be saved as a scipy sparse matrix (CSR format)
features_sparse = sp.csr_matrix(features)
sp.save_npz(os.path.join(base_dir, "new_bert_feature.npz"), features_sparse)

# 5. Split Indices (train_idx.npy, val_idx.npy, test_idx.npy)
# Just put everything in test for inference verification
train_idx = np.array([0])
val_idx = np.array([])
test_idx = np.array([1])
np.save(os.path.join(base_dir, "train_idx.npy"), train_idx)
np.save(os.path.join(base_dir, "val_idx.npy"), val_idx)
np.save(os.path.join(base_dir, "test_idx.npy"), test_idx)

print("Sample data creation complete!")
print("Files created:")
print(f" - {base_dir}/A.txt")
print(f" - {base_dir}/node_graph_id.npy")
print(f" - {base_dir}/graph_labels.npy")
print(f" - {base_dir}/new_bert_feature.npz")
print(f" - {base_dir}/train_idx/val_idx/test_idx.npy")
