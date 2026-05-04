import networkx as nx
import matplotlib.pyplot as plt
import numpy as np
import os

def visualize_graph(dataset_name, graph_idx, save_path):
    base_dir = f"data/{dataset_name}/raw"
    
    # Load data
    adj_path = os.path.join(base_dir, "A.txt")
    node_id_path = os.path.join(base_dir, "node_graph_id.npy")
    label_path = os.path.join(base_dir, "graph_labels.npy")
    
    node_graph_id = np.load(node_id_path)
    labels = np.load(label_path)
    
    # Get nodes for this graph
    graph_nodes = np.where(node_graph_id == graph_idx)[0]
    node_set = set(graph_nodes)
    
    # Get edges for this graph
    edges = []
    with open(adj_path, 'r') as f:
        for line in f:
            u, v = map(int, line.strip().split(','))
            if u in node_set and v in node_set:
                edges.append((u, v))
                
    # Create NetworkX graph
    G = nx.DiGraph()
    G.add_nodes_from(graph_nodes)
    G.add_edges_from(edges)
    
    # Root node is the first node in the sequence for this graph usually
    root_node = graph_nodes[0]
    
    # Layout
    pos = nx.spring_layout(G, seed=42)
    
    plt.figure(figsize=(8, 6))
    
    # Draw nodes
    colors = ['#FF4B4B' if n == root_node else '#4B9BFF' for n in G.nodes()]
    nx.draw_networkx_nodes(G, pos, node_color=colors, node_size=800, alpha=0.9)
    
    # Draw edges
    nx.draw_networkx_edges(G, pos, width=2, alpha=0.6, edge_color='gray', arrows=True)
    
    # Labels
    node_labels = {n: f"Node {n}\n(Root)" if n == root_node else f"Node {n}\n(User)" for n in G.nodes()}
    nx.draw_networkx_labels(G, pos, labels=node_labels, font_size=10, font_family='sans-serif')
    
    graph_type = "FAKE" if labels[graph_idx] == 1 else "REAL"
    plt.title(f"Propagation Graph - Sample {graph_idx} ({graph_type})\nDataset: {dataset_name}", fontsize=14, pad=20)
    plt.axis('off')
    
    # Add legend
    from matplotlib.lines import Line2D
    legend_elements = [
        Line2D([0], [0], marker='o', color='w', label='News Article (Root)', markerfacecolor='#FF4B4B', markersize=10),
        Line2D([0], [0], marker='o', color='w', label='Twitter User', markerfacecolor='#4B9BFF', markersize=10)
    ]
    plt.legend(handles=legend_elements, loc='lower right')
    
    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    print(f"Graph visualization saved to {save_path}")

if __name__ == "__main__":
    os.makedirs("artifacts", exist_ok=True)
    visualize_graph("sample_news", 1, "artifacts/sample_1_graph.png")
