import sys
import os
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import argparse
import time
from tqdm import tqdm

import torch
import torch.nn.functional as F
from torch_geometric.nn import global_max_pool as gmp
from torch_geometric.nn import SAGEConv, DataParallel
from torch_geometric.utils import dropout_edge
from torch_geometric.nn import global_mean_pool as gap
from torch.utils.data import random_split
from torch_geometric.data import DataLoader, DataListLoader

from utils.data_loader import *
from utils.eval_helper import *


class better_sage_model(torch.nn.Module):
    def __init__(self, args):
        super().__init__()
        self.args = args
        self.num_features = args.num_features
        self.nhid = args.nhid
        self.num_classes = args.num_classes
        self.dropout_ratio = args.dropout_ratio

        # 2. Multi-Aggregation: aggr=['mean', 'max', 'std']
        # Top-down SAGE layers
        self.conv1_td = SAGEConv(self.num_features, self.nhid, aggr=['mean', 'max', 'std'])
        self.conv2_td = SAGEConv(self.nhid, self.nhid, aggr=['mean', 'max', 'std'])
        
        # Bottom-up SAGE layers
        self.conv1_bu = SAGEConv(self.num_features, self.nhid, aggr=['mean', 'max', 'std'])
        self.conv2_bu = SAGEConv(self.nhid, self.nhid, aggr=['mean', 'max', 'std'])

        # 1. Root Node Anchor Feature Extractor
        self.lin_root = torch.nn.Linear(self.num_features, self.nhid)
        
        # Linear layer for the final concatenated feature
        # Top-down (nhid) + Bottom-up (nhid) + Root anchor (nhid) = 3 * nhid
        self.lin = torch.nn.Linear(self.nhid * 9, self.num_classes)

    def forward(self, data):
        x, edge_index, batch = data.x, data.edge_index, data.batch
        
        # 3. Bi-Directional Graph Propagation
        # Top-down propagation
        edge_idx_td, _ = dropout_edge(edge_index, p=0.2, training=self.training)
        x_td_1 = F.relu(self.conv1_td(x, edge_idx_td))
        x_td_1 = F.dropout(x_td_1, p=self.dropout_ratio, training=self.training)
        x_td_2 = F.relu(self.conv2_td(x_td_1, edge_idx_td))
        x_td = torch.cat([x_td_1, x_td_2], dim=1)
        
        # Bottom-up propagation (reverse the edge index)
        edge_index_bu = edge_index[[1, 0]] 
        edge_idx_bu, _ = dropout_edge(edge_index_bu, p=0.2, training=self.training)
        x_bu_1 = F.relu(self.conv1_bu(x, edge_idx_bu))
        x_bu_1 = F.dropout(x_bu_1, p=self.dropout_ratio, training=self.training)
        x_bu_2 = F.relu(self.conv2_bu(x_bu_1, edge_idx_bu))
        x_bu = torch.cat([x_bu_1, x_bu_2], dim=1)
        
        # Combine them at node level!
        x_combined = torch.cat([x_td, x_bu], dim=1) # Shape: 2 * nhid

        # 1. Pool the entire graph into a single vector
        graph_emb = torch.cat([gmp(x_combined, batch), gap(x_combined, batch)], dim=1)
        
        # Extract the root node (assuming root node is the first node in each graph's batch)
        root_indices = torch.stack([(batch == i).nonzero(as_tuple=True)[0][0] for i in range(data.num_graphs)])
        root_news_nodes = data.x[root_indices]
        root_emb = F.relu(self.lin_root(root_news_nodes)) # Shape: nhid
        
        # Concatenate global context with the root news context
        out = torch.cat([graph_emb, root_emb], dim=1) # Shape: 3 * nhid
        
        out = F.dropout(out, p=self.dropout_ratio, training=self.training)
        out = self.lin(out)
        
        return F.log_softmax(out, dim=1)


@torch.no_grad()
def compute_test(loader, model, args, verbose=False):
    model.eval()
    loss_test = 0.0
    out_log = []
    for data in loader:
        if not args.multi_gpu:
            data = data.to(args.device)
        out = model(data)
        if args.multi_gpu:
            y = torch.cat([d.y.unsqueeze(0) for d in data]).squeeze().to(out.device)
        else:
            y = data.y
        if verbose:
            print(F.softmax(out, dim=1).cpu().numpy())
        out_log.append([F.softmax(out, dim=1), y])
        loss_test += F.nll_loss(out, y).item()
    return eval_deep(out_log, loader), loss_test


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--seed', type=int, default=777, help='random seed')
    parser.add_argument('--device', type=str, default='cuda:0' if torch.cuda.is_available() else 'cpu', help='specify cuda devices')
    parser.add_argument('--dataset', type=str, default='politifact', help='[politifact, gossipcop]')
    parser.add_argument('--batch_size', type=int, default=128, help='batch size')
    parser.add_argument('--lr', type=float, default=0.01, help='learning rate')
    parser.add_argument('--weight_decay', type=float, default=0.001, help='weight decay')
    parser.add_argument('--nhid', type=int, default=64, help='hidden size')
    parser.add_argument('--dropout_ratio', type=float, default=0.7, help='dropout ratio')
    parser.add_argument('--epochs', type=int, default=50, help='maximum number of epochs')
    parser.add_argument('--multi_gpu', type=bool, default=False, help='multi-gpu mode')
    parser.add_argument('--feature', type=str, default='bert', help='feature type, [profile, spacy, bert, content]')
    args = parser.parse_args()

    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(args.seed)

    dataset = FNNDataset(root='data', feature=args.feature, empty=False, name=args.dataset, transform=ToUndirected())
    
    args.num_classes = dataset.num_classes
    args.num_features = dataset.num_features
    print(args)

    num_training = int(len(dataset) * 0.2)
    num_val = int(len(dataset) * 0.1)
    num_test = len(dataset) - (num_training + num_val)
    training_set, validation_set, test_set = random_split(dataset, [num_training, num_val, num_test])

    loader = DataListLoader if args.multi_gpu else DataLoader
    train_loader = loader(training_set, batch_size=args.batch_size, shuffle=True)
    val_loader = loader(validation_set, batch_size=args.batch_size, shuffle=False)
    test_loader = loader(test_set, batch_size=args.batch_size, shuffle=False)

    model = better_sage_model(args)
    if args.multi_gpu:
        model = DataParallel(model)
    model = model.to(args.device)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)

    # Model training
    print("\nStarting Training of Novel/Better SAGE Model...")
    t = time.time()
    for epoch in range(args.epochs):
        model.train()
        loss_train = 0.0
        out_log = []
        for data in tqdm(train_loader, desc=f'Epoch {epoch:02d}/{args.epochs}', leave=False):
            optimizer.zero_grad()
            if not args.multi_gpu:
                data = data.to(args.device)
            out = model(data)
            if args.multi_gpu:
                y = torch.cat([d.y.unsqueeze(0) for d in data]).squeeze().to(out.device)
            else:
                y = data.y
            loss = F.nll_loss(out, y)
            loss.backward()
            optimizer.step()
            loss_train += loss.item()
            out_log.append([F.softmax(out, dim=1), y])
            
        acc_train, _, _, _, recall_train, auc_train, _ = eval_deep(out_log, train_loader)
        [acc_val, _, _, _, recall_val, auc_val, _], loss_val = compute_test(val_loader, model, args)
        
        print(f'Epoch {epoch:02d} | loss_train: {loss_train:.4f}, acc_train: {acc_train:.4f}, '
              f'recall_train: {recall_train:.4f}, auc_train: {auc_train:.4f} | '
              f'loss_val: {loss_val:.4f}, acc_val: {acc_val:.4f}, '
              f'recall_val: {recall_val:.4f}, auc_val: {auc_val:.4f}')

    print(f"\nOptimization Finished! Total time: {time.time() - t:.2f}s")
    
    [acc, f1_macro, f1_micro, precision, recall, auc, ap], test_loss = compute_test(test_loader, model, args, verbose=False)
    print(f'\n=== Test set results ===')
    print(f'acc: {acc:.4f}, f1_macro: {f1_macro:.4f}, f1_micro: {f1_micro:.4f}, '
          f'precision: {precision:.4f}, recall: {recall:.4f}, auc: {auc:.4f}, ap: {ap:.4f}')


if __name__ == '__main__':
    main()
