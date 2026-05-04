import sys
import os
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

import argparse
import torch
import torch.nn.functional as F
import numpy as np
from tqdm import tqdm
from torch.utils.data import random_split
from torch_geometric.nn import GCNConv, SAGEConv, GATConv, global_max_pool as gmp
from torch_geometric.data import DataLoader
from torch.nn import Linear
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score, roc_auc_score

from utils.data_loader import FNNDataset, ToUndirected


# ============================================================
#  Model Definition (from gnn_model/gnn.py)
# ============================================================

class UPFD_Model(torch.nn.Module):
    """UPFD-GCN / UPFD-GAT / UPFD-SAGE"""
    def __init__(self, num_features, nhid, num_classes, model_type='sage', concat=True, dropout_ratio=0.0):
        super().__init__()
        self.num_features = num_features
        self.nhid = nhid
        self.num_classes = num_classes
        self.model_type = model_type
        self.concat = concat

        if model_type == 'gcn':
            self.conv1 = GCNConv(num_features, nhid)
        elif model_type == 'sage':
            self.conv1 = SAGEConv(num_features, nhid)
        elif model_type == 'gat':
            self.conv1 = GATConv(num_features, nhid)

        if concat:
            self.lin0 = Linear(num_features, nhid)
            self.lin1 = Linear(nhid * 2, nhid)
        self.lin2 = Linear(nhid, num_classes)

    def forward(self, data):
        x, edge_index, batch = data.x, data.edge_index, data.batch
        x = F.relu(self.conv1(x, edge_index, None))
        x = gmp(x, batch)
        if self.concat:
            news = torch.stack([data.x[(data.batch == idx).nonzero().squeeze()[0]] for idx in range(data.num_graphs)])
            news = F.relu(self.lin0(news))
            x = torch.cat([x, news], dim=1)
            x = F.relu(self.lin1(x))
        x = F.log_softmax(self.lin2(x), dim=-1)
        return x


# ============================================================
#  Config for each model
# ============================================================

MODEL_CONFIGS = {
    'upfd_gcn':  {'feature': 'bert', 'nhid': 128, 'concat': True, 'epochs': 35, 'lr': 0.01, 'wd': 0.01},
    'upfd_gat':  {'feature': 'bert', 'nhid': 128, 'concat': True, 'epochs': 35, 'lr': 0.01, 'wd': 0.01},
    'upfd_sage': {'feature': 'bert', 'nhid': 128, 'concat': True, 'epochs': 35, 'lr': 0.01, 'wd': 0.01},
}


def get_save_dir(dataset_name):
    d = os.path.join('saved_models', dataset_name)
    os.makedirs(d, exist_ok=True)
    return d


def build_model(model_name, num_features, num_classes, cfg):
    nhid = cfg['nhid']
    model_type_map = {'upfd_gcn': 'gcn', 'upfd_gat': 'gat', 'upfd_sage': 'sage'}
    return UPFD_Model(num_features, nhid, num_classes, model_type_map[model_name], cfg['concat'])


def load_dataset(dataset_name, feature):
    return FNNDataset(root='data', feature=feature, empty=False,
                      name=dataset_name, transform=ToUndirected())


def get_data_splits(dataset):
    num_training = int(len(dataset) * 0.2)
    num_val = int(len(dataset) * 0.1)
    num_test = len(dataset) - (num_training + num_val)
    return random_split(dataset, [num_training, num_val, num_test])


# ============================================================
#  Training
# ============================================================

def train_and_save_all(args):
    save_dir = get_save_dir(args.dataset)
    torch.manual_seed(777)

    for model_name, cfg in MODEL_CONFIGS.items():
        print(f"\n{'='*60}")
        print(f"  Training: {model_name.upper()} on {args.dataset}")
        print(f"{'='*60}")

        dataset = load_dataset(args.dataset, cfg['feature'])
        training_set, val_set, test_set = get_data_splits(dataset)

        train_loader = DataLoader(training_set, batch_size=128, shuffle=True)
        val_loader = DataLoader(val_set, batch_size=128, shuffle=False)

        model = build_model(model_name, dataset.num_features, dataset.num_classes,
                            cfg).to(args.device)
        optimizer = torch.optim.Adam(model.parameters(), lr=cfg['lr'], weight_decay=cfg['wd'])

        # Train
        model.train()
        for epoch in tqdm(range(cfg['epochs']), desc=model_name):
            for data in train_loader:
                data = data.to(args.device)
                optimizer.zero_grad()
                out = model(data)
                loss = F.nll_loss(out, data.y)
                loss.backward()
                optimizer.step()

        # Save
        path = os.path.join(save_dir, f'{model_name}.pt')
        torch.save({
            'model_state_dict': model.state_dict(),
            'num_features': dataset.num_features,
            'num_classes': dataset.num_classes,
            'config': cfg,
        }, path)
        print(f"  Saved: {path}")

    print(f"\nAll models saved to {save_dir}/")


# ============================================================
#  Inference
# ============================================================

@torch.no_grad()
def run_inference(args):
    save_dir = get_save_dir(args.dataset)
    torch.manual_seed(777)

    print(f"\n{'#'*60}")
    print(f"  INFERENCE on {args.dataset.upper()}")
    print(f"{'#'*60}")

    all_results = {}

    for model_name, cfg in MODEL_CONFIGS.items():
        ckpt_path = os.path.join(save_dir, f'{model_name}.pt')
        if not os.path.exists(ckpt_path):
            print(f"\n  [SKIP] {model_name} - no checkpoint found at {ckpt_path}")
            print(f"         Run with --mode train first.")
            continue

        print(f"\n{'='*60}")
        print(f"  Inference: {model_name.upper()}")
        print(f"{'='*60}")

        # Load checkpoint
        ckpt = torch.load(ckpt_path, map_location=args.device, weights_only=False)
        num_features = ckpt['num_features']
        num_classes = ckpt['num_classes']

        # Build model & load weights
        model = build_model(model_name, num_features, num_classes, cfg)
        model.load_state_dict(ckpt['model_state_dict'])
        model = model.to(args.device)
        model.eval()

        # Load dataset & get test split
        dataset = load_dataset(args.dataset, cfg['feature'])
        _, _, test_set = get_data_splits(dataset)

        test_loader = DataLoader(test_set, batch_size=128, shuffle=False)

        # Single sample inference
        if args.sample_idx is not None:
            idx = args.sample_idx % len(test_set)
            sample = test_set[idx]
            from torch_geometric.data import Batch
            data = Batch.from_data_list([sample]).to(args.device)
            out = model(data)

            probs = F.softmax(out, dim=1).cpu().numpy()[0]
            pred = probs.argmax()
            true_label = sample.y.item() if hasattr(sample.y, 'item') else int(sample.y)
            label_map = {0: 'REAL', 1: 'FAKE'}

            print(f"\n  Sample #{idx}:")
            print(f"    True label : {true_label} ({label_map.get(true_label, '?')})")
            print(f"    Prediction : {pred} ({label_map.get(pred, '?')})")
            print(f"    Confidence : REAL={probs[0]:.4f}, FAKE={probs[1]:.4f}")
            print(f"    Correct    : {'YES' if pred == true_label else 'NO'}")
            continue

        # Full test set inference
        all_preds, all_labels, all_probs = [], [], []
        for data in test_loader:
            data = data.to(args.device)
            out = model(data)
            y = data.y

            probs = F.softmax(out, dim=1)
            preds = probs.argmax(dim=1)

            all_preds.extend(preds.cpu().numpy().tolist())
            all_labels.extend(y.cpu().numpy().tolist())
            all_probs.extend(probs[:, 1].cpu().numpy().tolist())

        # Compute metrics
        acc = accuracy_score(all_labels, all_preds)
        f1 = f1_score(all_labels, all_preds, average='macro')
        prec = precision_score(all_labels, all_preds, zero_division=0)
        rec = recall_score(all_labels, all_preds, zero_division=0)
        auc = roc_auc_score(all_labels, all_probs)
        total = len(all_labels)
        fake_count = sum(all_preds)
        real_count = total - fake_count
        actual_fake = sum(all_labels)
        actual_real = total - actual_fake

        print(f"  Total samples : {total}")
        print(f"  Actual    REAL: {actual_real}  |  Actual    FAKE: {actual_fake}")
        print(f"  Predicted REAL: {real_count}  |  Predicted FAKE: {fake_count}")
        print(f"  Accuracy : {acc:.4f}")
        print(f"  F1-Macro : {f1:.4f}")
        print(f"  Precision: {prec:.4f}")
        print(f"  Recall   : {rec:.4f}")
        print(f"  AUC      : {auc:.4f}")

        all_results[model_name] = {
            'accuracy': acc, 'f1': f1, 'precision': prec,
            'recall': rec, 'auc': auc, 'predictions': all_preds,
            'labels': all_labels, 'probabilities': all_probs,
        }

    # Summary table
    if all_results and args.sample_idx is None:
        print(f"\n{'='*70}")
        print(f"  INFERENCE SUMMARY - {args.dataset.upper()}")
        print(f"{'='*70}")
        print(f"  {'Model':<14} {'Acc':>8} {'F1':>8} {'Prec':>8} {'Recall':>8} {'AUC':>8}")
        print(f"  {'-'*54}")
        for name, res in all_results.items():
            print(f"  {name:<14} {res['accuracy']:>8.4f} {res['f1']:>8.4f} "
                  f"{res['precision']:>8.4f} {res['recall']:>8.4f} {res['auc']:>8.4f}")

    return all_results


# ============================================================
#  Main
# ============================================================

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='GNN Fake News Detection - Inference')
    parser.add_argument('--mode', type=str, required=True, choices=['train', 'infer'],
                        help='train = train & save models, infer = load & predict')
    parser.add_argument('--dataset', type=str, default='politifact',
                        help='[politifact, gossipcop]')
    parser.add_argument('--device', type=str, default='cpu', help='cpu or cuda:0')
    parser.add_argument('--sample_idx', type=int, default=None,
                        help='If set, infer only on this test sample index')

    args = parser.parse_args()

    if args.mode == 'train':
        train_and_save_all(args)
    elif args.mode == 'infer':
        run_inference(args)
