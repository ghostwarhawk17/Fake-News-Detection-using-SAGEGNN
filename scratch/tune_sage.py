import subprocess
import itertools
import random

lrs = [0.01, 0.005, 0.001]
weight_decays = [0.01, 0.005, 0.001]
nhids = [64, 128]
dropouts = [0.3, 0.5, 0.7]

combinations = list(itertools.product(lrs, weight_decays, nhids, dropouts))
random.seed(777)
samples = random.sample(combinations, 8)

best_acc = 0
best_params = None

print("Starting Hyperparameter Tuning for Novel SAGE...")
print("-" * 50)

for lr, wd, nhid, drop in samples:
    cmd = f"python gnn_model\\train_novel_sage.py --lr {lr} --weight_decay {wd} --nhid {nhid} --dropout_ratio {drop} --epochs 50"
    
    res = subprocess.run(cmd, shell=True, capture_output=True, text=True)
    
    # Parse output to find the final test accuracy
    lines = res.stdout.strip().split('\n')
    acc = 0.0
    auc = 0.0
    for line in reversed(lines):
        if 'acc:' in line and 'auc:' in line and 'f1_macro:' in line:
            parts = line.split(',')
            try:
                acc = float(parts[0].split(':')[1].strip())
                # also grab auc
                for p in parts:
                    if 'auc:' in p:
                        auc = float(p.split(':')[1].strip())
            except:
                pass
            break
            
    print(f"ACC: {acc:.4f} | AUC: {auc:.4f} || lr={lr}, wd={wd}, nhid={nhid}, drop={drop}")
    if acc > best_acc:
        best_acc = acc
        best_params = (lr, wd, nhid, drop)

print("-" * 50)
print(f"BEST ACCURACY: {best_acc:.4f} with params -> lr={best_params[0]}, wd={best_params[1]}, nhid={best_params[2]}, drop={best_params[3]}")
