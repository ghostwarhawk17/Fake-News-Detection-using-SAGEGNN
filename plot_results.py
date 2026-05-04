import subprocess
import re
import sys
import matplotlib.pyplot as plt
import numpy as np

"""
Script to run all GNN-based fake news detection models,
capture test results, and generate comparison graphs.
"""

# Define all model runs
MODEL_RUNS = [
    {"name": "UPFD-GCN",  "cmd": [sys.executable, "gnn_model/gnn.py",   "--dataset", "{dataset}", "--model", "gcn",  "--device", "cpu"]},
    {"name": "UPFD-GAT",  "cmd": [sys.executable, "gnn_model/gnn.py",   "--dataset", "{dataset}", "--model", "gat",  "--device", "cpu"]},
    {"name": "UPFD-SAGE", "cmd": [sys.executable, "gnn_model/gnn.py",   "--dataset", "{dataset}", "--model", "sage", "--device", "cpu"]},
]

DATASETS = ["politifact", "gossipcop"]

METRIC_PATTERN = re.compile(
    r"Test set results:\s*"
    r"acc:\s*([\d.]+),\s*"
    r"f1_macro:\s*([\d.]+),\s*"
    r"f1_micro:\s*([\d.]+),\s*"
    r"precision:\s*([\d.]+),\s*"
    r"recall:\s*([\d.]+),\s*"
    r"auc:\s*([\d.]+),\s*"
    r"ap:\s*([\d.]+)"
)

METRIC_NAMES = ["Accuracy", "F1-Macro", "F1-Micro", "Precision", "Recall", "AUC", "AP"]


def run_model(run_cfg, dataset):
    """Run a single model and return parsed metrics."""
    cmd = [c.replace("{dataset}", dataset) for c in run_cfg["cmd"]]
    name = run_cfg["name"]
    print(f"\n{'='*60}")
    print(f"  Running {name} on {dataset}...")
    print(f"  Command: {' '.join(cmd)}")
    print(f"{'='*60}")

    try:
        result = subprocess.run(cmd, capture_output=True, text=True, timeout=600)
        output = result.stdout + result.stderr
        print(output[-500:] if len(output) > 500 else output)  # print last 500 chars

        match = METRIC_PATTERN.search(output)
        if match:
            metrics = {m: float(match.group(i + 1)) for i, m in enumerate(METRIC_NAMES)}
            print(f"  [OK] {name} finished - Acc: {metrics['Accuracy']:.4f}, AUC: {metrics['AUC']:.4f}")
            return metrics
        else:
            print(f"  [FAIL] {name} - Could not parse test results from output")
            return None
    except subprocess.TimeoutExpired:
        print(f"  [FAIL] {name} - Timed out after 600s")
        return None
    except Exception as e:
        print(f"  [FAIL] {name} - Error: {e}")
        return None


def plot_results(all_results):
    """Generate comparison bar charts for all datasets and metrics."""

    # Color palette
    colors = ['#6366f1', '#8b5cf6', '#a78bfa']

    # --- Figure 1: Grouped bar chart per dataset (key metrics) ---
    key_metrics = ["Accuracy", "F1-Macro", "Precision", "Recall", "AUC"]

    for dataset in DATASETS:
        results = all_results.get(dataset)
        if not results:
            continue

        model_names = list(results.keys())
        n_models = len(model_names)
        n_metrics = len(key_metrics)

        fig, ax = plt.subplots(figsize=(14, 7))
        x = np.arange(n_metrics)
        width = 0.12
        offsets = np.arange(n_models) - (n_models - 1) / 2

        for i, model in enumerate(model_names):
            vals = [results[model][m] for m in key_metrics]
            bars = ax.bar(x + offsets[i] * width, vals, width,
                          label=model, color=colors[i % len(colors)],
                          edgecolor='white', linewidth=0.5, zorder=3)
            # Add value labels on bars
            for bar, val in zip(bars, vals):
                ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.005,
                        f'{val:.3f}', ha='center', va='bottom', fontsize=7,
                        fontweight='bold', color='#1e293b')

        ax.set_ylabel('Score', fontsize=13, fontweight='bold', color='#1e293b')
        ax.set_title(f'GNN Fake News Detection - {dataset.capitalize()} Dataset',
                     fontsize=16, fontweight='bold', color='#0f172a', pad=15)
        ax.set_xticks(x)
        ax.set_xticklabels(key_metrics, fontsize=11, fontweight='bold')
        ax.set_ylim(0, 1.12)
        ax.legend(loc='upper right', fontsize=9, framealpha=0.9, edgecolor='#cbd5e1')
        ax.grid(axis='y', alpha=0.3, linestyle='--', zorder=0)
        ax.set_facecolor('#f8fafc')
        fig.patch.set_facecolor('#ffffff')
        ax.spines['top'].set_visible(False)
        ax.spines['right'].set_visible(False)
        ax.spines['left'].set_color('#cbd5e1')
        ax.spines['bottom'].set_color('#cbd5e1')

        plt.tight_layout()
        fname = f'results_{dataset}_grouped.png'
        plt.savefig(fname, dpi=200, bbox_inches='tight')
        print(f"\n[PLOT] Saved: {fname}")
        plt.close()

    # --- Figure 2: Model comparison radar chart per dataset ---
    for dataset in DATASETS:
        results = all_results.get(dataset)
        if not results:
            continue

        model_names = list(results.keys())
        metrics_for_radar = ["Accuracy", "F1-Macro", "Precision", "Recall", "AUC", "AP"]
        n = len(metrics_for_radar)
        angles = np.linspace(0, 2 * np.pi, n, endpoint=False).tolist()
        angles += angles[:1]

        fig, ax = plt.subplots(figsize=(9, 9), subplot_kw=dict(polar=True))
        ax.set_facecolor('#f8fafc')

        for i, model in enumerate(model_names):
            vals = [results[model][m] for m in metrics_for_radar]
            vals += vals[:1]
            ax.plot(angles, vals, 'o-', linewidth=2, label=model,
                    color=colors[i % len(colors)], markersize=5)
            ax.fill(angles, vals, alpha=0.08, color=colors[i % len(colors)])

        ax.set_xticks(angles[:-1])
        ax.set_xticklabels(metrics_for_radar, fontsize=11, fontweight='bold', color='#334155')
        ax.set_ylim(0.4, 1.0)
        ax.set_title(f'Model Comparison Radar - {dataset.capitalize()}',
                     fontsize=15, fontweight='bold', color='#0f172a', pad=25)
        ax.legend(loc='upper right', bbox_to_anchor=(1.3, 1.1), fontsize=9,
                  framealpha=0.9, edgecolor='#cbd5e1')
        ax.grid(color='#cbd5e1', linestyle='--', alpha=0.5)

        plt.tight_layout()
        fname = f'results_{dataset}_radar.png'
        plt.savefig(fname, dpi=200, bbox_inches='tight')
        print(f"[PLOT] Saved: {fname}")
        plt.close()

    # --- Figure 3: Heatmap of all results ---
    for dataset in DATASETS:
        results = all_results.get(dataset)
        if not results:
            continue

        model_names = list(results.keys())
        all_metrics = METRIC_NAMES
        data = np.array([[results[m][metric] for metric in all_metrics] for m in model_names])

        fig, ax = plt.subplots(figsize=(12, 5))
        im = ax.imshow(data, cmap='YlOrRd', aspect='auto', vmin=0.5, vmax=1.0)

        ax.set_xticks(np.arange(len(all_metrics)))
        ax.set_yticks(np.arange(len(model_names)))
        ax.set_xticklabels(all_metrics, fontsize=11, fontweight='bold')
        ax.set_yticklabels(model_names, fontsize=11, fontweight='bold')

        # Annotate cells
        for i in range(len(model_names)):
            for j in range(len(all_metrics)):
                val = data[i, j]
                color = 'white' if val > 0.82 else '#1e293b'
                ax.text(j, i, f'{val:.4f}', ha='center', va='center',
                        fontsize=10, fontweight='bold', color=color)

        ax.set_title(f'Performance Heatmap - {dataset.capitalize()} Dataset',
                     fontsize=15, fontweight='bold', color='#0f172a', pad=12)
        cbar = plt.colorbar(im, ax=ax, fraction=0.025, pad=0.04)
        cbar.set_label('Score', fontsize=11)

        plt.tight_layout()
        fname = f'results_{dataset}_heatmap.png'
        plt.savefig(fname, dpi=200, bbox_inches='tight')
        print(f"[PLOT] Saved: {fname}")
        plt.close()

    print("\n[DONE] All plots saved successfully!")


if __name__ == '__main__':
    all_results = {}

    for dataset in DATASETS:
        print(f"\n{'#'*60}")
        print(f"  DATASET: {dataset.upper()}")
        print(f"{'#'*60}")

        dataset_results = {}
        for run in MODEL_RUNS:
            metrics = run_model(run, dataset)
            if metrics:
                dataset_results[run["name"]] = metrics

        all_results[dataset] = dataset_results

    # Print summary table
    for dataset in DATASETS:
        results = all_results.get(dataset, {})
        if not results:
            continue
        print(f"\n{'='*80}")
        print(f"  SUMMARY - {dataset.upper()}")
        print(f"{'='*80}")
        header = f"{'Model':<12}" + "".join(f"{m:<12}" for m in METRIC_NAMES)
        print(header)
        print("-" * len(header))
        for model, metrics in results.items():
            row = f"{model:<12}" + "".join(f"{metrics[m]:<12.4f}" for m in METRIC_NAMES)
            print(row)

    # Generate plots
    plot_results(all_results)
