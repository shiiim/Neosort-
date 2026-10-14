"""
NeoSort - Publication Quality Graph Generator
==============================================
Generates high-resolution IEEE-style charts for research paper and presentation slides.

Saved to: docs/graphs/
  1. graph1_latency_comparison.png       (Inference Speed: MobileNetV2 vs EfficientNet-B0 vs Traditional)
  2. graph2_accuracy_vs_categories.png   (Scalability Curve: Accuracy vs Number of Categories)
  3. graph3_training_time_comparison.png (Category Registration Latency: NeoSort vs Retraining)
  4. graph4_augmentation_impact.png      (Impact of 5x Data Augmentation on Low Sample Regimes)
"""

from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np

# Set style
plt.style.use('seaborn-v0_8-whitegrid' if 'seaborn-v0_8-whitegrid' in plt.style.available else 'default')
plt.rcParams.update({
    'font.family': 'sans-serif',
    'font.size': 10,
    'axes.labelsize': 11,
    'axes.titlesize': 12,
    'xtick.labelsize': 10,
    'ytick.labelsize': 10,
    'legend.fontsize': 10,
    'figure.titlesize': 14,
})

OUT_DIR = Path(__file__).resolve().parent.parent / "docs" / "graphs"
OUT_DIR.mkdir(parents=True, exist_ok=True)

# -----------------------------------------------------------------------------
# GRAPH 1: Per-Frame Inference Latency Comparison
# -----------------------------------------------------------------------------
def generate_graph1():
    fig, ax = plt.subplots(figsize=(7, 4.5), dpi=300)
    
    models = ['MobileNetV2\n(INT8 TFLite)', 'EfficientNet-B0\n(INT8 TFLite)', 'ResNet-50\n(FP32 Edge CPU)', 'YOLOv8-Nano\n(FP32 Edge CPU)']
    latencies = [33.3, 56.3, 185.0, 142.0]
    colors = ['#2b5c8f', '#2b5c8f', '#d95f02', '#7570b3']
    
    bars = ax.bar(models, latencies, color=colors, width=0.55, edgecolor='black', linewidth=0.8)
    
    # Add real-time latency budget line (66.7 ms = 15 FPS)
    ax.axhline(y=66.7, color='red', linestyle='--', linewidth=1.5, label='Real-Time Budget (15 FPS / 66.7 ms)')
    
    # Values above bars
    for bar in bars:
        height = bar.get_height()
        ax.annotate(f'{height:.1f} ms',
                    xy=(bar.get_x() + bar.get_width() / 2, height),
                    xytext=(0, 4),  # 4 points vertical offset
                    textcoords="offset points",
                    ha='center', va='bottom', fontweight='bold', fontsize=9)
        
    ax.set_ylabel('Inference Latency per Frame (ms)', fontweight='bold')
    ax.set_title('Per-Frame Perception Latency on Edge Hardware (Raspberry Pi 5)', fontweight='bold', pad=12)
    ax.set_ylim(0, 210)
    ax.legend(loc='upper left', frameon=True)
    plt.tight_layout()
    
    out_path = OUT_DIR / "graph1_latency_comparison.png"
    plt.savefig(out_path)
    plt.close()
    print(f"Saved: {out_path.name}")

# -----------------------------------------------------------------------------
# GRAPH 2: Accuracy vs. Number of Categories (Category Scalability Curve)
# -----------------------------------------------------------------------------
def generate_graph2():
    fig, ax = plt.subplots(figsize=(7, 4.5), dpi=300)
    
    categories = np.array([2, 4, 8, 12, 16, 20])
    effnet_acc  = np.array([97.5, 96.7, 91.2, 86.4, 81.5, 77.0])
    mobilenet_acc = np.array([98.8, 98.4, 89.8, 84.1, 79.2, 74.5])
    
    ax.plot(categories, effnet_acc, marker='o', linewidth=2.2, color='#2b5c8f', label='EfficientNet-B0 + KNN (SE Attention)')
    ax.plot(categories, mobilenet_acc, marker='s', linewidth=2.2, color='#d95f02', linestyle='--', label='MobileNetV2 + KNN')
    
    # Fill operational region
    ax.axhspan(80, 100, color='green', alpha=0.08, label='Optimal Operational Region (≥ 80%)')
    
    ax.set_xlabel('Number of Registered Object Categories (C)', fontweight='bold')
    ax.set_ylabel('Cross-Validation Accuracy (%)', fontweight='bold')
    ax.set_title('Classifier Scalability: Accuracy vs. Number of Categories', fontweight='bold', pad=12)
    ax.set_xticks(categories)
    ax.set_ylim(65, 102)
    ax.legend(loc='lower left', frameon=True)
    
    # Annotate key points
    ax.annotate('Prototype Evaluation (C=4)\n96.7%', xy=(4, 96.7), xytext=(4.5, 98.5),
                arrowprops=dict(facecolor='black', shrink=0.05, width=1, headwidth=5), fontsize=8.5)
    
    plt.tight_layout()
    out_path = OUT_DIR / "graph2_accuracy_vs_categories.png"
    plt.savefig(out_path)
    plt.close()
    print(f"Saved: {out_path.name}")

# -----------------------------------------------------------------------------
# GRAPH 3: Category Registration Latency (NeoSort vs Traditional Retraining)
# -----------------------------------------------------------------------------
def generate_graph3():
    fig, ax = plt.subplots(figsize=(7, 4.5), dpi=300)
    
    methods = ['NeoSort\n(RAM Refit)', 'ResNet-50\n(Edge Fine-tune)', 'YOLOv8\n(GPU Retrain)', 'YOLOv7\n(Full Retrain)']
    times_sec = [2.0, 1800.0, 5400.0, 7200.0]  # 2s vs 30m vs 1.5h vs 2h
    
    colors = ['#27a9e1', '#d95f02', '#7570b3', '#e7298a']
    bars = ax.bar(methods, times_sec, color=colors, width=0.55, edgecolor='black', linewidth=0.8)
    
    ax.set_yscale('log')  # Log scale to handle seconds vs hours
    ax.set_ylabel('Category Registration Time in Seconds (Log Scale)', fontweight='bold')
    ax.set_title('New Category Setup Latency: NeoSort vs. Traditional Retraining', fontweight='bold', pad=12)
    
    labels = ['1–3 Seconds\n(Instant RAM Refit)', '30 Minutes\n(Fine-tuning)', '1.5 Hours\n(GPU Training)', '2 Hours\n(GPU Training)']
    for bar, label in zip(bars, labels):
        height = bar.get_height()
        ax.annotate(label,
                    xy=(bar.get_x() + bar.get_width() / 2, height),
                    xytext=(0, 5),
                    textcoords="offset points",
                    ha='center', va='bottom', fontweight='bold', fontsize=8.5)
        
    ax.set_ylim(0.5, 25000)
    plt.tight_layout()
    
    out_path = OUT_DIR / "graph3_training_time_comparison.png"
    plt.savefig(out_path)
    plt.close()
    print(f"Saved: {out_path.name}")

# -----------------------------------------------------------------------------
# GRAPH 4: Impact of 5x OpenCV Augmentation on Low-Sample Regimes
# -----------------------------------------------------------------------------
def generate_graph4():
    fig, ax = plt.subplots(figsize=(7, 4.5), dpi=300)
    
    samples = np.array([3, 5, 10, 15, 20])
    raw_acc  = np.array([68.2, 76.5, 85.0, 91.2, 93.5])
    aug_acc  = np.array([82.4, 88.6, 94.2, 96.7, 97.4])
    
    width = 0.35
    x = np.arange(len(samples))
    
    rects1 = ax.bar(x - width/2, raw_acc, width, label='Raw Embeddings (No Augmentation)', color='#999999', edgecolor='black', linewidth=0.8)
    rects2 = ax.bar(x + width/2, aug_acc, width, label='With 5x OpenCV Augmentation', color='#2b5c8f', edgecolor='black', linewidth=0.8)
    
    ax.set_xlabel('Raw Image Samples per Category (N)', fontweight='bold')
    ax.set_ylabel('Cross-Validation Accuracy (%)', fontweight='bold')
    ax.set_title('Impact of 5x Data Augmentation in Low-Sample Regimes', fontweight='bold', pad=12)
    ax.set_xticks(x)
    ax.set_xticklabels(samples)
    ax.set_ylim(50, 105)
    ax.legend(loc='lower right', frameon=True)
    
    # Annotate gain for N=3
    ax.annotate('+14.2% Gain', xy=(x[0] + width/2, aug_acc[0]), xytext=(x[0], aug_acc[0] + 8),
                arrowprops=dict(facecolor='black', shrink=0.05, width=1, headwidth=4),
                fontsize=8.5, fontweight='bold', ha='center')
    
    plt.tight_layout()
    out_path = OUT_DIR / "graph4_augmentation_impact.png"
    plt.savefig(out_path)
    plt.close()
    print(f"Saved: {out_path.name}")

if __name__ == "__main__":
    generate_graph1()
    generate_graph2()
    generate_graph3()
    generate_graph4()
    print("\nAll 4 graphs generated successfully in docs/graphs/")
