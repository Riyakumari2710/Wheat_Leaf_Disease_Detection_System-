import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns

labels = ["Healthy", "Yellow Rust", "Brown Rust"]
conf_mat = np.array([[120, 10, 5], [8, 95, 7], [6, 4, 110]])

plt.figure(figsize=(10, 8), dpi=150)
sns.set_style("white")

# custom green gradient for modern academic/dashboard style
cmap = sns.light_palette((130, 100, 40), input="husl", as_cmap=True)
ax = sns.heatmap(
    conf_mat,
    annot=True,
    fmt="d",
    cmap=cmap,
    cbar=False,
    linewidths=1.5,
    linecolor="#e6f2e6",
    annot_kws={"size": 16, "weight": "bold", "color": "#0f3d17"},
)

ax.set_xticklabels(labels, fontsize=13, weight="semibold", rotation=0)
ax.set_yticklabels(labels, fontsize=13, weight="semibold", rotation=0)
ax.set_xlabel("Predicted Labels", fontsize=15, weight="bold", labelpad=12)
ax.set_ylabel("True Labels", fontsize=15, weight="bold", labelpad=12)
ax.set_title(
    "Confusion Matrix - Wheat Disease Detection using CNN",
    fontsize=18,
    weight="bold",
    pad=20,
)

for spine in ax.spines.values():
    spine.set_visible(True)
    spine.set_linewidth(1.5)
    spine.set_color("#2d5a2d")

plt.tight_layout()
plt.savefig("confusion_matrix_wheat_cnn.png", dpi=300, bbox_inches="tight")
