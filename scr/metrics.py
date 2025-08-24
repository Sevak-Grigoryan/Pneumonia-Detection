import os
import numpy as np
import tensorflow as tf
import matplotlib.pyplot as plt
from preprocessing import create_data_generators
from directions import MODEL_PATH, PLOT_DIR, REPORTS_DIR
from sklearn.metrics import confusion_matrix, classification_report, roc_auc_score, roc_curve, auc, precision_recall_curve


model = tf.keras.models.load_model(MODEL_PATH)

_, _, test_gen, _ = create_data_generators()

steps = int(np.ceil(test_gen.samples / test_gen.batch_size))
y_prob = model.predict(test_gen, steps=steps, verbose=1)
y_true = test_gen.classes
y_pred = (y_prob.ravel() > 0.4).astype(int)

cm = confusion_matrix(y_true, y_pred)

idx_to_name = {v: k for k, v in test_gen.class_indices.items()}
target_names = [idx_to_name[i] for i in range(len(idx_to_name))]

report = classification_report(y_true, y_pred, target_names=target_names, digits=4)
auc_score = roc_auc_score(y_true, y_prob.ravel())

def plot_and_save_cm(cm, labels, save_path):
    fig, ax = plt.subplots(figsize=(4.5, 4))
    im = ax.imshow(cm, interpolation='nearest', cmap="viridis")
    ax.set_title("Confusion Matrix")
    ax.set_xticks(np.arange(len(labels)))
    ax.set_yticks(np.arange(len(labels)))
    ax.set_xticklabels(labels)
    ax.set_yticklabels(labels)
    ax.set_xlabel("Predicted")
    ax.set_ylabel("True")

    
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            ax.text(j, i, cm[i, j], ha="center", va="center")

    plt.colorbar(im)
    plt.tight_layout()
    plt.savefig(save_path, dpi=300)
    plt.close()

plot_path = os.path.join(PLOT_DIR, "confusion_matrix.png")
plot_and_save_cm(cm, target_names, plot_path)
print(f"Confusion matrix plot saved at: {plot_path}")

metrics_txt = (
    f"Confusion Matrix:\n{cm}\n\n"
    f"Classification Report:\n{report}\n\n"
    f"ROC-AUC: {auc_score:.4f}\n"
)
txt_path = os.path.join(REPORTS_DIR, "evaluation_report.txt")
with open(txt_path, "w", encoding="utf-8") as f:
    f.write(metrics_txt)

print(f"Metrics saved at: {txt_path}")

fpr, tpr, thresholds = roc_curve(y_true, y_prob.ravel())
roc_auc = auc(fpr, tpr)

plt.figure(figsize=(6,6))
plt.plot(fpr, tpr, label=f"ROC Curve (AUC = {roc_auc:.4f})")
plt.plot([0,1], [0,1], linestyle="--", color="gray")
plt.xlabel("False Positive Rate (1 - Specificity)")
plt.ylabel("True Positive Rate (Sensitivity / Recall)")
plt.title("ROC Curve")
plt.legend()
plt.grid()
plt.savefig(os.path.join(PLOT_DIR, "roc_curve.png"), dpi=300)


precision, recall, pr_thresholds = precision_recall_curve(y_true, y_prob.ravel())

plt.figure(figsize=(6,6))
plt.plot(recall, precision, label="Precision-Recall Curve")
plt.xlabel("Recall")
plt.ylabel("Precision")
plt.title("Precision-Recall Curve")
plt.grid()
plt.savefig(os.path.join(PLOT_DIR, "precision_recall_curve.png"), dpi=300)


prec, rec, thresh = precision_recall_curve(y_true, y_prob.ravel())

f1_scores = 2 * (prec * rec) / (prec + rec + 1e-7)
best_idx = f1_scores.argmax()
best_thresh_f1 = thresh[best_idx]

print("Best threshold by F1-score:", best_thresh_f1)