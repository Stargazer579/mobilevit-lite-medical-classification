"""Figures logged to TensorBoard during training: confusion matrix, ROC / PR curves, t-SNE of features."""

import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import torch


def plot_confusion_matrix(cm, class_names):
    plt.figure(figsize=(10, 8))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', xticklabels=class_names, yticklabels=class_names)
    plt.xlabel('Predicted label', fontsize=12)
    plt.ylabel('True label', fontsize=12)
    plt.title('Confusion matrix', fontsize=14)
    return plt.gcf()


def plot_roc_curve(fpr_dict, tpr_dict, roc_auc_dict):
    plt.figure(figsize=(10, 8))
    for i in sorted(fpr_dict.keys()):
        plt.plot(fpr_dict[i], tpr_dict[i], lw=2,
                 label=f'Class {i} (AUC = {roc_auc_dict[i]:.3f})')

    plt.plot([0, 1], [0, 1], 'k--', lw=2)
    plt.xlim([0.0, 1.0])
    plt.ylim([0.0, 1.05])
    plt.xlabel('False positive rate', fontsize=12)
    plt.ylabel('True positive rate', fontsize=12)
    plt.title('ROC curve', fontsize=14)
    plt.legend(loc="lower right", fontsize=10)
    return plt.gcf()


def plot_pr_curve(recall_dict, precision_dict, ap_dict):
    plt.figure(figsize=(10, 8))
    for i in sorted(recall_dict.keys()):
        plt.plot(recall_dict[i], precision_dict[i], lw=2,
                 label=f'Class {i} (AP = {ap_dict[i]:.3f})')

    plt.xlim([0.0, 1.0])
    plt.ylim([0.0, 1.05])
    plt.xlabel('Recall', fontsize=12)
    plt.ylabel('Precision', fontsize=12)
    plt.title('Precision-recall curve', fontsize=14)
    plt.legend(loc="lower left", fontsize=10)
    return plt.gcf()


class FeatureExtractor(torch.nn.Module):
    """
    Penultimate features for t-SNE.

    - MobileNetV2: ``features`` + global average pooling (1280-d);
    - MobileViT / MobileViT-Lite: stem and layer_1..layer_5 + global average pooling
      (the classification head is not used).
    """

    def __init__(self, model):
        super(FeatureExtractor, self).__init__()
        if hasattr(model, 'features'):
            self.features = model.features
            self.pool = model.avgpool
        else:
            self.features = torch.nn.Sequential()
            self.features.add_module('conv_1', model.conv_1)
            self.features.add_module('layer_1', model.layer_1)
            self.features.add_module('layer_2', model.layer_2)
            self.features.add_module('layer_3', model.layer_3)
            self.features.add_module('layer_4', model.layer_4)
            self.features.add_module('layer_5', model.layer_5)
            self.pool = torch.nn.AdaptiveAvgPool2d(1)

    def forward(self, x):
        x = self.features(x)
        x = self.pool(x)
        return torch.flatten(x, 1)


def visualize_features(model, data_loader, device, num_classes, epoch, num_samples=500):
    """Embed the features of the first ``num_samples`` validation images with t-SNE and plot them by class."""
    from sklearn.manifold import TSNE

    model.eval()
    features = []
    labels = []
    count = 0

    feature_extractor = FeatureExtractor(model).to(device)

    with torch.no_grad():
        for batch in data_loader:
            if count >= num_samples:
                break

            images, batch_labels = batch
            images = images.to(device)

            batch_features = feature_extractor(images)

            features.append(batch_features.cpu().numpy())
            labels.extend(batch_labels.numpy())

            count += images.size(0)
            if count >= num_samples:
                break

    if not features:
        return None

    features = np.vstack(features)
    labels = np.array(labels)

    tsne = TSNE(n_components=2, random_state=42)
    try:
        features_embedded = tsne.fit_transform(features)
    except Exception as e:
        print(f"t-SNE failed: {e}")
        return None

    plt.figure(figsize=(10, 8))
    for i in range(num_classes):
        mask = labels == i
        plt.scatter(features_embedded[mask, 0], features_embedded[mask, 1],
                    label=f'Class {i}', alpha=0.6)
    plt.legend()
    plt.title(f't-SNE of features (epoch {epoch+1})')
    return plt.gcf()
