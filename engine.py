"""Training and evaluation loops."""

import sys
import time

import numpy as np
import torch
from sklearn.metrics import f1_score, precision_score, recall_score, confusion_matrix
from sklearn.metrics import roc_curve, auc, precision_recall_curve, average_precision_score
from tqdm import tqdm


def train_one_epoch(model, optimizer, data_loader, device, epoch):
    """
    Train for one epoch and return (mean loss, training accuracy).

    Loss: cross-entropy with label smoothing 0.1. The mean loss is the average of
    per-batch mean losses. Training stops if the loss becomes non-finite.
    """
    model.train()
    loss_function = torch.nn.CrossEntropyLoss(label_smoothing=0.1)
    accu_loss = torch.zeros(1).to(device)
    accu_num = torch.zeros(1).to(device)
    optimizer.zero_grad()

    sample_num = 0
    data_loader = tqdm(data_loader, file=sys.stdout)
    for step, data in enumerate(data_loader):
        images, labels = data
        sample_num += images.shape[0]

        pred = model(images.to(device))
        pred_classes = torch.max(pred, dim=1)[1]
        accu_num += torch.eq(pred_classes, labels.to(device)).sum()

        loss = loss_function(pred, labels.to(device))
        loss.backward()
        accu_loss += loss.detach()

        data_loader.desc = "[train epoch {}] loss: {:.3f}, acc: {:.3f}".format(epoch,
                                                                               accu_loss.item() / (step + 1),
                                                                               accu_num.item() / sample_num)

        if not torch.isfinite(loss):
            print('WARNING: non-finite loss, ending training ', loss)
            sys.exit(1)

        optimizer.step()
        optimizer.zero_grad()

    return accu_loss.item() / (step + 1), accu_num.item() / sample_num


def evaluate(model, data_loader, device, epoch, num_classes):
    """
    Evaluate on the validation set and return a dict of metrics.

    Metrics: loss (plain cross-entropy), accuracy, macro / weighted F1, macro precision
    and recall, confusion matrix, one-vs-rest ROC/AUC and PR/AP per class, and the
    average inference time per image. If sklearn fails (e.g. a class is missing from
    the validation set), a dict with zeros is returned so training can continue.
    """
    model.eval()
    val_loss = 0.0
    all_preds = []
    all_labels = []
    all_probs = []
    criterion = torch.nn.CrossEntropyLoss()

    inference_start_time = time.time()
    sample_count = 0

    with torch.no_grad():
        for batch in data_loader:
            images, labels = batch
            images, labels = images.to(device), labels.to(device)
            sample_count += images.size(0)

            outputs = model(images)
            loss = criterion(outputs, labels)
            val_loss += loss.item() * images.size(0)

            probs = torch.softmax(outputs, dim=1)
            _, preds = torch.max(outputs, dim=1)

            all_preds.extend(preds.cpu().numpy())
            all_labels.extend(labels.cpu().numpy())
            all_probs.extend(probs.cpu().numpy())

    val_loss /= sample_count

    inference_time = time.time() - inference_start_time
    avg_inference_time_per_sample = inference_time / sample_count

    all_preds = np.array(all_preds)
    all_labels = np.array(all_labels)
    all_probs = np.array(all_probs)

    acc = np.mean(all_preds == all_labels)
    try:
        f1_macro = f1_score(all_labels, all_preds, average='macro')
        f1_weighted = f1_score(all_labels, all_preds, average='weighted')
        precision = precision_score(all_labels, all_preds, average='macro', zero_division=0)
        recall = recall_score(all_labels, all_preds, average='macro', zero_division=0)

        cm = confusion_matrix(all_labels, all_preds)

        # One-vs-rest ROC curve and AUC per class
        fpr_dict = {}
        tpr_dict = {}
        roc_auc_dict = {}
        for i in range(num_classes):
            y_true = (all_labels == i).astype(int)
            y_score = all_probs[:, i]
            fpr, tpr, _ = roc_curve(y_true, y_score)
            fpr_dict[i] = fpr
            tpr_dict[i] = tpr
            roc_auc_dict[i] = auc(fpr, tpr)

        macro_auc = sum(roc_auc_dict.values()) / len(roc_auc_dict)

        # One-vs-rest precision-recall curve and AP per class
        precision_dict = {}
        recall_dict = {}
        ap_dict = {}
        for i in range(num_classes):
            y_true = (all_labels == i).astype(int)
            y_score = all_probs[:, i]
            precision_curve, recall_curve, _ = precision_recall_curve(y_true, y_score)
            precision_dict[i] = precision_curve
            recall_dict[i] = recall_curve
            ap_dict[i] = average_precision_score(y_true, y_score)

        macro_ap = sum(ap_dict.values()) / len(ap_dict)

        print(f"Validation (epoch {epoch+1}):")
        print(f"Accuracy: {acc:.4f}")
        print(f"F1 (macro): {f1_macro:.4f}")
        print(f"F1 (weighted): {f1_weighted:.4f}")
        print(f"Precision (macro): {precision:.4f}")
        print(f"Recall (macro): {recall:.4f}")
        print(f"AUC (macro): {macro_auc:.4f}")
        print(f"AP (macro): {macro_ap:.4f}")
        print(f"Average inference time per image: {avg_inference_time_per_sample*1000:.2f} ms")

        metrics_dict = {
            'val_loss': val_loss,
            'val_acc': acc,
            'f1_macro': f1_macro,
            'f1_weighted': f1_weighted,
            'precision': precision,
            'recall': recall,
            'inference_time': avg_inference_time_per_sample,
            'cm': cm,
            'fpr_dict': fpr_dict,
            'tpr_dict': tpr_dict,
            'roc_auc_dict': roc_auc_dict,
            'macro_auc': macro_auc,
            'precision_dict': precision_dict,
            'recall_dict': recall_dict,
            'ap_dict': ap_dict,
            'macro_ap': macro_ap,
            'all_probs': all_probs,
            'all_labels': all_labels,
            'all_preds': all_preds
        }

        return metrics_dict

    except Exception as e:
        print(f"Failed to compute metrics: {e}")
        empty_metrics = {
            'val_loss': val_loss,
            'val_acc': acc,
            'f1_macro': 0.0,
            'f1_weighted': 0.0,
            'precision': 0.0,
            'recall': 0.0,
            'inference_time': avg_inference_time_per_sample,
            'cm': None,
            'macro_auc': 0.0,
            'macro_ap': 0.0
        }
        return empty_metrics
