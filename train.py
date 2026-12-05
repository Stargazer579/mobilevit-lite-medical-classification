"""
Train MobileViT-Lite or a baseline on an ImageFolder-style classification dataset.

The dataset root must contain one sub-folder per class. It is split 80/20 into
training and validation sets (``data.split.read_split_data``). After every epoch the
validation metrics are logged to TensorBoard, and the best checkpoints by accuracy,
macro F1 and macro AUC are saved.

Example:
    python train.py --model mobilevit_lite --data-path /path/to/dataset --epochs 100 --batch-size 32
"""

import os
import argparse
import time

import torch
import torch.optim as optim
from torch.utils.tensorboard import SummaryWriter
from torchvision import transforms

from common.runtime import get_device, loader_kwargs
from data.dataset import ImageListDataset
from data.split import read_split_data
from engine import train_one_epoch, evaluate
from models import MODEL_NAMES, MODEL_SIZES, build_model
from visualization import plot_confusion_matrix, plot_roc_curve, plot_pr_curve, visualize_features


def main(args):
    device = get_device(args.device)
    print(f"Using device: {device}")

    uses_mobilevit_config = args.model != "mobilenet_v2"
    run_name = f"{args.model}_{args.model_size}" if uses_mobilevit_config else args.model

    dataset_name = os.path.basename(os.path.normpath(args.data_path))
    weight_dir = f"./weights/{dataset_name}_{run_name}"
    os.makedirs(weight_dir, exist_ok=True)
    print(f"Weights will be saved to: {weight_dir}")

    log_dir = f'runs/{time.strftime("%Y%m%d_%H%M%S")}_{dataset_name}_{run_name}'
    tb_writer = SummaryWriter(log_dir=log_dir)
    print(f"TensorBoard logs will be saved to: {log_dir}")

    log_file = open(f"{weight_dir}/training_log.txt", "w", encoding="utf-8")
    log_file.write(f"Dataset: {args.data_path}  Model: {run_name}\n")
    log_file.write(f"Settings: batch_size={args.batch_size}, lr={args.lr}, epochs={args.epochs}\n\n")

    train_images_path, train_images_label, val_images_path, val_images_label = read_split_data(
        args.data_path, json_path=os.path.join(weight_dir, "class_indices.json"))

    # Training: random crop, flips, rotation, small affine and colour jitter; validation: resize + center crop
    img_size = 224
    data_transform = {
        "train": transforms.Compose([
            transforms.RandomResizedCrop(img_size, scale=(0.8, 1.0)),
            transforms.RandomHorizontalFlip(p=0.5),
            transforms.RandomVerticalFlip(p=0.3),
            transforms.RandomRotation(degrees=20),
            transforms.RandomAffine(
                degrees=0,
                translate=(0.1, 0.1),
                scale=(0.9, 1.1),
            ),
            transforms.ColorJitter(
                brightness=0.1,
                contrast=0.1,
                saturation=0.1,
                hue=0.05
            ),
            transforms.ToTensor(),
            transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
        ]),
        "val": transforms.Compose([
            transforms.Resize(int(img_size * 1.143)),
            transforms.CenterCrop(img_size),
            transforms.ToTensor(),
            transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
        ])
    }

    train_dataset = ImageListDataset(images_path=train_images_path,
                                     images_class=train_images_label,
                                     transform=data_transform["train"])

    val_dataset = ImageListDataset(images_path=val_images_path,
                                   images_class=val_images_label,
                                   transform=data_transform["val"])

    batch_size = args.batch_size
    nw = min([os.cpu_count(), batch_size if batch_size > 1 else 0, 8])
    print('Using {} dataloader workers every process'.format(nw))
    # The MobileViT models drop the last incomplete training batch (the FNN head of
    # MobileViT-Lite uses BatchNorm1d, which fails on a batch of one sample).
    train_loader = torch.utils.data.DataLoader(train_dataset,
                                               batch_size=batch_size,
                                               shuffle=True,
                                               drop_last=uses_mobilevit_config,
                                               **loader_kwargs(device, nw),
                                               collate_fn=train_dataset.collate_fn)

    val_loader = torch.utils.data.DataLoader(val_dataset,
                                             batch_size=batch_size,
                                             shuffle=False,
                                             drop_last=False,
                                             **loader_kwargs(device, nw),
                                             collate_fn=val_dataset.collate_fn)

    # Class names in label order (labels follow the sorted folder names)
    class_names = sorted(name for name in os.listdir(args.data_path)
                         if os.path.isdir(os.path.join(args.data_path, name)))
    if args.num_classes is None:
        args.num_classes = len(class_names)
    elif args.num_classes != len(class_names):
        raise ValueError(f"--num_classes={args.num_classes}, but {args.data_path} contains "
                         f"{len(class_names)} class folders")

    model = build_model(args.model, num_classes=args.num_classes, model_size=args.model_size).to(device)

    try:
        from ptflops import get_model_complexity_info
        dummy_input_size = (3, img_size, img_size)
        macs, params = get_model_complexity_info(model, dummy_input_size, as_strings=False, print_per_layer_stat=False)
        print(f"Computational complexity: {macs / 1e6:.2f} MMac")
        print(f"Number of parameters: {params / 1e3:.2f} k")

        tb_writer.add_scalar("model_info/MACs_G", macs / 1e9, 0)
        tb_writer.add_scalar("model_info/params_M", params / 1e6, 0)
    except ImportError:
        print("Install 'ptflops' to report MACs and parameter count (pip install ptflops)")
    except Exception as e:
        print(f"Failed to log model info to TensorBoard: {e}")

    pg = [p for p in model.parameters() if p.requires_grad]
    optimizer = optim.AdamW(pg, lr=args.lr, weight_decay=1E-2)

    # Cosine annealing from lr down to lr * 0.01
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs, eta_min=args.lr * 0.01)

    best_acc = 0.
    best_f1 = 0.
    best_auc = 0.

    start_time = time.time()

    config_text = (
        f"Model: {args.model}\n"
        f"Model size: {args.model_size}\n"
        f"Batch size: {args.batch_size}\n"
        f"Learning rate: {args.lr}\n"
        f"Epochs: {args.epochs}\n"
        f"Classes: {args.num_classes}\n"
        f"Weight decay: 1E-2\n"
        f"Optimizer: AdamW\n"
    )
    tb_writer.add_text("config", config_text)

    for epoch in range(args.epochs):
        train_loss, train_acc = train_one_epoch(model=model,
                                                optimizer=optimizer,
                                                data_loader=train_loader,
                                                device=device,
                                                epoch=epoch)

        scheduler.step()

        metrics = evaluate(
            model=model,
            data_loader=val_loader,
            device=device,
            epoch=epoch,
            num_classes=args.num_classes
        )

        val_loss = metrics['val_loss']
        val_acc = metrics['val_acc']
        f1_macro = metrics['f1_macro']
        f1_weighted = metrics['f1_weighted']
        precision = metrics['precision']
        recall = metrics['recall']
        inference_time = metrics['inference_time']
        cm = metrics['cm']
        macro_auc = metrics.get('macro_auc', 0.0)
        macro_ap = metrics.get('macro_ap', 0.0)

        tb_writer.add_scalar("train/loss", train_loss, epoch)
        tb_writer.add_scalar("train/accuracy", train_acc, epoch)
        tb_writer.add_scalar("val/loss", val_loss, epoch)
        tb_writer.add_scalar("val/accuracy", val_acc, epoch)
        tb_writer.add_scalar("learning_rate", optimizer.param_groups[0]["lr"], epoch)
        tb_writer.add_scalar("val/f1_macro", f1_macro, epoch)
        tb_writer.add_scalar("val/f1_weighted", f1_weighted, epoch)
        tb_writer.add_scalar("val/precision", precision, epoch)
        tb_writer.add_scalar("val/recall", recall, epoch)
        tb_writer.add_scalar("val/inference_time_ms", inference_time * 1000, epoch)
        tb_writer.add_scalar("val/auc_macro", macro_auc, epoch)
        tb_writer.add_scalar("val/ap_macro", macro_ap, epoch)

        # Figures roughly 10 times per run, plus the last epoch
        viz_interval = max(1, args.epochs // 10)
        if (epoch % viz_interval == 0) or (epoch == args.epochs - 1):
            if cm is not None:
                cm_fig = plot_confusion_matrix(cm, class_names)
                tb_writer.add_figure('confusion_matrix', cm_fig, epoch)

            if 'roc_auc_dict' in metrics:
                roc_fig = plot_roc_curve(
                    metrics['fpr_dict'],
                    metrics['tpr_dict'],
                    metrics['roc_auc_dict']
                )
                tb_writer.add_figure('roc_curve', roc_fig, epoch)

            if 'ap_dict' in metrics:
                pr_fig = plot_pr_curve(
                    metrics['recall_dict'],
                    metrics['precision_dict'],
                    metrics['ap_dict']
                )
                tb_writer.add_figure('pr_curve', pr_fig, epoch)

            # t-SNE is expensive, so it runs half as often
            if epoch % (viz_interval * 2) == 0 or epoch == args.epochs - 1:
                feature_fig = visualize_features(
                    model, val_loader, device, args.num_classes, epoch
                )
                if feature_fig is not None:
                    tb_writer.add_figure('tsne_features', feature_fig, epoch)

        if epoch % max(3, args.epochs // 5) == 0 or epoch == args.epochs - 1:
            for name, param in model.named_parameters():
                if param.requires_grad:
                    tb_writer.add_histogram(f"params/{name}", param, epoch)
                    if param.grad is not None:
                        tb_writer.add_histogram(f"grads/{name}", param.grad, epoch)

        if val_acc > best_acc:
            best_acc = val_acc
            torch.save(model.state_dict(), f"{weight_dir}/best_acc_model.pth")
            tb_writer.add_text("best_model", f"Epoch {epoch+1}: new best accuracy {best_acc:.4f}", epoch)
            log_file.write(f"New best accuracy: {best_acc:.4f} (epoch {epoch+1})\n")

        if f1_macro > best_f1:
            best_f1 = f1_macro
            torch.save(model.state_dict(), f"{weight_dir}/best_f1_model.pth")
            tb_writer.add_text("best_model", f"Epoch {epoch+1}: new best macro F1 {best_f1:.4f}", epoch)
            log_file.write(f"New best macro F1: {best_f1:.4f} (epoch {epoch+1})\n")

        if macro_auc > best_auc:
            best_auc = macro_auc
            torch.save(model.state_dict(), f"{weight_dir}/best_auc_model.pth")
            tb_writer.add_text("best_model", f"Epoch {epoch+1}: new best macro AUC {best_auc:.4f}", epoch)
            log_file.write(f"New best macro AUC: {best_auc:.4f} (epoch {epoch+1})\n")

        torch.save(model.state_dict(), f"{weight_dir}/latest_model.pth")

        if (epoch + 1) % 5 == 0 or epoch == args.epochs - 1:
            torch.save({
                'epoch': epoch,
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'scheduler': scheduler.state_dict(),
                'best_acc': best_acc,
                'best_f1': best_f1,
                'best_auc': best_auc
            }, f"{weight_dir}/checkpoint-{epoch}.pth")

        print(f"Epoch {epoch+1} done. Best accuracy: {best_acc:.4f}, best macro F1: {best_f1:.4f}, "
              f"best macro AUC: {best_auc:.4f}")

    total_time = time.time() - start_time
    hours, remainder = divmod(total_time, 3600)
    minutes, seconds = divmod(remainder, 60)
    training_time_str = f"{int(hours)}h {int(minutes)}m {seconds:.2f}s"

    tb_writer.add_text("summary",
                       f"Total training time: {training_time_str}\n"
                       f"- Best accuracy: {best_acc:.4f}\n"
                       f"- Best macro F1: {best_f1:.4f}\n"
                       f"- Best macro AUC: {best_auc:.4f}\n")

    log_file.write(f"\nTraining finished in {training_time_str}\n")
    log_file.write(f"- Best accuracy: {best_acc:.4f}\n")
    log_file.write(f"- Best macro F1: {best_f1:.4f}\n")
    log_file.write(f"- Best macro AUC: {best_auc:.4f}\n")
    log_file.close()

    tb_writer.close()

    print(f"Training finished in {training_time_str}")
    print(f"Best accuracy: {best_acc:.4f}, best macro F1: {best_f1:.4f}, best macro AUC: {best_auc:.4f}")


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Train on an ImageFolder-style classification dataset')
    parser.add_argument('--model', type=str, default='mobilevit_lite', choices=MODEL_NAMES)
    parser.add_argument('--model-size', type=str, default='xx_small', choices=MODEL_SIZES,
                        help='MobileViT size (ignored for mobilenet_v2)')
    parser.add_argument('--data-path', type=str, required=True,
                        help='dataset root with one sub-folder per class')
    parser.add_argument('--num_classes', type=int, default=None,
                        help='number of classes; inferred from the class folders by default')
    parser.add_argument('--epochs', type=int, default=10)
    parser.add_argument('--batch-size', type=int, default=8)
    parser.add_argument('--lr', type=float, default=0.001)
    parser.add_argument('--device', default='auto', help='auto (default), cpu, mps, cuda, cuda:0, ...')

    opt = parser.parse_args()

    main(opt)
