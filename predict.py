"""
Classify a single image with a trained model and show the prediction.

The class names are read from the ``class_indices.json`` written by ``train.py``
(by default from the same folder as the weights).

Example:
    python predict.py --model mobilevit_lite --img-path image.png \
        --weights weights/<dataset>_mobilevit_lite_xx_small/best_acc_model.pth
"""

import os
import json
import argparse

import torch
from PIL import Image
from torchvision import transforms
import matplotlib.pyplot as plt

from common.runtime import get_device
from models import MODEL_NAMES, MODEL_SIZES, build_model


def main(args):
    device = get_device(args.device)
    print(f"Using device: {device}")

    img_size = 224
    data_transform = transforms.Compose(
        [transforms.Resize(int(img_size * 1.14)),
         transforms.CenterCrop(img_size),
         transforms.ToTensor(),
         transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])])

    img_path = args.img_path
    assert os.path.exists(img_path), f"File '{img_path}' does not exist."
    img = Image.open(img_path)
    if img.mode != "RGB":
        img = img.convert("RGB")

    plt.imshow(img)

    img_tensor = data_transform(img)
    img_tensor = torch.unsqueeze(img_tensor, dim=0)

    model_weight_path = args.weights

    json_path = args.class_indices or os.path.join(os.path.dirname(model_weight_path), "class_indices.json")
    assert os.path.exists(json_path), f"Class index file '{json_path}' does not exist; pass --class-indices."

    with open(json_path, "r", encoding="utf-8") as f:
        class_indict = json.load(f)

    num_classes = len(class_indict)
    print(f"Building {args.model} with {num_classes} classes")
    model = build_model(args.model, num_classes=num_classes, model_size=args.model_size).to(device)

    print(f"Loading weights: {model_weight_path}")
    assert os.path.exists(model_weight_path), f"Weights file '{model_weight_path}' does not exist."
    model.load_state_dict(torch.load(model_weight_path, map_location="cpu", weights_only=True))

    model.eval()
    with torch.no_grad():
        output = model(img_tensor.to(device))
        predict = torch.softmax(output[0], dim=0).cpu()
        predict_cla = torch.argmax(predict).numpy()

    print_res = f"class: {class_indict[str(predict_cla)]}   prob: {predict[predict_cla].numpy():.3f}"
    plt.title(print_res)
    for i in range(len(predict)):
        print(f"class: {class_indict[str(i)]:10}   prob: {predict[i].numpy():.3f}")
    plt.show()


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Classify a single image')
    parser.add_argument('--model', type=str, default='mobilevit_lite', choices=MODEL_NAMES)
    parser.add_argument('--model-size', type=str, default='xx_small', choices=MODEL_SIZES,
                        help='MobileViT size (ignored for mobilenet_v2)')
    parser.add_argument('--img-path', type=str, required=True, help='image to classify')
    parser.add_argument('--weights', type=str, required=True, help='path to a .pth state_dict')
    parser.add_argument('--class-indices', type=str, default=None,
                        help='class index JSON; defaults to class_indices.json next to the weights')
    parser.add_argument('--device', default='auto', help='auto (default), cpu, mps, cuda, cuda:0, ...')
    main(parser.parse_args())
