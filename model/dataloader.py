import os
import cv2
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
from PIL import Image
import torchvision.transforms.functional as TF
import random
import math
from torch.utils.data import random_split
from types import SimpleNamespace
import rcan
import matplotlib.pyplot as plt
import numpy as np
import json
import argparse

parser = argparse.ArgumentParser()
parser.add_argument("--config", required=True)
cli = parser.parse_args()

cfg = json.load(open(cli.config, "r"))

PROJECT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

VAL_SAVE_DIR = os.path.join(PROJECT_DIR, "val_images")
os.makedirs(VAL_SAVE_DIR, exist_ok=True)

def save_tensor_rgb(t, path_out):
    arr = (t.detach().cpu().clamp(0,1).numpy() * 255).astype(np.uint8)  # [3,H,W]
    arr = np.transpose(arr, (1,2,0))  # [H,W,3]
    Image.fromarray(arr, mode="RGB").save(path_out)

def save_tensor_gray(t, path_out):
    # t: [1,H,W] in [0,1]
    arr = (t.detach().cpu().clamp(0,1)[0].numpy() * 255).astype(np.uint8)  # [H,W]
    Image.fromarray(arr, mode="L").save(path_out)


BASE = os.path.join(PROJECT_DIR, "Mosaic_Images")
LR_DIR = os.path.join(BASE, "stacked_convolved")
HR_DIR = os.path.join(BASE, "crops")


class Train(Dataset):
    def __init__(self):
        lr_files = sorted([
            f for f in os.listdir(LR_DIR)
            if f.lower().endswith((".png", ".jpg", ".jpeg", ".tif", ".tiff"))
        ])

        hr_files = [
            f for f in os.listdir(HR_DIR)
            if f.lower().endswith((".png", ".jpg", ".jpeg", ".tif", ".tiff"))
        ]
        hr_map = {os.path.splitext(f)[0]: f for f in hr_files}

        self.pairs = []
        for lf in lr_files:
            lr_base = os.path.splitext(lf)[0]            # crop_33_x..._stack
            base = lr_base.replace("_stack", "")         # crop_33_x...

            if base in hr_map:
                self.pairs.append(
                    (os.path.join(LR_DIR, lf), os.path.join(HR_DIR, hr_map[base]))
                )

        print("LR files:", len(lr_files))
        print("HR files:", len(hr_files))
        print("Paired samples:", len(self.pairs))

    def __len__(self):
        return len(self.pairs)

    def __getitem__(self, idx):
        lr_path, hr_path = self.pairs[idx]

        lr = Image.open(lr_path).convert("RGB")
        lr = TF.to_tensor(lr)  # [3, H, W]

        hr = Image.open(hr_path).convert("L")
        hr = TF.to_tensor(hr)  # [1, H, W]

        return lr, hr

train_ds = Train()
train_loader = DataLoader(train_ds, batch_size=4, shuffle=True, num_workers=0)

for lr, hr in train_loader:
    print(lr.shape, hr.shape)
    break

def psnr(pred, target, max_val=1.0):
    mse = torch.mean((pred - target) ** 2)
    return 20 * math.log10(max_val) - 10 * math.log10(mse.item())

val_size = 100
train_size = len(train_ds) - val_size
train_subset, val_subset = random_split(train_ds, [train_size, val_size])

train_loader = DataLoader(train_subset, batch_size=cfg["batch_size"], shuffle=True, num_workers=0)
val_loader = DataLoader(val_subset, batch_size=cfg["batch_size"], shuffle=False, num_workers=0)

args = SimpleNamespace(
    n_resgroups=cfg["n_resgroups"],
    n_resblocks=cfg["n_resblocks"],
    n_feats=cfg["n_feats"],
    reduction=cfg["reduction"],
    scale=[4],
    n_colors=3,
    rgb_range=1.0,
    data_train="DIV2K",
    res_scale=1.0
)


model = rcan.RCAN(args)
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model = model.to(device)

loss_fn = nn.L1Loss()
optimizer = optim.Adam(model.parameters(), lr=cfg["lr"])

epochs = cfg["epochs"]

train_loss_list = []
train_psnr_list = []
val_loss_list = []
val_psnr_list = []

print("starting training:")
for epoch in range(1, epochs + 1):
    #TRAIN
    model.train()
    train_loss_sum = 0.0
    train_psnr_sum = 0.0

    for lr_img, hr_img in train_loader:
        lr_img = lr_img.to(device)
        hr_img = hr_img.to(device)

        pred = model(lr_img)
        loss = loss_fn(pred, hr_img)

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        train_loss_sum += loss.item()
        train_psnr_sum += psnr(pred.detach().clamp(0, 1), hr_img)

    train_loss = train_loss_sum / len(train_loader)
    train_psnr = train_psnr_sum / len(train_loader)
    train_loss_list.append(train_loss)
    train_psnr_list.append(train_psnr)

    #VALIDATE
    model.eval()
    val_loss_sum = 0.0
    val_psnr_sum = 0.0

    val_count = 0

    with torch.no_grad():
        for lr_img, hr_img in val_loader:
            lr_img = lr_img.to(device)
            hr_img = hr_img.to(device)

            pred = model(lr_img)
            loss = loss_fn(pred, hr_img)

            val_loss_sum += loss.item()
            val_psnr_sum += psnr(pred.clamp(0, 1), hr_img)

            for b in range(lr_img.shape[0]):
                if cfg["save_val_images"] == False:
                    break
                if val_count >= cfg["val_images_per_epoch"]:
                    break
                save_tensor_rgb(lr_img[b], f"{VAL_SAVE_DIR}/epoch_{epoch:03d}_{val_count:05d}_lr.png")
                save_tensor_gray(hr_img[b], f"{VAL_SAVE_DIR}/epoch_{epoch:03d}_{val_count:05d}_hr.png")
                save_tensor_gray(pred[b], f"{VAL_SAVE_DIR}/epoch_{epoch:03d}_{val_count:05d}_pred.png")
                val_count += 1


    val_loss = val_loss_sum / len(val_loader)
    val_psnr = val_psnr_sum / len(val_loader)
    val_loss_list.append(val_loss)
    val_psnr_list.append(val_psnr)

    print(f"Epoch {epoch}/{epochs} | train L1={train_loss:.6f}, PSNR={train_psnr:.2f} | val L1={val_loss:.6f}, PSNR={val_psnr:.2f}")




print(train_loss_list)
print(train_psnr_list)
print(val_loss_list)
print(val_psnr_list)

plt.style.use("ggplot")
plt.figure()
plt.plot(np.arange(0, epochs), train_loss_list, label="train_loss")
plt.plot(np.arange(0, epochs), train_psnr_list, label="train_psnr")
plt.plot(np.arange(0, epochs), val_loss_list, label="val_loss")
plt.plot(np.arange(0, epochs), val_psnr_list, label="val_psnr")
plt.title("Training Loss and Accuracy")
plt.xlabel("Epoch #")
plt.ylabel("Loss/Accuracy")
plt.legend()
plt.savefig(os.path.join(PROJECT_DIR, "plots.png"))
plt.close()
