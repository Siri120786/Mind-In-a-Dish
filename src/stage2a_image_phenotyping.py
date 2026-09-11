"""
Stage 2A: Brain Organoid Image Phenotyping & Segmentation (Tiny U-Net)
======================================================================

Demonstrates technical feasibility of AI-assisted image phenotyping:
Brightfield Microscopy Image -> Tiny U-Net -> Organoid Segmentation -> Morphology Metrics.

IMPORTANT SCIENTIFIC DISCLAIMER:
- Exploratory image-phenotyping prototype.
- The model segments brain organoids from microscopy images using ground-truth segmentation masks.
- The current dataset does not provide Dravet syndrome image labels, so this model must NOT be
  presented as a Dravet diagnostic classifier.
- Clones A1A, B2A, and WT2D are biological clone/line identifiers, not disease labels.

LEAKAGE PREVENTION:
- Evaluated on candidate longitudinal organoid groups (`candidate_organoid_id`) so that images
  of the same organoid across developmental days stay strictly within the same fold (Group split).
"""

from pathlib import Path
import io
import zipfile
import time
import numpy as np
import pandas as pd
from PIL import Image
from scipy import ndimage
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader

PROJECT_DIR = Path(__file__).resolve().parent.parent
PROCESSED_DIR = PROJECT_DIR / "data" / "processed"
MODELS_DIR = PROJECT_DIR / "models"
EXAMPLES_DIR = PROCESSED_DIR / "image_examples"

ZIP_DATASET_PATH = Path(r"c:\Users\VivekSiri\Downloads\data.zip")
METRICS_CSV_PATH = PROCESSED_DIR / "image_phenotyping_metrics.csv"
TEST_RESULTS_CSV_PATH = PROCESSED_DIR / "image_segmentation_test_results.csv"
MODEL_SAVE_PATH = MODELS_DIR / "stage2a_tiny_unet.pt"

# Known physical calibration from dataset metadata (um2 / px2)
CALIBRATION_5X_UM2_PER_PX2 = 0.7614313
CALIBRATION_10X_UM2_PER_PX2 = 0.1826282


# ---------------------------------------------------------------------------
# 1. Tiny U-Net Architecture (Lightweight, CPU-Friendly, 2 Downsampling Levels)
# ---------------------------------------------------------------------------

class DoubleConv(nn.Module):
    """(Conv -> BatchNorm -> ReLU) * 2"""
    def __init__(self, in_channels: int, out_channels: int):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
        )

    def forward(self, x):
        return self.conv(x)


class TinyUNet(nn.Module):
    """Small 2-level encoder-decoder U-Net with skip connections (~80k parameters)."""
    def __init__(self, in_channels: int = 3, out_channels: int = 1, base_features: int = 16):
        super().__init__()
        f = base_features  # 16
        self.inc = DoubleConv(in_channels, f)             # 16
        self.down1 = nn.Sequential(
            nn.MaxPool2d(2),
            DoubleConv(f, f * 2)                          # 32
        )
        self.down2 = nn.Sequential(
            nn.MaxPool2d(2),
            DoubleConv(f * 2, f * 4)                      # 64 (bottleneck)
        )
        self.up1 = nn.ConvTranspose2d(f * 4, f * 2, kernel_size=2, stride=2)
        self.conv_up1 = DoubleConv(f * 4, f * 2)          # 64 -> 32
        self.up2 = nn.ConvTranspose2d(f * 2, f, kernel_size=2, stride=2)
        self.conv_up2 = DoubleConv(f * 2, f)              # 32 -> 16
        self.outc = nn.Conv2d(f, out_channels, kernel_size=1)

    def forward(self, x):
        x1 = self.inc(x)         # 256x256, 16
        x2 = self.down1(x1)      # 128x128, 32
        x3 = self.down2(x2)      # 64x64, 64

        u1 = self.up1(x3)        # 128x128, 32
        x = torch.cat([u1, x2], dim=1)
        x = self.conv_up1(x)

        u2 = self.up2(x)         # 256x256, 16
        x = torch.cat([u2, x1], dim=1)
        x = self.conv_up2(x)

        logits = self.outc(x)    # 256x256, 1
        return logits


# ---------------------------------------------------------------------------
# 2. Dataset & Leakage-Safe Group Splitting
# ---------------------------------------------------------------------------

class OrganoidImageDataset(Dataset):
    """Loads resized microscopy images and ground truth masks from data.zip."""
    def __init__(self, df_metadata: pd.DataFrame, zip_path: Path, img_size: tuple[int, int] = (256, 256)):
        self.df = df_metadata.reset_index(drop=True)
        self.zip_path = Path(zip_path)
        self.img_size = img_size

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        row = self.df.iloc[idx]
        img_id = row["img_id"]
        img_entry = f"data/imgs/{img_id}.jpg"
        label_entry = f"data/labels/{img_id}.npy"

        with zipfile.ZipFile(self.zip_path, "r") as z:
            # Read Image
            img_bytes = z.read(img_entry)
            with Image.open(io.BytesIO(img_bytes)) as pil_img:
                pil_img = pil_img.convert("RGB").resize(self.img_size, Image.BILINEAR)
                img_arr = np.array(pil_img, dtype=np.float32) / 255.0  # H, W, C

            # Read Mask
            npy_bytes = z.read(label_entry)
            raw_mask = np.load(io.BytesIO(npy_bytes))  # H, W (768, 1024)
            mask_img = Image.fromarray(raw_mask.astype(np.uint8) * 255)
            mask_resized = mask_img.resize(self.img_size, Image.NEAREST)
            mask_arr = (np.array(mask_resized) > 127).astype(np.float32)  # H, W

        # Transpose image to (C, H, W)
        img_tensor = torch.tensor(img_arr, dtype=torch.float32).permute(2, 0, 1)
        mask_tensor = torch.tensor(mask_arr, dtype=torch.float32).unsqueeze(0)  # (1, H, W)

        return img_tensor, mask_tensor, img_id


def load_and_split_dataset(
    zip_path: Path,
    seed: int = 42,
) -> tuple[pd.DataFrame, list[str], list[str], list[str]]:
    """Reads dataset_overview.csv, creates candidate_organoid_id, and splits groups."""
    with zipfile.ZipFile(zip_path, "r") as z:
        csv_bytes = z.read("data/dataset_overview.csv")
        df = pd.read_csv(io.BytesIO(csv_bytes), sep="\t")

    # Construct biological organoid grouping key across longitudinal imaging
    df["well_rank"] = df.groupby(["day", "clone"]).cumcount()
    df["candidate_organoid_id"] = df["clone"] + "_org_" + df["well_rank"].astype(str).str.zfill(2)

    # 48 unique organoids total
    organoid_ids = sorted(df["candidate_organoid_id"].unique())
    rng = np.random.RandomState(seed)

    # Stratify by clone to ensure balanced clone distribution across splits
    train_orgs, val_orgs, test_orgs = [], [], []
    for clone in ["A1A", "B2A", "WT2D"]:
        clone_orgs = [org for org in organoid_ids if org.startswith(clone)]
        rng.shuffle(clone_orgs)
        # 16 per clone: 11 train (68.75%), 2 val (12.5%), 3 test (18.75%)
        train_orgs.extend(clone_orgs[:11])
        val_orgs.extend(clone_orgs[11:13])
        test_orgs.extend(clone_orgs[13:])

    # Verify complete partition
    all_assigned = train_orgs + val_orgs + test_orgs
    assert len(all_assigned) == len(organoid_ids) == len(set(all_assigned))

    return df, train_orgs, val_orgs, test_orgs


# ---------------------------------------------------------------------------
# 3. Loss Functions & Training Loop
# ---------------------------------------------------------------------------

class DiceBCELoss(nn.Module):
    """Combination of Binary Cross-Entropy with Logits and Soft Dice Loss."""
    def __init__(self, smooth: float = 1.0):
        super().__init__()
        self.smooth = smooth
        self.bce = nn.BCEWithLogitsLoss()

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        bce_loss = self.bce(logits, targets)
        probs = torch.sigmoid(logits)

        # Flatten
        probs_flat = probs.view(-1)
        targets_flat = targets.view(-1)

        intersection = (probs_flat * targets_flat).sum()
        dice_loss = 1.0 - (2.0 * intersection + self.smooth) / (probs_flat.sum() + targets_flat.sum() + self.smooth)
        return bce_loss + dice_loss


def calculate_batch_dice(preds_binary: np.ndarray, targets: np.ndarray) -> float:
    """Computes batch average Dice score."""
    p_flat = preds_binary.reshape(preds_binary.shape[0], -1)
    t_flat = targets.reshape(targets.shape[0], -1)
    intersection = (p_flat * t_flat).sum(axis=1)
    dice = (2.0 * intersection + 1e-6) / (p_flat.sum(axis=1) + t_flat.sum(axis=1) + 1e-6)
    return float(np.mean(dice))


def train_tiny_unet(
    train_loader: DataLoader,
    val_loader: DataLoader,
    epochs: int = 12,
    lr: float = 1e-3,
    device: str = "cpu",
) -> tuple[TinyUNet, dict]:
    """Trains the lightweight Tiny U-Net model on CPU."""
    model = TinyUNet(in_channels=3, out_channels=1, base_features=16).to(device)
    criterion = DiceBCELoss()
    optimizer = optim.Adam(model.parameters(), lr=lr, weight_decay=1e-5)

    history = {"train_loss": [], "val_loss": [], "val_dice": []}
    best_val_dice = 0.0
    best_weights = None

    t0 = time.time()
    for epoch in range(1, epochs + 1):
        # Training
        model.train()
        running_train_loss = 0.0
        for imgs, masks, _ in train_loader:
            imgs, masks = imgs.to(device), masks.to(device)
            optimizer.zero_grad()
            logits = model(imgs)
            loss = criterion(logits, masks)
            loss.backward()
            optimizer.step()
            running_train_loss += loss.item() * imgs.size(0)

        epoch_train_loss = running_train_loss / len(train_loader.dataset)

        # Validation
        model.eval()
        running_val_loss = 0.0
        val_dices = []
        with torch.no_grad():
            for imgs, masks, _ in val_loader:
                imgs, masks = imgs.to(device), masks.to(device)
                logits = model(imgs)
                loss = criterion(logits, masks)
                running_val_loss += loss.item() * imgs.size(0)

                probs = torch.sigmoid(logits).cpu().numpy()
                preds = (probs > 0.5).astype(np.float32)
                val_dices.append(calculate_batch_dice(preds, masks.cpu().numpy()))

        epoch_val_loss = running_val_loss / len(val_loader.dataset)
        epoch_val_dice = float(np.mean(val_dices))

        history["train_loss"].append(epoch_train_loss)
        history["val_loss"].append(epoch_val_loss)
        history["val_dice"].append(epoch_val_dice)

        if epoch_val_dice > best_val_dice:
            best_val_dice = epoch_val_dice
            best_weights = {k: v.cpu().clone() for k, v in model.state_dict().items()}

        print(f"  Epoch [{epoch:02d}/{epochs:02d}] - Train Loss: {epoch_train_loss:.4f} | Val Loss: {epoch_val_loss:.4f} | Val Dice: {epoch_val_dice:.4f}")

    total_time = time.time() - t0
    if best_weights is not None:
        model.load_state_dict(best_weights)

    summary = {
        "epochs_trained": epochs,
        "total_training_time_sec": round(total_time, 2),
        "best_val_dice": round(best_val_dice, 4),
    }
    return model, summary


# ---------------------------------------------------------------------------
# 4. Held-Out Evaluation on Unseen Organoids
# ---------------------------------------------------------------------------

def evaluate_on_test_groups(
    model: TinyUNet,
    test_loader: DataLoader,
    device: str = "cpu",
) -> tuple[pd.DataFrame, dict]:
    """Computes Dice, IoU, Precision, Recall on held-out candidate organoids."""
    model.eval()
    records = []

    with torch.no_grad():
        for imgs, masks, img_ids in test_loader:
            imgs = imgs.to(device)
            logits = model(imgs)
            probs = torch.sigmoid(logits).cpu().numpy()[:, 0, :, :]  # (B, H, W)
            preds = probs > 0.5
            targets = masks.numpy()[:, 0, :, :] > 0.5

            for i in range(len(img_ids)):
                p = preds[i]
                t = targets[i]

                intersection = np.logical_and(p, t).sum()
                union = np.logical_or(p, t).sum()
                p_sum = p.sum()
                t_sum = t.sum()

                dice = (2.0 * intersection) / (p_sum + t_sum + 1e-6)
                iou = intersection / (union + 1e-6)
                precision = intersection / (p_sum + 1e-6) if p_sum > 0 else 0.0
                recall = intersection / (t_sum + 1e-6) if t_sum > 0 else 0.0

                records.append({
                    "img_id": img_ids[i],
                    "dice": round(float(dice), 4),
                    "iou": round(float(iou), 4),
                    "precision": round(float(precision), 4),
                    "recall": round(float(recall), 4),
                })

    df_res = pd.DataFrame(records)
    summary_metrics = {
        "n_test_images": len(df_res),
        "mean_dice": round(float(df_res["dice"].mean()), 4),
        "median_dice": round(float(df_res["dice"].median()), 4),
        "std_dice": round(float(df_res["dice"].std()), 4),
        "mean_iou": round(float(df_res["iou"].mean()), 4),
        "median_iou": round(float(df_res["iou"].median()), 4),
        "mean_precision": round(float(df_res["precision"].mean()), 4),
        "mean_recall": round(float(df_res["recall"].mean()), 4),
    }
    return df_res, summary_metrics


# ---------------------------------------------------------------------------
# 5. Morphology Extraction & Reusable Inference
# ---------------------------------------------------------------------------

def calculate_morphology(
    mask_256: np.ndarray,
    orig_shape: tuple[int, int] = (768, 1024),
    magnification: int = 5,
) -> dict:
    """
    Computes quantitative morphology features from a predicted binary mask:
    - area_px, estimated area_um2 (using microscope calibration)
    - perimeter_px, circularity (4*pi*area / perimeter^2)
    - bbox, width, height, aspect ratio
    - centroid_x, centroid_y
    """
    # Scale mask to original resolution (768, 1024)
    pil_mask = Image.fromarray((mask_256 > 0).astype(np.uint8) * 255)
    mask_orig = np.array(pil_mask.resize((orig_shape[1], orig_shape[0]), Image.NEAREST)) > 127

    area_px = int(np.sum(mask_orig))
    if area_px == 0:
        return {
            "area_px": 0,
            "area_um2": 0.0,
            "perimeter_px": 0.0,
            "circularity": 0.0,
            "bbox_width": 0,
            "bbox_height": 0,
            "aspect_ratio": 0.0,
            "centroid_x": 0.0,
            "centroid_y": 0.0,
        }

    # Calibration
    calib = CALIBRATION_10X_UM2_PER_PX2 if magnification == 10 else CALIBRATION_5X_UM2_PER_PX2
    area_um2 = round(float(area_px * calib), 2)

    # Perimeter via boundary gradient
    eroded = ndimage.binary_erosion(mask_orig)
    boundary = mask_orig ^ eroded
    perimeter_px = float(np.sum(boundary))

    circularity = round(float(4.0 * np.pi * area_px / (perimeter_px ** 2 + 1e-6)), 4)
    circularity = min(circularity, 1.0)  # Bound at 1.0

    # Bounding box
    rows = np.any(mask_orig, axis=1)
    cols = np.any(mask_orig, axis=0)
    rmin, rmax = np.where(rows)[0][[0, -1]]
    cmin, cmax = np.where(cols)[0][[0, -1]]
    bbox_height = int(rmax - rmin + 1)
    bbox_width = int(cmax - cmin + 1)
    aspect_ratio = round(float(bbox_width / (bbox_height + 1e-6)), 4)

    # Centroid
    cy, cx = ndimage.center_of_mass(mask_orig)

    return {
        "area_px": area_px,
        "area_um2": area_um2,
        "perimeter_px": round(perimeter_px, 1),
        "circularity": circularity,
        "bbox_width": bbox_width,
        "bbox_height": bbox_height,
        "aspect_ratio": aspect_ratio,
        "centroid_x": round(float(cx), 1),
        "centroid_y": round(float(cy), 1),
    }


def analyze_image(
    image_input: Path | str | bytes | Image.Image,
    model: TinyUNet | None = None,
    model_path: Path | str | None = None,
    magnification: int = 5,
    device: str = "cpu",
) -> dict:
    """
    Reusable inference function:
    1. Loads a new JPEG microscopy image.
    2. Preprocesses to 256x256 normalized tensor.
    3. Runs Tiny U-Net segmentation.
    4. Extracts quantitative morphology metrics.
    5. Returns predicted mask and morphology dictionary.
    """
    # Load Model
    if model is None:
        model = TinyUNet(in_channels=3, out_channels=1, base_features=16)
        ckpt_path = Path(model_path) if model_path is not None else MODEL_SAVE_PATH
        if not ckpt_path.is_file():
            raise FileNotFoundError(f"Model checkpoint not found: {ckpt_path}")
        model.load_state_dict(torch.load(ckpt_path, map_location=device))
    model.to(device)
    model.eval()

    # Load Image
    if isinstance(image_input, (str, Path)):
        pil_img = Image.open(image_input).convert("RGB")
    elif isinstance(image_input, bytes):
        pil_img = Image.open(io.BytesIO(image_input)).convert("RGB")
    elif isinstance(image_input, Image.Image):
        pil_img = image_input.convert("RGB")
    else:
        raise TypeError(f"Unsupported image input type: {type(image_input)}")

    orig_w, orig_h = pil_img.size

    # Preprocess
    img_resized = pil_img.resize((256, 256), Image.BILINEAR)
    img_arr = np.array(img_resized, dtype=np.float32) / 255.0
    img_tensor = torch.tensor(img_arr).permute(2, 0, 1).unsqueeze(0).to(device)  # (1, 3, 256, 256)

    # Predict
    with torch.no_grad():
        logits = model(img_tensor)
        probs = torch.sigmoid(logits).cpu().numpy()[0, 0]
        pred_mask_256 = probs > 0.5

    # Morphology
    morph = calculate_morphology(pred_mask_256, orig_shape=(orig_h, orig_w), magnification=magnification)

    # Upscale predicted mask to original resolution
    pred_mask_orig = np.array(
        Image.fromarray(pred_mask_256.astype(np.uint8) * 255).resize((orig_w, orig_h), Image.NEAREST)
    ) > 127

    return {
        "inference_success": True,
        "input_dimensions": (orig_w, orig_h),
        "predicted_mask_256": pred_mask_256,
        "predicted_mask_orig": pred_mask_orig,
        "morphology": morph,
    }


# ---------------------------------------------------------------------------
# 6. Example Visualization Generation
# ---------------------------------------------------------------------------

def generate_example_visualizations(
    model: TinyUNet,
    df_test: pd.DataFrame,
    zip_path: Path,
    output_dir: Path,
    n_examples: int = 3,
    device: str = "cpu",
):
    """Generates PNG panels showing [Original Image | Ground Truth Mask | Tiny U-Net Prediction]."""
    output_dir.mkdir(parents=True, exist_ok=True)
    model.eval()

    sample_rows = df_test.head(n_examples).reset_index(drop=True)

    with zipfile.ZipFile(zip_path, "r") as z:
        for idx, row in sample_rows.iterrows():
            img_id = row["img_id"]
            img_bytes = z.read(f"data/imgs/{img_id}.jpg")
            with Image.open(io.BytesIO(img_bytes)) as im:
                im_rgb = im.convert("RGB")
            
            # Ground truth mask
            mask_bytes = z.read(f"data/labels/{img_id}.npy")
            gt_mask = np.load(io.BytesIO(mask_bytes))

            # Run inference
            res = analyze_image(im_rgb, model=model, magnification=row.get("magnification", 5), device=device)
            pred_mask = res["predicted_mask_orig"]
            morph = res["morphology"]

            # Plot
            fig, axes = plt.subplots(1, 3, figsize=(12, 4))
            axes[0].imshow(im_rgb)
            axes[0].set_title(f"Original Image\n({img_id})")
            axes[0].axis("off")

            axes[1].imshow(gt_mask, cmap="gray")
            axes[1].set_title(f"Ground Truth Mask\nArea: {row['org_size_px2']:,} px")
            axes[1].axis("off")

            axes[2].imshow(pred_mask, cmap="Blues")
            axes[2].set_title(f"Predicted Mask\nArea: {morph['area_px']:,} px | Circ: {morph['circularity']}")
            axes[2].axis("off")

            plt.tight_layout()
            out_file = output_dir / f"example_segmentation_{idx+1}_{img_id}.png"
            fig.savefig(out_file, dpi=120)
            plt.close(fig)
            print(f"  Saved example visualization: {out_file.name}")


# ---------------------------------------------------------------------------
# 7. Orchestration Pipeline
# ---------------------------------------------------------------------------

def run_stage2a_pipeline(
    zip_path: Path = ZIP_DATASET_PATH,
    epochs: int = 12,
    batch_size: int = 16,
    seed: int = 42,
) -> dict:
    """Executes the full Stage 2A pipeline and saves all required outputs."""
    print("=== Mind in a Dish: Stage 2A Tiny U-Net Image Phenotyping Pipeline ===")
    print()

    # Step 1: Discover and split dataset
    print("[Step 1] Loading dataset metadata and generating leakage-safe organoid splits...")
    df_all, train_orgs, val_orgs, test_orgs = load_and_split_dataset(zip_path, seed=seed)

    df_train = df_all[df_all["candidate_organoid_id"].isin(train_orgs)].copy()
    df_val = df_all[df_all["candidate_organoid_id"].isin(val_orgs)].copy()
    df_test = df_all[df_all["candidate_organoid_id"].isin(test_orgs)].copy()

    print(f"  Total Images Discovered: {len(df_all)}")
    print(f"  Candidate Organoids Total: {df_all['candidate_organoid_id'].nunique()}")
    print(f"  - Train Split: {len(train_orgs)} organoids ({len(df_train)} images)")
    print(f"  - Val Split  : {len(val_orgs)} organoids ({len(df_val)} images)")
    print(f"  - Test Split : {len(test_orgs)} organoids ({len(df_test)} images)")
    print()

    # Step 2: Create DataLoaders
    train_ds = OrganoidImageDataset(df_train, zip_path)
    val_ds = OrganoidImageDataset(df_val, zip_path)
    test_ds = OrganoidImageDataset(df_test, zip_path)

    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False)
    test_loader = DataLoader(test_ds, batch_size=batch_size, shuffle=False)

    # Step 3: Train Tiny U-Net
    print(f"[Step 2] Training Tiny U-Net ({epochs} epochs, Dice+BCE loss, Adam lr=1e-3)...")
    model, train_summary = train_tiny_unet(train_loader, val_loader, epochs=epochs)
    print(f"  Training finished in {train_summary['total_training_time_sec']}s (Best Val Dice: {train_summary['best_val_dice']})")
    print()

    # Step 4: Save Model Checkpoint
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    torch.save(model.state_dict(), MODEL_SAVE_PATH)
    print(f"[Step 3] Model weights saved to: {MODEL_SAVE_PATH.name}")
    print()

    # Step 5: Evaluate on Held-Out Test Organoids
    print("[Step 4] Evaluating model performance strictly on held-out test organoids...")
    df_test_results, eval_summary = evaluate_on_test_groups(model, test_loader)
    print(f"  Held-out Test Performance ({eval_summary['n_test_images']} unseen images):")
    print(f"  - Mean Dice      : {eval_summary['mean_dice']:.4f} (Median: {eval_summary['median_dice']:.4f}, Std: {eval_summary['std_dice']:.4f})")
    print(f"  - Mean IoU       : {eval_summary['mean_iou']:.4f} (Median: {eval_summary['median_iou']:.4f})")
    print(f"  - Mean Precision : {eval_summary['mean_precision']:.4f}")
    print(f"  - Mean Recall    : {eval_summary['mean_recall']:.4f}")
    print()

    # Save test results CSV
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    df_test_results.to_csv(TEST_RESULTS_CSV_PATH, index=False)

    # Step 6: Generate Visualizations
    print("[Step 5] Generating example segmentation visualizations...")
    generate_example_visualizations(model, df_test, zip_path, EXAMPLES_DIR, n_examples=3)
    print()

    # Step 7: Calculate Morphology Features Across Dataset
    print("[Step 6] Extracting morphology metrics across test cohort...")
    morph_records = []
    with zipfile.ZipFile(zip_path, "r") as z:
        for idx, row in df_test.iterrows():
            img_id = row["img_id"]
            img_bytes = z.read(f"data/imgs/{img_id}.jpg")
            res = analyze_image(img_bytes, model=model, magnification=row.get("magnification", 5))
            m = res["morphology"]
            morph_records.append({
                "img_id": img_id,
                "clone": row["clone"],
                "day": row["day"],
                "candidate_organoid_id": row["candidate_organoid_id"],
                "magnification": row.get("magnification", 5),
                "area_px": m["area_px"],
                "estimated_area_um2": m["area_um2"],
                "perimeter_px": m["perimeter_px"],
                "circularity": m["circularity"],
                "aspect_ratio": m["aspect_ratio"],
                "bbox_width": m["bbox_width"],
                "bbox_height": m["bbox_height"],
                "centroid_x": m["centroid_x"],
                "centroid_y": m["centroid_y"],
            })
    df_morph = pd.DataFrame(morph_records)
    df_morph.to_csv(METRICS_CSV_PATH, index=False)
    print(f"  Saved morphology metrics ({len(df_morph)} rows) to: {METRICS_CSV_PATH.name}")
    print()

    # Step 8: Inference Demo on an Unseen Test Image
    print("[Step 7] Running unseen-image inference demonstration...")
    demo_row = df_test.iloc[0]
    demo_id = demo_row["img_id"]
    with zipfile.ZipFile(zip_path, "r") as z:
        demo_bytes = z.read(f"data/imgs/{demo_id}.jpg")

    demo_result = analyze_image(demo_bytes, model=model, magnification=demo_row.get("magnification", 5))
    print(f"  Demo Image: {demo_id}.jpg (Organoid: {demo_row['candidate_organoid_id']}, Clone: {demo_row['clone']}, Day: {demo_row['day']})")
    print(f"  Inference Succeeded: {demo_result['inference_success']}")
    print(f"  Input Dimensions: {demo_result['input_dimensions']}")
    print(f"  Predicted Mask Shape: {demo_result['predicted_mask_orig'].shape}")
    print(f"  Morphology Metrics: {demo_result['morphology']}")
    print()

    print("=== ALL STAGE 2A IMAGE PHENOTYPING STEPS COMPLETED SUCCESSFULLY ===")
    return {
        "train_summary": train_summary,
        "eval_summary": eval_summary,
        "demo_result": demo_result,
    }


if __name__ == "__main__":
    run_stage2a_pipeline()
