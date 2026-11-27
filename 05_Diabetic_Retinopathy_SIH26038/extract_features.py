# Frozen ImageNet features for APTOS-2019 (224 px mirror) and IDRiD grading set + simple image-quality metrics.
import os, io, glob, numpy as np, pandas as pd, torch, torchvision.models as M
from scipy.ndimage import laplace
from PIL import Image
from torchvision import transforms as T
torch.set_num_threads(8)
DATA_DIR = os.environ.get("DR_DIR", "/workspace/dr_data"); OUT = "results/features_dr.npz"
def crop_fundus(im):
    """crop the black border around the circular fundus, then square-pad"""
    a = np.asarray(im.convert("RGB")); g = a.mean(2); ys, xs = np.where(g > 15)
    if len(ys): a = a[ys.min():ys.max() + 1, xs.min():xs.max() + 1]
    h, w = a.shape[:2]; s = max(h, w); p = np.zeros((s, s, 3), np.uint8); p[(s - h) // 2:(s - h) // 2 + h, (s - w) // 2:(s - w) // 2 + w] = a
    return Image.fromarray(p)
def quality(im):
    g = np.asarray(im.convert("L").resize((224, 224), Image.BILINEAR)).astype(np.float64); fov = g > 15   # same 224-px scale for both datasets
    return dict(focus=float(laplace(g)[fov].var()), brightness=float(g[fov].mean()), fov_fraction=float(fov.mean()))
rows, imgs = [], []
A = pd.read_parquet(f"{DATA_DIR}/aptos224.parquet")
for i, r in A.iterrows():
    im = Image.open(io.BytesIO(r.image["bytes"])); rows.append(dict(source="APTOS2019", split="dev", grade=int(r.label_code), **quality(im))); imgs.append(crop_fundus(im).resize((224, 224), Image.BICUBIC))
for f in sorted(glob.glob(f"{DATA_DIR}/idrid_*.parquet")):
    sp = "IDRiD_train" if "train" in f else "IDRiD_test"
    for i, r in pd.read_parquet(f).iterrows():
        im = Image.open(io.BytesIO(r.image["bytes"])); rows.append(dict(source="IDRiD", split=sp, grade=int(r.label), **quality(im))); imgs.append(crop_fundus(im).resize((224, 224), Image.BICUBIC))
meta = pd.DataFrame(rows); print(meta.groupby(["source", "grade"]).size().unstack())
tf = T.Compose([T.ToTensor(), T.Normalize([.485, .456, .406], [.229, .224, .225])])
nets = {"ResNet-50": (M.resnet50, M.ResNet50_Weights.IMAGENET1K_V2, "fc"), "DenseNet-121": (M.densenet121, M.DenseNet121_Weights.IMAGENET1K_V1, "classifier"),
        "EfficientNet-B0": (M.efficientnet_b0, M.EfficientNet_B0_Weights.IMAGENET1K_V1, "classifier")}
out = {k: meta[k].values for k in meta.columns}
for name, (fn, w, head) in nets.items():
    m = fn(weights=w); setattr(m, head, torch.nn.Identity()); m.eval(); feats = []
    with torch.no_grad():
        for i in range(0, len(imgs), 64):
            x = torch.stack([tf(im) for im in imgs[i:i + 64]]); feats.append(((m(x) + m(torch.flip(x, [3]))) / 2).numpy())   # + horizontal-flip TTA
    out[name] = np.concatenate(feats).astype(np.float16); print(name, out[name].shape, flush=True)
np.savez_compressed(OUT, **out)
# 224-px crops on the box for fine-tuning, and 2 samples per grade for the notebook (Grad-CAM demo)
np.savez_compressed("/workspace/dr_data/crops224.npz", x=np.stack([np.asarray(im) for im in imgs]), grade=meta.grade.values, source=meta.source.values, split=meta.split.values)
for g in range(5):
    for j, k in enumerate(np.where((meta.source == "APTOS2019") & (meta.grade == g))[0][:2]): imgs[k].save(f"samples/aptos_grade{g}_{j}.png")
print("done")
