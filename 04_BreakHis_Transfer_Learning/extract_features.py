# Extract frozen ImageNet features for BreakHis 200X with 3 backbones (run once on the box)
import os, glob, re, time, numpy as np, torch, torchvision.models as M
from torchvision import transforms as T
from PIL import Image
DATA = os.environ.get("BREAKHIS_DIR", "/workspace/breakhis_data/BreaKHis_v1")
paths = sorted(glob.glob(f"{DATA}/**/200X/*.png", recursive=True))
y = np.array([1 if "/malignant/" in p else 0 for p in paths])
pid = np.array([re.search(r"SOB_[BM]_[A-Z]+-(\d+-\w+?)-200-", os.path.basename(p)).group(1) for p in paths])
sub = np.array([os.path.basename(p).split("-")[0].split("_")[2] for p in paths])
tf = T.Compose([T.Resize((224, 341)), T.ToTensor(), T.Normalize([.485, .456, .406], [.229, .224, .225])])
nets = {"ResNet-50": (M.resnet50, M.ResNet50_Weights.IMAGENET1K_V2, "fc"),
        "DenseNet-121": (M.densenet121, M.DenseNet121_Weights.IMAGENET1K_V1, "classifier"),
        "EfficientNet-B0": (M.efficientnet_b0, M.EfficientNet_B0_Weights.IMAGENET1K_V1, "classifier")}
torch.set_num_threads(8); out = {"y": y, "pid": pid, "sub": sub, "paths": np.array([os.path.relpath(p, DATA) for p in paths])}
for name, (fn, w, head) in nets.items():
    m = fn(weights=w); setattr(m, head, torch.nn.Identity()); m.eval(); feats = []; t0 = time.time()
    with torch.no_grad():
        for i in range(0, len(paths), 32):
            xb = torch.stack([tf(Image.open(p).convert("RGB")) for p in paths[i:i+32]])
            feats.append(m(xb).numpy())
    out[name] = np.concatenate(feats).astype(np.float16)
    print(name, out[name].shape, f"{time.time()-t0:.0f}s", flush=True)
np.savez_compressed("results/features_200X.npz", **out); print("saved")
