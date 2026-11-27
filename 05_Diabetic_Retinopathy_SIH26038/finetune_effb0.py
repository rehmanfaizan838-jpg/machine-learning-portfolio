# Short CPU fine-tune of EfficientNet-B0 (last blocks) on APTOS fold 1, evaluated on that fold's test part + IDRiD.
import json, time, numpy as np, torch, torch.nn as nn, torch.nn.functional as Fn, torchvision.models as M
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import cohen_kappa_score, accuracy_score
torch.manual_seed(0); np.random.seed(0); torch.set_num_threads(8)
Z = np.load("/workspace/dr_data/crops224.npz", allow_pickle=True); X, y, src = Z["x"], Z["grade"], Z["source"]
ap = np.where(src == "APTOS2019")[0]; idr = np.where(src == "IDRiD")[0]
tr, te = list(StratifiedKFold(5, shuffle=True, random_state=42).split(ap, y[ap]))[0]; tr, te = ap[tr], ap[te]
MEAN, STD = torch.tensor([.485, .456, .406]).view(1, 3, 1, 1), torch.tensor([.229, .224, .225]).view(1, 3, 1, 1)
def T(idx, aug=False):
    x = torch.from_numpy(X[idx]).permute(0, 3, 1, 2).float() / 255
    if aug:
        if np.random.rand() < .5: x = torch.flip(x, [3])
        if np.random.rand() < .5: x = torch.flip(x, [2])
        x = torch.rot90(x, np.random.randint(4), [2, 3]); x = x * torch.empty(len(idx), 1, 1, 1).uniform_(.85, 1.15)
    return (x - MEAN) / STD
m = M.efficientnet_b0(weights=M.EfficientNet_B0_Weights.IMAGENET1K_V1); m.classifier = nn.Sequential(nn.Dropout(0.3), nn.Linear(1280, 5))
for p in m.features[:6].parameters(): p.requires_grad = False
params = [p for p in m.parameters() if p.requires_grad]
opt = torch.optim.AdamW(params, 3e-4, weight_decay=1e-4); EP = 4
w = torch.tensor(len(tr) / (5 * np.bincount(y[tr], minlength=5)), dtype=torch.float32) ** 0.5
sched = torch.optim.lr_scheduler.OneCycleLR(opt, 1e-3, total_steps=EP * ((len(tr) + 31) // 32))
def predict(idx):
    m.eval(); out = []
    with torch.no_grad():
        for i in range(0, len(idx), 64): out.append(Fn.softmax(m(T(idx[i:i + 64])), 1).numpy())
    return np.concatenate(out)
log = []; t0 = time.time()
for ep in range(EP):
    m.train(); m.features[:6].eval()          # frozen part stays in eval mode (BatchNorm statistics fixed — lesson from Practical 4)
    perm = np.random.permutation(tr)
    for i in range(0, len(perm), 32):
        b = perm[i:i + 32]; loss = Fn.cross_entropy(m(T(b, True)), torch.from_numpy(y[b]).long(), weight=w)
        opt.zero_grad(); loss.backward(); opt.step(); sched.step()
    log.append(dict(epoch=ep + 1, minutes=round((time.time() - t0) / 60, 1))); print(log[-1], flush=True)
P = predict(te); Pi = predict(idr)
res = dict(fold=1, n_train=len(tr), n_test=len(te), epochs=EP, unfrozen="features[6:] + classifier", log=log,
           test_idx=te.tolist(), test_proba=P.round(5).tolist(), idrid_proba=Pi.round(5).tolist(),
           qwk=cohen_kappa_score(y[te], P.argmax(1), weights="quadratic"), acc=accuracy_score(y[te], P.argmax(1)),
           idrid_qwk=cohen_kappa_score(y[idr], Pi.argmax(1), weights="quadratic"))
json.dump(res, open("results/finetune_effb0_fold1.json", "w")); print({k: res[k] for k in ["qwk", "acc", "idrid_qwk"]})
