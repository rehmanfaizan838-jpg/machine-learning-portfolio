# Runs U-Net + features on the downloaded PI-CAI folds, using for each case ONLY the U-Net trained without that fold.
import os, sys, glob, time, json, numpy as np, pandas as pd, SimpleITK as sitk, torch
sys.path.insert(0, os.path.dirname(__file__)); import picai_pipeline as PP
from picai_baseline.splits.picai import nnunet_splits
torch.set_num_threads(8)
D = os.environ.get('PICAI_DIR', 'picai_data'); OUT = f"{D}/proc"; os.makedirs(OUT, exist_ok=True)
folds = [int(f) for f in sys.argv[1].split(",")]
lab_dirs = [f"{D}/picai_labels/csPCa_lesion_delineations/human_expert/resampled", f"{D}/picai_labels/csPCa_lesion_delineations/human_expert/Pooch25"]
for f in folds:
    models = PP.load_unets([f"{D}/unet_weights/unet_F{f}.pt"])
    for case in nnunet_splits[f]["val"]:
        o = f"{OUT}/{case}.npz"
        if os.path.exists(o): continue
        pid = case.split("_")[0]; base = f"{D}/images/{pid}/{case}"
        if not os.path.exists(base + "_t2w.mha"): print("missing", case); continue
        t0 = time.time()
        lp = [p for p in (f"{d}/{case}.nii.gz" for d in lab_dirs) if os.path.exists(p)]
        lbl = sitk.ReadImage(lp[0]) if lp else None
        raw, lab = PP.preprocess(*[sitk.ReadImage(f"{base}_{s}.mha") for s in ("t2w", "adc", "hbv")], lbl=lbl)
        prob = PP.unet_predict(models, raw); det = PP.detection_map(prob)
        les, gla, hand = PP.features(raw, prob, det)
        np.savez_compressed(o, prob=prob.astype(np.float16), det=det.astype(np.float16), lab=(lab if lab is not None else np.zeros(1)).astype(np.uint8),
                            has_lab=lp != [], lesion=les, gland=gla, hand=json.dumps(hand), fold=f,
                            thumb=raw[:, hand["hot_z"]].astype(np.float16))
        print(case, f, round(time.time() - t0, 1), "s", hand["p_max"], flush=True)
