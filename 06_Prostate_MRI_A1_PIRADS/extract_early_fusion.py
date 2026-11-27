"""Early-fusion features for Practical 6 (box only; the notebook loads the cached result).
EARLY fusion: the 3 sequences (T2W, ADC, high-b DWI) become the 3 input channels (R,G,B) of ONE ImageNet ResNet-18,
at the SAME crops (hotspot lesion crop 64x64 px = 32 mm, central gland crop 128x128 px) and with the SAME per-channel z-score normalisation
as the late-fusion features (which use the 3 slices z-1,z,z+1 of ONE sequence as the 3 channels, one pass per sequence)."""
import os, sys, json, time, numpy as np, pandas as pd, SimpleITK as sitk, torch, torch.nn.functional as Fn
from multiprocessing import Pool
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); import picai_pipeline as PP
D = os.environ.get("PICAI_DIR", "picai_data"); RES = "results"
cases = pd.read_csv(f"{RES}/picai_cases.csv")
def work(i):
    torch.set_num_threads(1)
    r = cases.iloc[i]; c = r.case; pid = c.split("_")[0]
    raw, _ = PP.preprocess(*[sitk.ReadImage(f"{D}/images/{pid}/{c}_{s}.mha") for s in ("t2w", "adc", "hbv")])
    zn = np.stack([PP.z_norm(ch) for ch in raw]); Z = zn.shape[1]
    z, rr, q = int(r.hot_z), int(r.hot_r), int(r.hot_c); r0, q0 = int(np.clip(rr - 32, 0, 192)), int(np.clip(q - 32, 0, 192))
    zs = [max(0, min(Z - 1, z + d)) for d in (-1, 0, 1)]
    late_les = np.concatenate([PP._embed(zn[m][zs][:, r0:r0 + 64, q0:q0 + 64]) for m in range(3)])
    late_gla = np.concatenate([PP._embed(zn[m][[9, 10, 11]][:, 64:192, 64:192]) for m in range(3)])
    e_les = PP._embed(zn[:, z, r0:r0 + 64, q0:q0 + 64]); e_gla = PP._embed(zn[:, 10, 64:192, 64:192])   # channels = T2W, ADC, HBV
    return i, e_les, e_gla, late_les, late_gla
if __name__ == "__main__":
    t0 = time.time(); out = {}
    with Pool(6) as p:
        for k, res in enumerate(p.imap_unordered(work, range(len(cases)))):
            out[res[0]] = res[1:]
            if k % 50 == 0: print(k, round(time.time() - t0), "s", flush=True)
    E = np.stack([np.concatenate([out[i][0], out[i][1]]) for i in range(len(cases))]).astype(np.float32)
    Lchk = np.stack([np.concatenate([out[i][2], out[i][3]]) for i in range(len(cases))]).astype(np.float32)
    F = np.load(f"{RES}/picai_features.npz", allow_pickle=True)
    ref = np.hstack([F["lesion"], F["gland"]]).astype(np.float32)
    # sanity: the late-fusion features recomputed here must match the cached ones (same slices, same crops, same normalisation)
    print("late-fusion recompute vs cache: max abs diff", float(np.abs(Lchk - ref).max()), "| mean abs diff", float(np.abs(Lchk - ref).mean()), "| cache std", float(ref.std()))
    np.savez_compressed(f"{RES}/picai_features_early.npz", case=cases.case.values, early=E.astype(np.float16))
    print("saved early features", E.shape, round(time.time() - t0), "s")
