"""Shared pipeline for Practicals 6 and 7 (prostate MRI).
Runs the official PI-CAI baseline U-Net (picai_baseline, semi-supervised GC algorithm weights) on one exam
(T2W + ADC + high-b DWI), and extracts the image features used for PI-RADS grouping.
Works for PI-CAI (.mha) and for the AIIMS layout (images/<code>/t2.nii.gz, adc.nii.gz, dwi_highb.nii.gz)."""
import numpy as np, SimpleITK as sitk, torch, torch.nn.functional as Fn
from scipy.ndimage import gaussian_filter
IMG_SPEC = dict(image_shape=[20, 256, 256], spacing=[3.0, 0.5, 0.5], num_channels=3, num_classes=2)

def load_unets(weight_paths, device="cpu"):
    from picai_baseline.unet.training_setup.default_hyperparam import get_default_hyperparams
    from picai_baseline.unet.training_setup.neural_network_selector import neural_network_for_run
    models = []
    for p in weight_paths:
        m = neural_network_for_run(args=get_default_hyperparams({"model_type": "unet", **IMG_SPEC}), device=device)
        m.load_state_dict(torch.load(p, map_location=device, weights_only=False)["model_state_dict"]); m.eval(); models.append(m)
    return models

def preprocess(t2, adc, hbv, lbl=None):
    """Official picai_prep preprocessing: align ADC/HBV to T2, resample to 3x0.5x0.5 mm, centre-crop 20x256x256."""
    from picai_prep.preprocessing import Sample, PreprocessingSettings
    s = Sample(scans=[t2, adc, hbv], lbl=lbl, settings=PreprocessingSettings(matrix_size=IMG_SPEC["image_shape"], spacing=IMG_SPEC["spacing"]))
    s.preprocess()
    raw = np.stack([sitk.GetArrayFromImage(x).astype(np.float32) for x in s.scans])
    lab = None if lbl is None else sitk.GetArrayFromImage(s.lbl)
    return raw, lab

def z_norm(x, pct=99.5):
    lo, hi = np.percentile(x, 100 - pct), np.percentile(x, pct); x = np.clip(x, lo, hi)
    return (x - x.mean()) / (x.std() + 1e-8)

def unet_predict(models, raw):
    """Same as the official process.py: z-score each channel, flip-TTA, sigmoid, Gaussian blur (sigma 1.5), mean over models."""
    x = torch.from_numpy(np.stack([z_norm(c) for c in raw])[None])
    outs = []
    with torch.no_grad():
        for m in models:
            p0 = torch.sigmoid(m(x))[:, 1].numpy(); p1 = np.flip(torch.sigmoid(m(torch.flip(x, [4])))[:, 1].numpy(), [3])
            outs.append(np.mean([gaussian_filter(p0, 1.5), gaussian_filter(p1, 1.5)], axis=0)[0])
    return np.mean(outs, axis=0).astype(np.float32)

def detection_map(prob):
    from report_guided_annotation import extract_lesion_candidates
    det = extract_lesion_candidates(prob, threshold="dynamic")[0]
    det[det < (det.max() / 5)] = 0          # same post-processing as the official algorithm
    return det

_cnn = None
def cnn():
    global _cnn
    if _cnn is None:
        import torchvision.models as M
        _cnn = M.resnet18(weights=M.ResNet18_Weights.IMAGENET1K_V1); _cnn.fc = torch.nn.Identity(); _cnn.eval()
    return _cnn

def _embed(stack3):   # stack3: (3,H,W) z-scored slices -> 512-d ResNet-18 feature
    x = torch.from_numpy(stack3[None].copy()).float()
    x = Fn.interpolate(x, size=(224, 224), mode="bilinear", align_corners=False)
    with torch.no_grad(): return cnn()(x)[0].numpy()

def features(raw, prob, det):
    """Image-only features (no clinical data, no masks), so the same code runs on AIIMS."""
    zn = np.stack([z_norm(c) for c in raw]); Z, H, W = prob.shape
    c = prob.copy(); c[:, :48] = 0; c[:, 208:] = 0; c[:, :, :48] = 0; c[:, :, 208:] = 0    # hotspot must lie in the central 80 mm
    z, r, q = np.unravel_index(np.argmax(c), c.shape)
    zs = [max(0, min(Z - 1, z + d)) for d in (-1, 0, 1)]; r0, q0 = int(np.clip(r - 32, 0, H - 64)), int(np.clip(q - 32, 0, W - 64))
    zm = [9, 10, 11]
    lesion = np.concatenate([_embed(zn[m][zs][:, r0:r0 + 64, q0:q0 + 64]) for m in range(3)])      # 64x64 px = 32 mm around hotspot
    gland = np.concatenate([_embed(zn[m][zm][:, 64:192, 64:192]) for m in range(3)])               # central 64 mm, middle slices
    adc_raw = raw[1]; hb = zn[2]
    hand = dict(p_max=float(prob.max()), p_top100=float(np.sort(prob.ravel())[-100:].mean()), det_max=float(det.max()),
                det_vox=int((det > 0).sum()), n_cand=int(len(np.unique(det[det > 0]))),
                adc_hot=float(adc_raw[z, max(0, r - 2):r + 3, max(0, q - 2):q + 3].mean()),
                adc_p10_centre=float(np.percentile(adc_raw[:, 64:192, 64:192], 10)),
                hbv_hot=float(hb[z, max(0, r - 2):r + 3, max(0, q - 2):q + 3].mean()), hot_z=int(z), hot_r=int(r), hot_c=int(q))
    return lesion.astype(np.float32), gland.astype(np.float32), hand

def prob_to_original(prob, t2_image):
    """Map the 20x256x256 likelihood back onto the original T2 voxel grid (same steps as the official process.py)."""
    from picai_prep.preprocessing import crop_or_pad, resample_img
    sp = IMG_SPEC["spacing"]
    resamp_shape = sitk.GetArrayFromImage(resample_img(t2_image, out_spacing=sp)).shape
    img = sitk.GetImageFromArray(crop_or_pad(prob, size=resamp_shape)); img.SetSpacing(list(reversed(sp)))
    img = resample_img(img, out_spacing=list(reversed(t2_image.GetSpacing())))
    return crop_or_pad(sitk.GetArrayFromImage(img), size=sitk.GetArrayFromImage(t2_image).shape)
