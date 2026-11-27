import numpy as np
TE=np.load("/workspace/gtsrb_data/cache/test.npz"); y=TE["y"]; rng=np.random.default_rng(0)
idx=np.sort(np.concatenate([rng.choice(np.where(y==c)[0],min(15,(y==c).sum()),replace=False) for c in range(43)]))
np.savez_compressed("results/test_sample.npz", idx=idx, full32=TE["full32"][idx], roi48=TE["roi48"][idx], y=y[idx])
print(len(idx))
