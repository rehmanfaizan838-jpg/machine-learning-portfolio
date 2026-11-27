# Trains 3 models for Practical 8 (problem 5: confusable classes) and saves weights + test predictions.
import os, json, time, numpy as np, torch, torch.nn as nn, torch.nn.functional as Fn
from sklearn.model_selection import GroupShuffleSplit
from sklearn.metrics import confusion_matrix
torch.manual_seed(0); np.random.seed(0); torch.set_num_threads(8)
C="/workspace/gtsrb_data/cache"; OUT=os.environ.get("P8_OUT","results"); os.makedirs(OUT, exist_ok=True)
TR=np.load(f"{C}/train.npz"); TE=np.load(f"{C}/test.npz")
ytr, yte, grp = TR["y"], TE["y"], TR["track"]
tr_idx, va_idx = next(GroupShuffleSplit(1, test_size=0.1, random_state=0).split(ytr, ytr, grp))
assert not set(grp[tr_idx]) & set(grp[va_idx])
MEAN=np.array([0.34,0.31,0.32],np.float32); STD=np.array([0.27,0.26,0.27],np.float32)
def tens(x): return torch.from_numpy(((x.astype(np.float32)/255-MEAN)/STD).transpose(0,3,1,2).copy())
class Net(nn.Module):
    def __init__(s, n=43):
        super().__init__()
        def blk(i,o): return nn.Sequential(nn.Conv2d(i,o,3,padding=1,bias=False), nn.BatchNorm2d(o), nn.ReLU(inplace=True))
        s.f=nn.Sequential(blk(3,32),blk(32,32),nn.MaxPool2d(2), blk(32,64),blk(64,64),nn.MaxPool2d(2), blk(64,128),blk(128,128),nn.MaxPool2d(2), nn.AdaptiveAvgPool2d(2))
        s.h=nn.Sequential(nn.Flatten(), nn.Dropout(0.3), nn.Linear(512,256), nn.ReLU(inplace=True), nn.Dropout(0.3), nn.Linear(256,n))
    def forward(s,x): return s.h(s.f(x))
def augment(x):
    # small shifts (pad+random crop) and brightness/contrast jitter; NO horizontal flip (it changes meaning, e.g. keep-left vs keep-right)
    B,_,H,W=x.shape; p=F=3
    x=Fn.pad(x,(p,p,p,p),mode="replicate"); i,j=np.random.randint(0,2*p+1,2); x=x[:,:,i:i+H,j:j+W]
    return x*torch.empty(B,1,1,1).uniform_(0.8,1.2)+torch.empty(B,1,1,1).uniform_(-0.2,0.2)
def predict(m,X,bs=1024):
    m.eval(); out=[]
    with torch.no_grad():
        for i in range(0,len(X),bs): out.append(Fn.softmax(m(X[i:i+bs]),1))
    return torch.cat(out).numpy()
def top_pairs(cm,k=10):
    c=cm.copy(); np.fill_diagonal(c,0); idx=np.dstack(np.unravel_index(np.argsort(-c.ravel()),c.shape))[0][:k]
    return [(int(a),int(b),int(c[a,b])) for a,b in idx]
def train(name, key, epochs=8, hnm=False):
    Xtr, Xva, Xte = tens(TR[key][tr_idx]), tens(TR[key][va_idx]), tens(TE[key])
    y=torch.from_numpy(ytr[tr_idx]).long(); m=Net(); opt=torch.optim.AdamW(m.parameters(),2e-3,weight_decay=1e-4)
    sched=torch.optim.lr_scheduler.OneCycleLR(opt,3e-3,total_steps=epochs*((len(y)+127)//128))
    w=np.ones(len(y)); log=[]; t0=time.time()
    for ep in range(epochs):
        m.train(); perm=torch.from_numpy(np.random.choice(len(y),len(y),p=w/w.sum()))   # weighted sampling = hard-negative mining when w != 1
        for i in range(0,len(perm),128):
            b=perm[i:i+128]; loss=Fn.cross_entropy(m(augment(Xtr[b])),y[b],label_smoothing=0.05)
            opt.zero_grad(); loss.backward(); opt.step(); sched.step()
        pv=predict(m,Xva); va=(pv.argmax(1)==ytr[va_idx]).mean()
        if hnm and ep>=1:
            # mine: classes involved in the top confused pairs on the TRAIN set get 3x sampling weight
            ptr=predict(m,Xtr).argmax(1); cmt=confusion_matrix(ytr[tr_idx],ptr,labels=range(43))
            hard=set(); [hard.update([a,b]) for a,b,n in top_pairs(cmt,8) if n>0]
            w=np.where(np.isin(ytr[tr_idx],list(hard)),3.0,1.0)
            # and every misclassified training sample gets 5x
            w[ptr!=ytr[tr_idx]]=5.0
        log.append(dict(epoch=ep+1,val_acc=float(va),time_s=round(time.time()-t0,1))); print(name,log[-1],flush=True)
    pte=predict(m,Xte); m.eval()
    x1=Xte[:1000]; t=time.time()
    with torch.no_grad():
        for i in range(0,1000,1): m(x1[i:i+1])
    fps=1000/(time.time()-t)
    torch.save(m.state_dict(),f"{OUT}/{name}.pt")
    np.save(f"{OUT}/{name}_test_proba.npy",pte.astype(np.float16))
    json.dump(dict(name=name,input=key,epochs=epochs,hnm=hnm,log=log,test_acc=float((pte.argmax(1)==yte).mean()),
                   fps_batch1_cpu=round(fps,1),params=sum(p.numel() for p in m.parameters())),open(f"{OUT}/{name}.json","w"),indent=1)
    print(name,"TEST acc",(pte.argmax(1)==yte).mean(),"fps",fps,flush=True)
np.save(f"{OUT}/test_labels.npy",yte)
train("A_full32_baseline","full32")
train("B_roi48","roi48")
train("C_roi48_hnm","roi48",hnm=True)
