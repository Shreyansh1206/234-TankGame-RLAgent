import glob, json, os, sys, numpy as np, cv2
from sklearn.cluster import KMeans
mixed={16,39,43,44}; K=int(sys.argv[1])
idx=np.load("data/yt/refine_idx.npy"); rl=np.load("data/yt/refine_lab.npy"); ids=json.load(open("data/yt/cluster_ids.json"))
F=[]; 
for f in sorted(glob.glob("data/yt/thumbs/*.npz")):
    d=np.load(f); F.append(d["th"].reshape(len(d["th"]),-1).astype(np.float32)/255.0)
F=np.concatenate(F); sel=np.array([i for i,l in zip(idx,rl) if l in mixed]); print(len(sel),"samples in mixed clusters")
km=KMeans(K,n_init=3,random_state=0).fit(F[sel]); np.save("data/yt/refine2_idx.npy",sel); np.save("data/yt/refine2_lab.npy",km.labels_)
def frame(vid,t):
    c=cv2.VideoCapture(f"data/yt/raw/{vid}.mp4"); c.set(cv2.CAP_PROP_POS_MSEC,t*1000); ok,im=c.read(); c.release()
    return cv2.resize(im,(256,144)) if ok else np.zeros((144,256,3),np.uint8)
rng=np.random.default_rng(0); tiles=[]
for k in np.argsort(-np.bincount(km.labels_,minlength=K)):
    m=sel[km.labels_==k]; d=((F[m]-km.cluster_centers_[k])**2).sum(1); pair=[]
    for j,tag in ((m[np.argmin(d)],"ctr"),(rng.choice(m),"rnd")):
        im=frame(*ids[j]); txt=f"s{k} n={len(m)} {tag}"; cv2.putText(im,txt,(4,18),0,0.55,(0,0,0),4); cv2.putText(im,txt,(4,18),0,0.55,(255,255,255),1); pair.append(im)
    tiles.append(np.hstack(pair))
while len(tiles)%12: tiles.append(np.zeros_like(tiles[0]))
cv2.imwrite("data/yt/refine2.jpg",np.vstack([np.hstack(tiles[i:i+2]) for i in range(0,12,2)])); print("ok")
