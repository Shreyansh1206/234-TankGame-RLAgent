import cv2, json, numpy as np, sys
d=sys.argv[1]; l=json.load(open(d+'/log.json')); T=np.array(l['frames'])
OFF={'R0':0,'R1':280,'R2':560}
def count(im,y0):
    c=0
    for k in range(5):
        y=y0+27+k*28; p=im[y-5:y+5,215:245].reshape(-1,3).astype(int)   # BGR
        lit=((p[:,2]>190)&(p[:,1]>90)).mean()>0.25
        c+=lit
    return c
rows=[]
for i,t in enumerate(T):
    im=cv2.imread(f'{d}/f{i:04d}.jpg'); rows.append([count(im,OFF[k]-5) for k in OFF])
rows=np.array(rows); json.dump(dict(t=T.tolist(),ammo=rows.tolist(),events=l['events']),open(d+'/ammo.json','w'))
for j,k in enumerate(OFF):
    ch=[(round(T[i],2),int(rows[i-1,j]),int(rows[i,j])) for i in range(1,len(T)) if rows[i,j]!=rows[i-1,j]]
    print(k,ch)
print(l['events'][:6])
