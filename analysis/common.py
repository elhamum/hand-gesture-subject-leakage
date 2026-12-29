"""Shared helpers. Paths come from environment variables, see README.md."""
import glob,io,os,pickle,zipfile,h5py,numpy as np,pandas as pd
WEBCAM_DIR=os.environ.get('WEBCAM_DIR','data/external')   # external landmark CSVs (on request)
MODEL_DIR=os.environ.get('MODEL_DIR','models')            # FNN_seed0.keras and SVM_seed0.pkl from the main notebook
OUT_DIR=os.environ.get('OUT_DIR','output'); os.makedirs(OUT_DIR,exist_ok=True)
G=["call","dislike","fist","like","mute","ok","one","palm","peace","rock"]
def web():
    fs=sorted(glob.glob(os.path.join(WEBCAM_DIR,'*.csv')))
    if not fs: raise SystemExit(f'No external landmark CSVs in {WEBCAM_DIR} (see README.md)')
    d=pd.concat([pd.read_csv(f) for f in fs],ignore_index=True)
    t=lambda c:c.astype(str).str.strip().str.lower().isin(['true','1','1.0','yes'])
    det=t(d.detected); has=d.accepted.notna()&(d.accepted.astype(str).str.strip()!='')
    d=d[np.where(has,t(d.accepted),det)&d.x0.notna()].reset_index(drop=True)
    P=np.stack([d[[f'{a}{i}' for a in 'xyz']].to_numpy(float) for i in range(21)],1)
    return d,P
def feat(P):
    X=P[:,:,:2]-P[:,:1,:2]; m=np.abs(X).reshape(len(X),-1).max(1); return (X/m[:,None,None]).reshape(len(X),-1).astype(np.float32)
def fnn():
    f=h5py.File(io.BytesIO(zipfile.ZipFile(os.path.join(MODEL_DIR,'FNN_seed0.keras')).read('model.weights.h5')),'r'); W=[]
    f.visititems(lambda n,o: W.append((n,o[()])) if isinstance(o,h5py.Dataset) and n.startswith('layers') else None)
    W=dict(W); L=sorted({n.rsplit('/',1)[0] for n in W}, key=lambda s:(len(s),s))
    L=[(W[l+'/0'],W[l+'/1']) for l in L if l+'/0' in W and W[l+'/0'].ndim==2]
    L=sorted(L,key=lambda w:-w[0].shape[1]);
    def p(X):
        for i,(w,b) in enumerate(L):
            X=X@w+b
            if i<2: X=np.maximum(X,0)
        e=np.exp(X-X.max(1,keepdims=True)); return e/e.sum(1,keepdims=True)
    return p
def svm(): return pickle.load(open(os.path.join(MODEL_DIR,'SVM_seed0.pkl'),'rb'))
# geometry, in pixel units so that image proportions are respected
def px(P,w,h): Q=P[:,:,:2].copy(); Q[...,0]*=w[:,None]; Q[...,1]*=h[:,None]; return Q
def rot(Q,deg):  # about the wrist, + = clockwise on screen (y down)
    t=np.deg2rad(deg);c,s=np.cos(t),np.sin(t);C=Q-Q[:,:1];return np.stack([c*C[...,0]-s*C[...,1],s*C[...,0]+c*C[...,1]],-1)
def ang(X,a,b): v=X[:,b]-X[:,a]; return np.degrees(np.arctan2(v[:,0],-v[:,1])) # 0=up, + = to image right
