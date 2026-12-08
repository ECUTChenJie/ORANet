"""GF-5B/Sentinel-2 no-reference metrics for float32 CHW cubes."""
import argparse
import json
from pathlib import Path
import cv2
import numpy as np


def degrade(hwc):
    height, width = hwc.shape[:2]
    return cv2.resize(cv2.GaussianBlur(hwc, (7, 7), 2), (width // 4, height // 4))


def q_block(a, b):
    """All channel-pair Qs for two arrays of aligned flattened 32x32 blocks."""
    mu_a = a.mean(axis=1)
    mu_b = b.mean(axis=1)
    a = a-mu_a[:,None]
    b = b-mu_b[:,None]
    va = np.einsum('ij,ij->i',a,a)/a.shape[1]
    vb = np.einsum('ij,ij->i',b,b)/b.shape[1]
    covariance = (a @ b.T)/a.shape[1]
    mean_denominator = mu_a[:,None]**2 + mu_b[None,:]**2
    variance_denominator = va[:,None] + vb[None,:]
    luminance = np.divide(2*mu_a[:,None]*mu_b[None,:],mean_denominator,
                          out=np.ones_like(covariance),where=mean_denominator!=0)
    contrast_structure = np.divide(2*covariance,variance_denominator,
                                   out=np.ones_like(covariance),where=variance_denominator!=0)
    return luminance*contrast_structure


def q_grid(a,b):
    """Combine 32x32 window Qs into the full region and its 4x4 grid."""
    assert a.shape[1:]==b.shape[1:] and a.shape[1]==a.shape[2] and a.shape[1]%128==0
    size = a.shape[1]
    result = np.zeros((4,4,a.shape[0],b.shape[0]),dtype=np.float64)
    side = size//4
    for y in range(0,size,32):
        for x in range(0,size,32):
            left = a[:,y:y+32,x:x+32].reshape(a.shape[0],1024).astype(np.float64)
            right = b[:,y:y+32,x:x+32].reshape(b.shape[0],1024).astype(np.float64)
            result[y//side,x//side] += q_block(left,right)
    return result/(side//32)**2


def degrade_blocks(cube):
    size = cube.shape[1]
    result = np.empty((cube.shape[0],size//4,size//4),dtype=np.float32)
    for y in range(0,size,128):
        for x in range(0,size,128):
            patch = np.ascontiguousarray(cube[:,y:y+128,x:x+128].transpose(1,2,0))
            result[:,y//4:y//4+32,x//4:x//4+32] = degrade(patch).transpose(2,0,1)
    return result


def measure(fused, lr, msi, R):
    assert fused.shape == (141,2048,2048) and lr.shape == (141,512,512)
    assert msi.shape == (4,2048,2048) and R.shape == (4,141)
    degraded_fused = degrade_blocks(fused)
    down_msi = degrade_blocks(msi)
    q_h = q_grid(fused,fused)
    q_l = q_grid(lr,lr)
    q_hm = q_grid(fused,msi)
    q_lm = q_grid(lr,down_msi)
    spatial_e = np.zeros((4,4))
    spatial_n = np.zeros((4,4))
    spectral_e = np.zeros((4,4))
    spectral_n = np.zeros((4,4))
    for i,j in np.ndindex(4,4):
        y,x = i*128,j*128
        l = lr[:,y:y+128,x:x+128].astype(np.float64)
        d = degraded_fused[:,y:y+128,x:x+128].astype(np.float64)
        spatial_e[i,j], spatial_n[i,j] = np.sum((d-l)**2),np.sum(l*l)
        for k in range(0,512,64):
            window = (slice(None),slice(4*y+k,4*y+k+64),slice(4*x,4*x+512))
            m = msi[window].astype(np.float64)
            rf = (R @ fused[window].reshape(141,-1).astype(np.float64)).reshape(m.shape)
            spectral_e[i,j] += np.sum((rf-m)**2)
            spectral_n[i,j] += np.sum(m*m)
    upper = np.triu_indices(141,k=1)
    assert len(upper[0])==9870
    def row(h,l,hm,lm,ae,an,re,rn):
        dl = float(np.mean(abs(h-l)[upper]))
        ds = float(np.mean(abs(hm-lm)))
        return dict(QNR=(1-dl)*(1-ds),D_lambda=dl,D_s=ds,spatial_relative=float(np.sqrt(ae/an)),
                    spectral_relative=float(np.sqrt(re/rn)))
    blocks = [row(q_h[i,j],q_l[i,j],q_hm[i,j],q_lm[i,j],spatial_e[i,j],spatial_n[i,j],spectral_e[i,j],spectral_n[i,j]) for i,j in np.ndindex(4,4)]
    whole = row(*(q.mean(axis=(0,1)) for q in (q_h,q_l,q_hm,q_lm)),spatial_e.sum(),spatial_n.sum(),spectral_e.sum(),spectral_n.sum())
    return dict(whole=whole,blocks=blocks,mean={k:float(np.mean([b[k] for b in blocks])) for k in whole},
                sample_sd={k:float(np.std([b[k] for b in blocks],ddof=1)) for k in whole},
                degenerate_Q_rule='A zero denominator makes only that factor 1 (equal constants/zero means); other factor retained.',
                unit='0–255 float32 inputs, float64 metric accumulation')


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ('fused','lr','msi','response','out'):
        parser.add_argument('--'+key,required=True,type=Path)
    args = parser.parse_args()
    fused,lr,msi,R = (np.load(getattr(args,k),mmap_mode='r',allow_pickle=False) for k in ('fused','lr','msi','response'))
    if fused.shape==(2048,2048,141):
        fused = fused.transpose(2,0,1)
    report = measure(fused,lr,msi,R)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("x", encoding="utf-8") as stream:
        json.dump(report, stream, indent=2, allow_nan=False)
        stream.write("\n")
