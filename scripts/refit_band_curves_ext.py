"""Refit a saved band_curves.npz (from iscors_twostage_q_test.ipynb) with the base models plus two
extensions: two populations with an extra q-independent rate (Gamma = D q^2 + k), and two populations
with Gamma ~ q^nu (shared nu).   python scripts/refit_band_curves_ext.py band_curves.npz out.json"""
import sys, numpy as np, math
import os; sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
import utils.twostage as ts, utils.ipsf_kernel as ik
d=np.load(sys.argv[1])
taus=tuple(int(t) for t in d['taus']); dt=2e-4; px=42e-9
BANDS=[('all',None,None),('q5.5',5.5,1.0),('q7.5',7.5,1.0),('q9.5',9.5,1.0),('q11.5',11.5,1.0)]
stack=ik.scalar_ipsf_stack([z*1e-9 for z in (-300,-150,0,150,300)],n_pix=256,pixel_size=px,wavelength=660e-9,NA=1.49,n_medium=1.38,geometry='transmission')
q2,S=ik.ipsf_spectrum(stack,px,bin_factor=2)
P={n:ts.Pipe(taus,3500,dt,a,b,hp_W=1501) for n,a,b in ts.band_spectra(q2,S,BANDS,4.0,84e-9)}
names=['q5.5','q7.5','q9.5','q11.5']
gs=[d[f'{n}_g'] for n in names]; sg=[d[f'{n}_sig'] for n in names]
c=ts.compare_models([P[n] for n in names],gs,sg,kinds=ts.FIT_MODELS+ts.EXT_MODELS,procs=4)
import json
json.dump({k:dict(text=v['text'],dBIC=v['dBIC_vs_twopop'],chi2=v['chi2'],rms=v['rms_over_noise']) for k,v in c['fits'].items()},open(sys.argv[2] if len(sys.argv) > 2 else 'ext_fits.json','w'),indent=1)
