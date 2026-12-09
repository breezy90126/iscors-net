"""Zenodo iSCORS COBRI movie (Hsiao et al. 2024, record 11182995) and the nucleus mask."""
import os
import shutil
import subprocess
import urllib.request
import zipfile

import numpy as np

DATA_URL = 'https://zenodo.org/records/11182995/files/iSCORS_map_analysis.zip?download=1'
VIDEO_FNAME = 'COBRI_rarw_video.tif'


def fetch_zip(local_zip, cache_zip=None, url=DATA_URL, log=print):
    """Path of the data zip: `cache_zip` if it exists (e.g. on Google Drive), else download to
    `local_zip` (and copy it to `cache_zip` for next time)."""
    if cache_zip and os.path.exists(cache_zip):
        log('zip (cache):', cache_zip)
        return cache_zip
    if not os.path.exists(local_zip):
        log('downloading', url)
        os.makedirs(os.path.dirname(os.path.abspath(local_zip)), exist_ok=True)
        try:
            subprocess.run(['wget', '-q', '--show-progress', '-O', local_zip, url], check=True)
        except (FileNotFoundError, subprocess.CalledProcessError):
            urllib.request.urlretrieve(url, local_zip)
    if cache_zip:
        try:
            os.makedirs(os.path.dirname(cache_zip), exist_ok=True)
            shutil.copy(local_zip, cache_zip)
            log('copied to cache for next time:', cache_zip)
        except Exception as e:                                       # noqa: BLE001
            log('could not copy to cache:', e)
    return local_zip


def find_video(zip_path, extract_dir, fname=VIDEO_FNAME, log=print):
    """Extract `fname` (or the largest tif in the zip) once; returns its path."""
    def _find(root, name):
        for dp, _, fs in os.walk(root):
            if name in fs:
                return os.path.join(dp, name)
    os.makedirs(extract_dir, exist_ok=True)
    with zipfile.ZipFile(zip_path) as z:
        infos = sorted(z.infolist(), key=lambda x: -x.file_size)
        names = [os.path.basename(x.filename) for x in infos]
        if fname not in names:
            tifs = [os.path.basename(x.filename) for x in infos if x.filename.lower().endswith(('.tif', '.tiff'))]
            log(f'{fname!r} not in zip -> largest tif {tifs[0]!r}')
            fname = tifs[0]
        vp = _find(extract_dir, fname)
        if not vp:
            z.extract(next(x for x in infos if os.path.basename(x.filename) == fname), extract_dir)
            vp = _find(extract_dir, fname)
    return vp


def load_video(path, n_frames, bin_factor, start_frame=0, log=print):
    """(n_frames, H/b, W/b) float32 movie, b x b binned, read in 100-frame chunks."""
    import tifffile
    H0, W0 = tifffile.imread(path, key=0).shape
    Hb, Wb = H0 // bin_factor, W0 // bin_factor
    raw = np.empty((n_frames, Hb, Wb), np.float32)
    for s in range(0, n_frames, 100):
        e = min(s + 100, n_frames)
        ch = tifffile.imread(path, key=range(start_frame + s, start_frame + e)).astype(np.float32)
        raw[s:e] = ch[:, :Hb * bin_factor, :Wb * bin_factor].reshape(e - s, Hb, bin_factor, Wb, bin_factor).mean((2, 4))
    log(f'[load] {os.path.basename(path)}: frames [{start_frame},{start_frame + n_frames})  binned {raw.shape}')
    return raw


def load_mask(mask_path, shape):
    """Nucleus mask resized to `shape`: the label that touches the image border least."""
    import tifffile
    from scipy.ndimage import zoom
    mk = np.asarray(tifffile.imread(mask_path)).squeeze()
    if mk.ndim == 3:
        mk = mk[..., 0]
    if mk.shape != shape:
        mk = zoom(mk, (shape[0] / mk.shape[0], shape[1] / mk.shape[1]), order=0)
    bd = np.zeros(shape, bool); bd[0, :] = bd[-1, :] = bd[:, 0] = bd[:, -1] = True
    return mk == min(np.unique(mk), key=lambda z: (mk[bd] == z).mean())
