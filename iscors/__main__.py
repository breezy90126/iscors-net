"""Command line.

    python -m iscors run --out iscors_out                 # whole chain (GPU if available, else CPU)
    python -m iscors run --cpu --quick --out smoke        # ~10 min smoke run on the CPU path
    python -m iscors run --video COBRI_rarw_video.tif     # a local movie instead of the Zenodo download
    python -m iscors run --steps load,qtest_real,ddm      # some steps only (setup is always run)
    python -m iscors verify-t4                            # T4 numbers from the saved band curves (CPU, ~1 min)
"""
import argparse
import sys

STEPS = ('controls', 'qtest_sim', 'load', 'qtest_real', 'whole_pd', 'wiener', 'ddm')
NEEDS_MOVIE = ('qtest_real', 'whole_pd', 'wiener', 'ddm')
NEEDS_B = ('wiener',)


def main(argv=None):
    ap = argparse.ArgumentParser(prog='python -m iscors')
    sub = ap.add_subparsers(dest='cmd', required=True)
    r = sub.add_parser('run', help='run the analysis chain')
    r.add_argument('--out', default='iscors_out')
    r.add_argument('--cpu', action='store_true', help='force the CPU (numpy) path')
    r.add_argument('--quick', action='store_true', help='fewer seeds / smaller synthetic movies')
    r.add_argument('--video', default='', help='local COBRI tif (default: download the Zenodo zip)')
    r.add_argument('--data-zip', default=None, help='where to download / find the Zenodo zip')
    r.add_argument('--steps', default=','.join(STEPS), help='comma list from: ' + ','.join(STEPS))
    r.add_argument('--no-movies', action='store_true', help='Wiener maps only, no mp4/gif')
    r.add_argument('--procs', type=int, default=0)
    v = sub.add_parser('verify-t4', help='reproduce the T4 run numbers from its saved band curves')
    v.add_argument('--ref', default=None)
    v.add_argument('--out', default='verify_t4_out')
    a = ap.parse_args(argv)

    if a.cmd == 'verify-t4':
        from .verify import REF, verify_t4
        ok, _ = verify_t4(a.ref or REF, a.out)
        return 0 if ok else 1

    from .pipeline import Config, Run
    steps = [s for s in a.steps.split(',') if s]
    bad = [s for s in steps if s not in STEPS]
    if bad:
        ap.error(f'unknown steps {bad}')
    if any(s in NEEDS_MOVIE for s in steps) and 'load' not in steps:
        steps.insert(0, 'load')
    if any(s in NEEDS_B for s in steps) and 'qtest_real' not in steps:
        steps.insert(steps.index('wiener'), 'qtest_real')
    steps = [s for s in STEPS if s in steps]
    kw = dict(out_dir=a.out, use_gpu=not a.cpu, quick=a.quick, video_path=a.video, procs=a.procs,
              make_movies=not a.no_movies)
    if a.data_zip:
        kw['data_zip'] = a.data_zip
    Run(Config(**kw)).run_all(steps)
    return 0


if __name__ == '__main__':
    sys.exit(main())
