"""Run EFLE experiments in separate processes with isolated output directories."""
import argparse
import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
STUDIES = {
    'sweep': ('source/twc_study.py', 'sweep'),
    'set-a': ('source/twc_v2.py', 'full'),
    'robustness': ('source/twc_v2.py', 'robustness'),
    'sensitivity': ('source/twc_v2.py', 'sensitivity'),
    'large': ('source/twc_v2.py', 'large'),
    'set-b': ('source/twc_v3.py', 'full'),
    'scaling': ('source/twc_v3.py', 'scaling'),
    'adaptive': ('run_v4.py', 'full'),
    'rician': ('run_v5.py', 'full'),
}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('study', choices=['smoke', 'all', 'analyze', *STUDIES])
    parser.add_argument('--out', type=Path, default=Path('outputs'))
    parser.add_argument('--workers', type=int, default=1, help='Use one for timing comparisons.')
    args = parser.parse_args()
    if args.workers < 1:
        parser.error('Provide at least one worker.')
    if not __debug__:
        parser.error('Run without -O to enable consistency checks.')
    env = os.environ.copy()
    for key in ('OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS', 'MKL_NUM_THREADS',
                'NUMEXPR_NUM_THREADS', 'VECLIB_MAXIMUM_THREADS', 'BLIS_NUM_THREADS'):
        env[key] = '1'
    base = args.out.resolve()
    if args.study == 'smoke':
        base = base / 'smoke'
        stages = ['sweep', 'set-a', 'set-b', 'adaptive', 'rician', 'analyze']
    elif args.study == 'all':
        stages = [*STUDIES, 'analyze']
    else:
        stages = [args.study]
    for stage in stages:
        print(f'Running {stage} in {base}', flush=True)
        if stage == 'analyze':
            cmd = [ROOT / 'analyze.py', base]
        else:
            script, profile = STUDIES[stage]
            if args.study == 'smoke':
                profile = 'smoke'
            version = {'source/twc_study.py': 'v1', 'source/twc_v2.py': 'v2',
                       'source/twc_v3.py': 'v3', 'run_v4.py': 'v4', 'run_v5.py': 'v5'}[script]
            directory = base / f'{version}_{profile}'
            cmd = [ROOT / script, '--profile', profile, '--out', directory]
            if version != 'v3':
                cmd.extend(['--workers', str(args.workers)])
            if version in ('v4', 'v5'):
                cmd.extend(['--zip', directory.with_suffix('.zip')])
        subprocess.run([sys.executable, '-B', *cmd], check=True, env=env)


if __name__ == '__main__':
    main()
