"""Run one umbrella window in a self-contained Slurm result directory."""
from pathlib import Path
import fcntl
import json
import os
import shutil
import signal
import subprocess
import sys
import traceback
from datetime import datetime


def finish(run, result, state, code):
    (result/'job_status.json').write_text(json.dumps(dict(job_id=result.name,state=state,exit_code=code),indent=2)+'\n')
    with (run/'others/results.lock').open('w') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        numbers=[int(p.name.split('_')[0]) for p in (run/'results').iterdir() if '_' in p.name and p.name.split('_')[0].isdigit()]
        target=result.with_name(f'{max(numbers,default=0)+1}_LIG_{state.lower()}')
        result.rename(target)
    return target


def main():
    run=Path(__file__).resolve().parents[1]
    job=os.environ.get('SLURM_JOB_ID', datetime.now().strftime('%Y%m%d%H%M%S%f'))
    if not job.isdigit(): raise ValueError('Invalid Slurm job ID')
    result=run/'results'/job
    result.mkdir(exist_ok=False)
    for name in ['run_MC.py','MC.py','OPLS_LJ.py','submit.sbatch']:
        shutil.copy2(run/name,result/name)
    shutil.copytree(run/'ffdir',result/'ffdir')
    shutil.copytree(run/'others',result/'others',ignore=shutil.ignore_patterns('*.lock','__pycache__'))
    log=(result/'slurm.out').open('w',buffering=1)
    os.dup2(log.fileno(),1); os.dup2(log.fileno(),2)
    print(f'Slurm job ID: {job}\nInput directory: {run}\nWorking directory: {result}',flush=True)
    env=os.environ.copy()
    env['MPLBACKEND']='Agg'
    env['MPLCONFIGDIR']=str(result/'others/matplotlib')
    env['LIG_FIGURES_DIR']=str(run/'figures')
    env['LIG_JOB_ID']=job
    process=None
    interrupted=[]
    def stop(signum,frame):
        interrupted.append(signum)
        if process is not None: process.terminate()
    signal.signal(signal.SIGTERM,stop)
    signal.signal(signal.SIGINT,stop)
    code=1
    try:
        with (result/'sim.out').open('w') as output:
            process=subprocess.Popen([sys.executable,'-u','run_MC.py'],cwd=result,env=env,stdout=output,stderr=log)
            code=process.wait()
        if interrupted: code=128+interrupted[-1]
    except Exception:
        traceback.print_exc()
    for plot in result.glob('*.png'):
        shutil.move(str(plot), str(run/'figures'/f'{job}_{plot.name}'))
    state='completed' if code==0 else 'failed'
    print(f'Finished: {state}; exit code: {code}',flush=True)
    destination=finish(run,result,state,code)
    print(f'Results: {destination}',flush=True)
    return code


if __name__=='__main__': sys.exit(main())
