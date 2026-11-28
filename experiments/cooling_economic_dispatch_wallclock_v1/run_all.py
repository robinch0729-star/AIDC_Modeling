"""Run the complete three-head primary comparison including the verified 40 MVA polish."""
import subprocess
import sys
from pathlib import Path

HERE=Path(__file__).resolve().parent
if __name__=='__main__':
    def run(name,*args):
        subprocess.run([sys.executable,str(HERE/name),*args],check=True)
    run('run.py','--heads','32','32.5','--cases','nominal','energy_reference')
    run('refined.py','40','nominal')
    run('run.py','--heads','40','--cases','energy_reference')
    run('comparison.py')
