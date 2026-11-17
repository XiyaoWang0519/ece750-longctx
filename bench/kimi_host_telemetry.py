"""Low-rate host counters for diagnosing long profiling runs; no perf/CUPTI."""
import argparse
import json
import os
from pathlib import Path
import time


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--output',type=Path,required=True)
    p.add_argument('--stop-file',type=Path,required=True);p.add_argument('--interval',type=float,default=5)
    p.add_argument('--duration',type=float,default=172800);a=p.parse_args()
    os.sched_setaffinity(0,{max(os.sched_getaffinity(0))})
    print(os.getpid(),flush=True);deadline=time.monotonic()+a.duration
    with a.output.open('x') as f:
        def emit(row):f.write(json.dumps(dict(time=time.time(),**row))+'\n');f.flush()
        emit(dict(event='started',pid=os.getpid(),affinity=sorted(os.sched_getaffinity(0)),interval_seconds=a.interval))
        while time.monotonic()<deadline and not a.stop_file.exists():
            stat={}
            for line in Path('/proc/stat').read_text().splitlines():
                fields=line.split()
                if fields[0].startswith('cpu'):stat[fields[0]]=list(map(int,fields[1:]))
            mem={}
            for line in Path('/proc/meminfo').read_text().splitlines():
                k,v=line.split(':',1)
                if k in ('MemAvailable','SwapFree','SwapTotal','Shmem'):mem[k+'_kB']=int(v.split()[0])
            freq={}
            for cpu in Path('/sys/devices/system/cpu').glob('cpu[0-9]*'):
                path=cpu/'cpufreq/scaling_cur_freq'
                if path.exists():freq[cpu.name]=int(path.read_text())
            pressure=Path('/proc/pressure/cpu')
            emit(dict(event='sample',loadavg=Path('/proc/loadavg').read_text().strip(),cpu_ticks=stat,
                      memory=mem,cpu_frequency_kHz=freq,cpu_pressure=pressure.read_text().strip() if pressure.exists() else None))
            time.sleep(a.interval)
        emit(dict(event='stopped',requested=a.stop_file.exists()))


if __name__=='__main__':main()
