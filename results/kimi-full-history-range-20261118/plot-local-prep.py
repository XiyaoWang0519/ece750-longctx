"""Plot the actual local CPU range-preparation measurements."""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('measurements', type=Path)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    measurements = json.loads(args.measurements.read_text())
    fig, ax = plt.subplots(figsize=(8.7, 3.4))
    fig.subplots_adjust(left=.18, right=.88, top=.68, bottom=.23)
    fig.text(.075,.92,'Preparing 512K history positions on a local CPU',
             fontsize=16,weight='bold')
    fig.text(.075,.82,'Per layer, after the block list is known',color='#344554')
    for y, key in enumerate(('0.0', '0.25')):
        stats = measurements['summary'][key]
        old, new = stats['old_ms'], stats['range_ms']
        ax.hlines(y,new,old,color='#c2d3dc',linewidth=2)
        ax.scatter([new,old],[y,y],color=['#146875','#7d8794'],s=42,zorder=3)
        ax.annotate(f'New  {new*1000:.1f} µs',(new,y),xytext=(8,7),
                    textcoords='offset points',color='#146875',fontsize=9)
        ax.annotate(f'Old  {old:.1f} ms',(old,y),xytext=(-7,7),
                    textcoords='offset points',ha='right',color='#4c5662',fontsize=9)
    ax.set_xscale('log')
    ax.set_xlim(.001,100)
    ax.set_ylim(1.55,-.55)
    ax.set_yticks([0,1],['CPU share 0%','CPU share 25%'])
    ax.set_xticks([.001,.01,.1,1,10,100])
    ax.xaxis.set_major_formatter(FuncFormatter(lambda x,_: f'{x:g}'))
    ax.set_xlabel('Time in milliseconds (log scale)')
    ax.grid(axis='x',color='#e6ecef')
    ax.tick_params(which='both',length=0,pad=6)
    for spine in ax.spines.values():
        spine.set_visible(False)
    fig.text(.075,.048,'Single-thread Mac test. GPU transfer and attention computation are outside this timer.',
             fontsize=8.5,color='#344554')
    fig.savefig(args.output/'local-preparation.png',dpi=200)
    fig.savefig(args.output/'local-preparation.pdf',metadata={'CreationDate':None})


if __name__=='__main__':
    main()
