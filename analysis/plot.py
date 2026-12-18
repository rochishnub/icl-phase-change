"""Render the two-panel report figure from saved probe values and restart logs."""
from summary import D, F
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter
import numpy as np
matplotlib.rcParams.update({
 'font.family':'DejaVu Sans','font.size':7.6,'axes.titleweight':'bold','axes.linewidth':0.6,
 'axes.spines.top':False,'axes.spines.right':False,'axes.edgecolor':'#8d99a4',
 'axes.labelcolor':'#283441','text.color':'#152430','xtick.color':'#36434F','ytick.color':'#36434F',
 'axes.labelsize':7.45,'xtick.labelsize':7.0,'ytick.labelsize':7.0,'xtick.major.pad':2.2,'xtick.major.size':2.1,'xtick.major.width':.5,
 'ytick.major.pad':2.7,'ytick.major.size':0,'axes.axisbelow':True,'svg.fonttype':'none',
 'pdf.fonttype':42,'ps.fonttype':42,'lines.solid_capstyle':'round','pdf.compression':6,
 'path.simplify':False,'savefig.facecolor':'white'})
fig=plt.figure(figsize=(5.49,2.00),facecolor='white')
left=fig.add_axes([.064,.212,.396,.567])
right=fig.add_axes([.582,.212,.403,.567])
title=dict(ha='center',fontsize=8.35,fontweight=620)
fig.text(.263,.928,'(a) Functional progress',**title)
fig.text(.783,.928,'(b) Loss after plateau-end restart',**title)
for ax in (left,right):
 ax.grid(True,axis='y',linewidth=.52,color='#dbe1e7')
 ax.spines['left'].set_visible(False)
blue='#17528e';orange='#c24d09';green='#007b66';other='#9e426e';dark='#384654'
xpts=np.arange(5); stages=['plateau_start','plateau_25','plateau_mid','plateau_75','plateau_end']
left.set_xlim(-.135,4.12);left.set_ylim(-.035,1.016)
left.set_xticks(xpts,['Start','25%','50%','75%','End']);left.set_yticks(np.linspace(0,1,5))
left.yaxis.set_major_formatter(PercentFormatter(1,decimals=0))
left.set_xlabel('Position in the plateau',labelpad=3.3)
def normed(k,s,i):
    return (float(F[s,i][k])-float(F['init',i][k]))/(float(F['final',i][k])-float(F['init',i][k]))
lh=[]
for k,label,c,m in [('C_balanced','C',green,'o'),('B_forced_all','B',orange,'s'),('A_prev','A',blue,'^')]:
    group=np.array([[normed(k,s,i) for s in stages] for i in range(3)])
    assert np.isfinite(group).all()
    for y in group:
        left.plot(xpts,y,lw=.50,alpha=.43,color=c)
    ln=left.plot(xpts,group.mean(axis=0),lw=1.4,c=c,label=label,marker=m,markersize=3.8,markeredgecolor='white',markeredgewidth=.4)[0]
    lh.append(ln)
right.set_ylim(-.016,.675);right.set_xlim(-.012,4.014);right.set_xticks(range(5));right.set_yticks([0,.2,.4,.6],['0','0.2','0.4','0.6'])
right.set_xlabel('Additional sequences (millions)',labelpad=3.3)
rh=[]
for g,label,c,ls in [('A','A',blue,'-'),('freeze_A','B + C',other,(0,(4,1.8))),('ABC','ABC',dark,(0,(1.2,1.15)))]:
    d=[D['plateau_end',g,i] for i in range(3)]
    x=np.array(d[0]['sequences'])/1e6
    assert all(np.array_equal(b['sequences'],d[0]['sequences']) for b in d)
    y=np.array([q['loss'] for q in d])
    for z in y:
        right.plot(x,z,color=c,alpha=.39,lw=.53)
    ln=right.plot(x,y.mean(axis=0),label=label,c=c,lw=1.45,ls=ls)[0]
    rh.append(ln)
for xx,hh in [(.263,lh),(.784,rh)]:
    fig.legend(handles=hh,loc='center',bbox_to_anchor=(xx,.853),ncol=3,frameon=False,handlelength=1.62,handletextpad=.4,columnspacing=1.1,fontsize=7.5,borderaxespad=0,borderpad=0)
fig.savefig('snapshot_results.pdf',metadata={'Title':'Functional progress and loss after a plateau-end restart','Subject':'50 classes, 15 labels, 3 seeds'})
