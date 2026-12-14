import sys; sys.path.insert(0,'src')
import numpy as np, pandas as pd, matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
from features import movement_signal, split_executions, smooth
plt.rcParams['font.family']='Calibri'; plt.rcParams['font.size']=11
out=sys.argv[1]
INK='#1F2937'; MUTE='#6B7280'; BLUE='#1F5FA8'; ORG='#C2571A'
s=pd.read_csv('data/processed/splits.csv'); f=pd.read_csv('results/features.csv')
z=np.load('data/processed/skeletons_raw.npz',allow_pickle=True)
K={'CTK':('open_arm_angle__mean','Error1'),'ELK':('lean_max__mean','Error2'),'RTK':('shoulder_width_min__mean','Error2')}
T={'CTK':('CTK: opening the arms','arms not raised enough'),'ELK':('ELK: leaning to the side','does not lean enough'),'RTK':('RTK: turning the torso','does not turn enough')}
B=[(11,12),(11,13),(13,15),(12,14),(14,16),(11,23),(12,24),(23,24)]
fig,ax=plt.subplots(1,6,figsize=(7.2,2.1))
d=f[f.include==1].merge(s[['key','error_type']],on='key')
for i,(ex,(m,err)) in enumerate(K.items()):
    for j,y in enumerate((1,0)):
        q=d[(d.exercise==ex)&(d.y==y)&(d.split_ok==1)]
        if y==0: q=q[q.error_type==err]
        med=q[m].median(); r=q.iloc[(q[m]-med).abs().argsort().iloc[0]]
        a=z[r.key]; a=a.astype(float); p=a[...,:2]
        sg=smooth(movement_signal(a,ex))
        if ex=='ELK':
            c=(p[:,11]+p[:,12])/2-(p[:,23]+p[:,24])/2; v=np.degrees(np.arctan2(c[:,0],c[:,1])); v=smooth(np.abs(v-np.median(v)))
            t=int(np.nanargmin(np.abs(v-r[m])))
        elif ex=='RTK':
            v=p[:,11,0]-p[:,12,0]; t=int(np.argsort(v)[int(.05*len(v))])
        else: t=int(np.argsort(np.nan_to_num(sg))[int(.88*len(sg))])
        print(ex,y,r.key,m,round(r[m],2),'median',round(med,2),'frame',t,len(a))
        g=np.nanmedian(p[max(0,t-2):t+3],0); tl=np.nanmedian(np.linalg.norm((p[:,11]+p[:,12])/2-(p[:,23]+p[:,24])/2,axis=1)); g=(g-(g[23]+g[24])/2)/tl; print('torso',round(tl,2)); x=ax[2*i+j]; col=BLUE if y else ORG
        for u,w in B:
            if max(u,w)<=24 or True: x.plot(g[[u,w],0],g[[u,w],1],color=col,lw=2.6,solid_capstyle='round')
        x.plot([-.45,.45],[-.07,-.07],color='#9CA3AF',lw=4,solid_capstyle='round'); x.plot(*g[0]+np.array([0,.03]),'o',ms=17,color='white',mec=col,mew=2.6)
        x.set_xlim(-1.15,1.15); x.set_ylim(-.2,2.05); x.set_aspect('equal'); x.axis('off')
        x.set_title('Correct' if y else 'Incorrect',fontsize=10.5,color=col,fontweight='bold',pad=2)
        if not y: x.text(0,-.28,T[ex][1],ha='center',va='top',fontsize=9.5,color=MUTE)
fig.subplots_adjust(0,.12,1,.78,wspace=.02)
for i,ex in enumerate(K): fig.text((2*i+1)/6,.93,T[ex][0],ha='center',fontsize=11.5,color=INK,fontweight='bold')
fig.savefig(out+'/skeletons.png',dpi=220,facecolor='white',bbox_inches='tight',pad_inches=.03)

# results chart
L=['CTK','ELK','RTK','Average']; start=[.74,.35,.52]; start.append(round(np.mean(start),2))
S3=[('Starting point',start,'#B8BEC7'),('Final system',[.71,.84,.83,.79],'#1F5FA8')]
print(start)
fig,x=plt.subplots(figsize=(6.5,2.9)); w=.34
for k,(n,v,c) in enumerate(S3):
    b=x.bar(np.arange(4)+(k-.5)*(w+.02),v,w,color=c,label=n)
    for r,t in zip(b,v): x.text(r.get_x()+w/2,t+.015,f'{t:.2f}',ha='center',fontsize=10,color=INK)
x.axhline(.5,color=MUTE,lw=1,ls=(0,(4,3))); x.text(3.47,.5,'guessing',fontsize=9.5,color=MUTE,va='center',ha='left')
x.set_ylim(0,1.05); x.set_xticks(range(4),L); x.set_yticks([0,.25,.5,.75,1]); x.tick_params(length=0,colors=INK)
x.set_ylabel('Balanced accuracy',color=MUTE); x.set_xlim(-.5,3.45)
for k in ('top','right','left'): x.spines[k].set_visible(False)
x.spines['bottom'].set_color('#9CA3AF')
x.legend(loc='lower center',bbox_to_anchor=(.5,1.0),ncol=3,frameon=False,fontsize=10,handlelength=1.1,columnspacing=1.6)
fig.tight_layout(); fig.savefig(out+'/results.png',dpi=220,facecolor='white',bbox_inches='tight')
