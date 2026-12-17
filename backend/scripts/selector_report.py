"""Run after scripts.evaluate_selector from the backend directory."""
import json
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scripts.evaluate_selector import (pd, np, OUT, DATASETS, load_mask, load_working_image,
                                       segment_vessels, extract_roi, METHODS, METRICS, choose)

r = pd.read_csv(OUT/'runs.csv')
n = pd.read_csv(OUT/'native.csv').set_index('image')
k = ['image','condition','level']
assert len(r)==560 and not r.duplicated(k+['method']).any()
a = r[r.method=='adaptive']
f = r[r.method!='adaptive']
m = a.merge(f,left_on=k+['selected'],right_on=k+['method'])
assert len(m)==140
for col in METRICS+['TP','FP','TN','FN']:
    assert (m[col+'_x']==m[col+'_y']).all()
old = OUT.parent/'quality'/'quality_per_image.csv'
if old.exists():
    b=f.merge(pd.read_csv(old),on=k+['method'],validate='1:1')
    assert len(b)==420
    for col in ['dice','density']:
        print(col,abs(b[col+'_x']-b[col+'_y']).max())
        np.testing.assert_allclose(b[col+'_x'],b[col+'_y'],atol=1e-10)
for d in json.loads((OUT/'protocol.json').read_text())['folds']:
    dev=n.loc[d['development']]
    assert len(dev)==16 and set(n.index[n.fold==d['fold']])==set(d['test'])==set(n.index)-set(dev.index)
    assert dev[list(METHODS)].mean().idxmax()=='clahe'
    np.testing.assert_allclose([d['q25'],d['q75'],d['median_light']],
                               [*dev.local_contrast.quantile([.25,.75]),dev.illumination.median()])
    for _, row in a[a.fold==d['fold']].iterrows():
        assert choose(row,d)[0]==row.selected
n['best_observed']=n[list(METHODS)].idxmax(axis=1)
n['ceiling']=n[list(METHODS)].max(axis=1)
n.to_csv(OUT/'hindsight.csv')
print(n.ceiling.mean(),n.best_observed.value_counts())
groups=n.groupby('reason')[['none','he','clahe','adaptive','delta']].mean()
groups['count']=n.groupby('reason').size()
print(groups.round(4).to_string())
groups.to_csv(OUT/'groups.csv')
counts=pd.crosstab([a.condition,a.level],a.selected)
print(counts)
counts.to_csv(OUT/'frequencies.csv')
print(a[a.image.eq('im0239') & a.condition.eq('original')][['precision','recall']])
plt.rcParams.update({'font.size':9,'axes.spines.top':False,'axes.spines.right':False})
fig,ax=plt.subplots(1,2,figsize=(7,2.65),layout='constrained')
for method,color,marker in zip(['clahe','he','none'],['#16658a','#aa4422','#423469'],['o','s','^']):
    z=n[n.selected==method]
    ax[0].scatter(z.local_contrast,z.adaptive,c=color,marker=marker,label=method.upper()+' ('+str(len(z))+')')
ax[0].legend(fontsize=7,frameon=False)
ax[0].set(xlabel='Mean local SD (0 to 1 scale)',ylabel='Selector F1')
x=np.arange(20)
ax[1].vlines(x,n.delta,0,color='#aa4422')
ax[1].scatter(x,n.delta,c=np.where(n.delta==0,'#16658a','#aa4422'),s=16)
ax[1].set(xticks=x,xticklabels=[i[2:] for i in n.index],xlabel='STARE image number',ylabel='Selector F1 minus CLAHE F1',ylim=(-.19,.015))
ax[1].tick_params(axis='x',rotation=90,labelsize=7)
fig.savefig(OUT/'paired.png',dpi=400)
rec=DATASETS['stare'].records()['im0239']
rgb=load_working_image(rec.path).rgb
roi=extract_roi(rgb)
ref=load_mask(rec.annotations['vessel_ah'],roi.valid.shape)
fig,axes=plt.subplots(2,4,figsize=(7,3.35),layout='constrained')
def panel(ax,img,label):
    ax.imshow(img[130:470,175:525],cmap='gray',vmin=0,vmax=1 if img.dtype==bool else 255,interpolation='nearest')
    ax.set_title(label,fontsize=9)
    ax.axis('off')
panel(axes[0,0],rgb,'STARE im0239')
panel(axes[1,0],ref,'AH reference')
for j,method in enumerate(METHODS,1):
    v=segment_vessels(rgb,roi.valid,int(roi.mask.sum()),enhancement=method)
    panel(axes[0,j],v.intermediates['enhanced'],['Green','HE = selector','CLAHE'][j-1])
    panel(axes[1,j],v.mask,'F1 %.3f'%n.loc['im0239',method])
fig.savefig(OUT/'case.png',dpi=400)
print('Checks passed')
