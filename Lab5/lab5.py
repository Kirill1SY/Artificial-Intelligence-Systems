from pathlib import Path
import sys
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

folder = Path(__file__).resolve().parent
plt.rcParams.update({'font.size': 11, 'axes.spines.top': False, 'axes.spines.right': False})

def save(fig, name):
    fig.tight_layout()
    fig.savefig(folder / name, dpi=180, bbox_inches='tight')

import io
from zipfile import ZipFile

def source(filename):
    # Чтение исходного файла напрямую или из архива UCI без распаковки.
    for directory in [folder, folder.parent, Path.home()/'Downloads']:
        for p in directory.glob('*'):
            if p.name.lower() == filename.lower():
                return io.BytesIO(p.read_bytes())
        for p in directory.glob('*.zip'):
            if not p.name.lower().startswith(('forest','character','eeg','mixout')):
                continue
            with ZipFile(p) as z:
                for member in z.namelist():
                    if Path(member).name.lower() == filename.lower():
                        raw = z.read(member)
                        if not (folder/filename).exists():
                            (folder/filename).write_bytes(raw)
                        return io.BytesIO(raw)
    raise FileNotFoundError('Поместите рядом со скриптом файл '+filename+' или ZIP из UCI.')

from scipy.io import loadmat
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.cluster import KMeans, SpectralClustering, AgglomerativeClustering
from sklearn.metrics import adjusted_rand_score, adjusted_mutual_info_score, silhouette_score

mat=loadmat(source('mixoutALL_shifted.mat'),squeeze_me=True,struct_as_record=False)
labels=np.asarray(mat['consts'].charlabels).ravel()
# Все три канала приводим к одной длине на шкале относительного времени.
def features(sample):
    sample=np.asarray(sample)
    if sample.shape[0]!=3:
        sample=sample.T
    t=np.linspace(0,1,sample.shape[1])
    return np.concatenate([np.interp(np.linspace(0,1,64),t,row) for row in sample])

X=np.vstack([features(s) for s in mat['mixout'].ravel()])
assert X.shape==(len(labels),192)
X=StandardScaler().fit_transform(X)
xy=PCA(n_components=2,random_state=28).fit_transform(X)
fig,axes=plt.subplots(1,3,figsize=(12,4),sharex=True,sharey=True)
rows=[]
for ax,(name,make) in zip(axes,[
    ('K-Means',lambda k: KMeans(n_clusters=k,n_init=10,random_state=28)),
    ('Спектральная',lambda k: SpectralClustering(n_clusters=k,affinity='nearest_neighbors',
                           n_neighbors=15,random_state=28)),
    ('Уорда',lambda k: AgglomerativeClustering(n_clusters=k,linkage='ward'))]):
    best=-2
    for k in [15,20,25]:
        pred=make(k).fit_predict(X)
        sil=silhouette_score(X,pred)
        rows.append([name,k,sil,adjusted_rand_score(labels,pred),adjusted_mutual_info_score(labels,pred)])
        if sil>best:
            best,groups,number=sil,pred,k
    ax.scatter(*xy.T,c=groups,s=5,cmap='turbo',alpha=.72)
    ax.set(title=f'{name}, k = {number}',xlabel='Компонента 1')
axes[0].set_ylabel('Компонента 2')
save(fig,'clusters.png')
results=pd.DataFrame(rows,columns=['method','k','silhouette','ARI','AMI'])
results.to_csv(folder/'results.csv',index=False)
print(results.to_string(index=False))
print('Максимальный силуэт:',results.loc[results.silhouette.idxmax()])
fig,axes=plt.subplots(1,2,figsize=(9,3.5))
for ax,col in zip(axes,['silhouette','ARI']):
    for (name,g),style in zip(results.groupby('method',sort=False),['o-','s--','^:']):
        ax.plot(g.k,g[col],style,label=name)
    ax.set(xticks=[15,20,25],xlabel='Число кластеров',ylabel=col)
    ax.grid(alpha=.2)
    ax.legend(fontsize=9)
save(fig,'scores.png')

if '--no-show' not in sys.argv:
    plt.show()

