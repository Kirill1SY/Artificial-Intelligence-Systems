"""Курсовая работа, вариант 28. Спектральная кластеризация сетей KEGG."""
from pathlib import Path
import zipfile, os
os.chdir(Path(__file__).resolve().parent)
import numpy as np
import pandas as pd
from scipy.linalg import eigh
from scipy.spatial.distance import pdist, squareform
from sklearn.cluster import KMeans, AgglomerativeClustering
from sklearn.metrics import silhouette_score, adjusted_rand_score, silhouette_samples
from sklearn.preprocessing import StandardScaler, normalize
from threadpoolctl import threadpool_limits
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

def km(x,k):
    return KMeans(n_clusters=k, n_init=20, random_state=28).fit_predict(x)

def spectral(dist, width):
    # Собственные векторы нормированного лапласиана
    W = np.exp(-0.5*(dist/width)**2)
    np.fill_diagonal(W,0)
    d = 1/np.sqrt(W.sum(axis=1))
    L = np.eye(len(W))-d[:,None]*W*d[None,:]
    return eigh(L,subset_by_index=[0,6])

def score(dist, labels):
    return [silhouette_score(dist,labels,metric='precomputed'),np.bincount(labels).min()]

def experiment(X):
    dist=squareform(pdist(X))
    width=np.median(dist[np.triu_indices(len(X),1)])
    vals,U=spectral(dist,width)
    print("sigma, lambda",width,vals)
    records=[]
    labels={}
    for k in range(2,7):
        groups=[km(normalize(U[:,:k]),k),km(X,k),AgglomerativeClustering(n_clusters=k).fit_predict(X)]
        for method,y in zip(['Spectral','KMeans','Ward'],groups):
            records.append([k,method,*score(dist,y)])
            labels[k,method]=y
    out=pd.DataFrame(records,columns=['k','method','silhouette','minimum'])
    print(out)
    out.to_csv('metrics.csv',index=False)
    sub=out[out.method=='Spectral']
    best=int(sub.loc[sub.silhouette.idxmax(),'k'])
    y=labels[best,'Spectral']
    test=[]
    for f in [0.5,0.75,1,1.25,1.5]:
        V=spectral(dist,width*f)[1] if f!=1 else U
        alt=km(normalize(V[:,:best]),best)
        test.append([f,*score(dist,alt),adjusted_rand_score(y,alt)])
    table=pd.DataFrame(test,columns=['factor','silhouette','minimum','ARI'])
    print(table)
    table.to_csv('sensitivity.csv',index=False)
    fig,ax=plt.subplots(figsize=(8,3.55))
    for (m,t),style,title in zip(out.groupby('method',sort=False),['o-','s--','^:'],['Спектральный метод','K-Means','Метод Уорда']):
        ax.plot(t.k,t.silhouette,style,label=title,color='#222222',linewidth=1.6)
    ax.set(xlabel='Число групп',ylabel='Средний силуэт',xticks=range(2,7))
    ax.legend(fontsize=9);ax.grid(alpha=.22);fig.tight_layout();fig.savefig('quality.png',dpi=220)
    return y,silhouette_samples(dist,y,metric='precomputed')


if __name__=='__main__':
    raw=pd.read_csv('kegg.zip',header=None)
    print(raw.shape,raw[0].nunique(),raw.isna().sum().sum())
    a=raw.iloc[:,[0,1,2,3,4,8,23]].copy()
    a.columns=['id','nodes','edges','components','diameter','neighbors','clustering']
    cols=list(a.columns[1:])
    a[cols]=a[cols].apply(pd.to_numeric,errors='coerce')
    a=a.dropna()
    print(a.describe().round(4),len(a.drop_duplicates(cols)))
    s=a.sample(n=1500,random_state=28).reset_index(drop=True)
    print('unique',len(s.drop_duplicates(cols)),s.describe().round(3))
    x=s[cols].copy()
    for c in cols[:4]:
        x[c]=np.log1p(x[c])
    X=StandardScaler().fit_transform(x)
    with threadpool_limits(1):
        y,ss=experiment(X)
    order=s.groupby(y).nodes.median().sort_values().index
    s['group']=[1+list(order).index(i) for i in y]
    s['sil']=ss
    print(s.groupby('group')[cols+['sil']].median().round(4).to_string())
    print(s.groupby('group').size(),(ss<0).sum())
    print(s.loc[s.groupby('group').sil.idxmax()].round(4).to_string(),s.nsmallest(2,'sil').round(4).to_string())
    s.to_csv('sample.csv',index=False)
    fig,ax=plt.subplots(figsize=(8,3.8))
    for j,g in s.groupby('group'):
        ax.scatter(g.nodes,g.clustering,marker='os^xD+'[j-1],s=24,alpha=.55,color=str(.12+(j-1)*.12),label=f'Группа {j}')
    ax.set(xlabel='Число вершин',ylabel='Коэффициент кластеризации')
    ax.legend();ax.grid(alpha=.22);fig.tight_layout();fig.savefig('groups.png',dpi=220)

    # Повторные выборки и проверка влияния размера сети
    def split(M):
        D=squareform(pdist(M))
        w=np.median(D[np.triu_indices(len(M),1)])
        Y=km(normalize(spectral(D,w)[1][:,:2]),2)
        return Y,score(D,Y),score(D,km(M,2)),score(D,AgglomerativeClustering().fit_predict(M))
    checks=[]
    with threadpool_limits(1):
        for seed in range(28,33):
            b=a.sample(1500,random_state=seed)[cols].copy()
            for c in cols[:4]:
                b[c]=np.log1p(b[c])
            v,r,t,u=split(StandardScaler().fit_transform(b))
            checks.append([seed,r[0],t[0],u[0],r[1]])
        alt,r,t,u=split(X[:,2:])
        print('without size',r,adjusted_rand_score(y,alt))
        print('kmeans vs spectral', adjusted_rand_score(y,km(X,2)))
        D=squareform(pdist(X))
        for i in [2,690,607]:
            print(i,D[i,y==y[i]].sum()/((y==y[i]).sum()-1), D[i,y!=y[i]].mean())
    checks=pd.DataFrame(checks,columns=['seed','spectral','kmeans','ward','minimum'])
    print(checks)
    checks.to_csv('repeat.csv',index=False)
    print(s.groupby('group').agg({'nodes':['min','max'],'sil':lambda v:(v<0).sum()}))
    print(s[s.nodes==10].groupby('group').size())

