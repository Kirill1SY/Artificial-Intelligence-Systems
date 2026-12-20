"""ЛР 3, вариант 5. Регрессия для данных о лесных пожарах."""
from pathlib import Path
import sys
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.linear_model import LinearRegression, Ridge, Lasso
from sklearn.preprocessing import StandardScaler, PolynomialFeatures
from sklearn.pipeline import make_pipeline
from sklearn.metrics import r2_score, mean_squared_error, mean_absolute_error

folder = Path(__file__).resolve().parent
df = pd.read_csv(folder/'forestfires.csv')
for col, names in [('month','jan feb mar apr may jun jul aug sep oct nov dec'),
                   ('day','mon tue wed thu fri sat sun')]:
    names = names.split()
    phase = df.pop(col).map({v:2*np.pi*i/len(names) for i,v in enumerate(names)})
    df[col+'_sin'], df[col+'_cos'] = np.sin(phase), np.cos(phase)
y = df.pop('area').to_numpy()
X = df.to_numpy()
assert X.shape == (517,14) and np.isfinite(X).all()
# Ручное разбиение с тем же порядком, что и в исходном опыте.
idx = np.random.default_rng(28).permutation(len(y))
train, val, test = np.split(idx, [int(.6*len(y)), int(.8*len(y))])
parts = {'train':train, 'val':val, 'test':test}
assert len(set(idx)) == sum(map(len,parts.values()))
stats = []
for key, ids in parts.items():
    v = y[ids]
    stats.append([key,len(v),sum(v==0),np.mean(v),np.median(v),max(v)])
pd.DataFrame(stats,columns=['part','n','zero','mean','median','max']).to_csv(folder/'sample.csv',index=False)
rows, predictors = [], []
def metrics(row,key,pred):
    v = y[parts[key]]
    mse = mean_squared_error(v,pred)
    row.update({key+'_mse':mse, key+'_rmse':np.sqrt(mse),
                key+'_r2':r2_score(v,pred),key+'_mae':mean_absolute_error(v,pred)})

def experiment(name,degree,alpha=None,log=False):
    if name=='Mean':
        def forecast(ids):
            return np.full(len(ids),y[train].mean())
        count=0
    else:
        if name=='Ridge':
            estimator=Ridge(alpha=alpha)
        elif name=='Lasso':
            estimator=Lasso(alpha=alpha,max_iter=100000,tol=1e-6)
        else:
            estimator=LinearRegression()
        # Обе стандартизации обучаются только на тренировочных данных.
        pipe=make_pipeline(StandardScaler(),PolynomialFeatures(degree,include_bias=False),
                           StandardScaler(),estimator)
        pipe.fit(X[train],np.log1p(y[train]) if log else y[train])
        count=np.count_nonzero(estimator.coef_)
        def forecast(ids):
            p=pipe.predict(X[ids])
            return np.expm1(p) if log else p
    row=dict(id=len(rows)+1,model=name,degree=degree,alpha=alpha,
             target='log1p' if log else 'area',nonzero=count)
    for key in ('train','val'):
        metrics(row,key,forecast(parts[key]))
    rows.append(row)
    predictors.append(forecast)

experiment('Mean',0)
for d in (1,2,3):
    experiment('OLS',d)
for name,grid in [('Ridge',[.01,.1,1,10,100,1000,10000,100000]),
                  ('Lasso',[.01,.03,.1,.3,1,3,10,30])]:
    for a in grid:
        experiment(name,2,a)
experiment('OLS',1,log=True)
# Фиксируем выбор до проверки на тесте. Среднее служит ориентиром.
best=min(rows[1:],key=lambda r:r['val_rmse'])
predictions=pd.DataFrame({'csv_row':test+2,'area':y[test]})
for row,predict in zip(rows,predictors):
    p=predict(test)
    metrics(row,'test',p)
    predictions['m'+str(row['id'])]=p
    row['selected']=row is best
results=pd.DataFrame(rows)
results.to_csv(folder/'results.csv',index=False)
predictions.to_csv(folder/'predictions.csv',index=False)
print(results[['id','model','alpha','nonzero','val_rmse','test_mse','test_rmse','test_r2','test_mae']].round(4).to_string(index=False))
print('Выбран опыт',best['id'])
print('Средний квадрат отклонений от среднего теста:',np.var(y[test]))

def chart(data,x,label,file):
    fig,axes=plt.subplots(1,2,figsize=(10,3.7),layout='constrained')
    for ax,metric,title in zip(axes,['r2','rmse'],['Коэффициент R²','RMSE, га']):
        for key,txt,fmt,color in [('train','Обучение','o-','#123f68'),
                                  ('val','Проверка','s--','#a14512'),
                                  ('test','Тест','^:','#14705c')]:
            ax.plot(data[x],data[key+'_'+metric],fmt,label=txt,color=color,ms=5)
        if x=='alpha':
            ax.set_xscale('log')
        else:
            ax.set_xticks([1,2,3])
            if metric=='r2':
                ax.set_yscale('symlog',linthresh=1)
                ax.set_yticks([-100,-10,-1,0,1],['−100','−10','−1','0','1'])
        ax.set(xlabel=label,ylabel=title)
        ax.grid(alpha=.22)
        ax.legend(fontsize=9)
    fig.savefig(folder/file,dpi=180)

chart(results.iloc[1:4],'degree','Степень полинома','degree.png')
for name in ['Ridge','Lasso']:
    chart(results[results.model==name],'alpha','Коэффициент α, '+name,name+'.png')
if '--no-show' not in sys.argv:
    plt.show()

