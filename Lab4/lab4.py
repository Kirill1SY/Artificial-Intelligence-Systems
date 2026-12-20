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

from scipy.io import arff
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import Perceptron
from sklearn.neural_network import MLPClassifier
from sklearn.metrics import accuracy_score, f1_score, confusion_matrix, ConfusionMatrixDisplay
from itertools import product

raw = source('EEG Eye State.arff')
data = pd.DataFrame(arff.loadarff(io.StringIO(raw.read().decode('latin1')))[0])
X, y = data.iloc[:,:-1].to_numpy(float), data.iloc[:,-1].to_numpy(int)
# Сохраняем порядок измерений одной записи ЭЭГ.
a,b = int(.6*len(y)), int(.8*len(y))
low, high = np.quantile(X[:a],[.005,.995],axis=0)
X = X.clip(low,high)
X = StandardScaler().fit(X[:a]).transform(X)
models,rows = [],[]
def check(model,name,rate,alpha):
    model.fit(X[:a],y[:a])
    p = model.predict(X[a:b])
    rows.append(dict(model=name,rate=rate,alpha=alpha,iterations=model.n_iter_,
                     train=model.score(X[:a],y[:a]),val=accuracy_score(y[a:b],p),
                     f1=f1_score(y[a:b],p,zero_division=0)))
    models.append(model)

for alpha in [.0001,.01]:
    for rate in [.01,.1]:
        check(Perceptron(penalty='l2',eta0=rate,alpha=alpha,random_state=28),
              'Perceptron',rate,alpha)
    for solver,rate in [('sgd',.001),('sgd',.01),('adam',.001),('adam',.01),('lbfgs',None)]:
        check(MLPClassifier(hidden_layer_sizes=(20,),activation='tanh',solver=solver,
              learning_rate_init=rate or .001,alpha=alpha,max_iter=2000,random_state=28),
              solver,rate or '-',alpha)
scores=pd.DataFrame(rows)
scores.to_csv(folder/'results.csv',index=False)
print(scores.to_string(index=False))
# Для каждого семейства выбираем настройки по валидации, затем открываем тест.
fig,axes=plt.subplots(1,2,figsize=(9,4))
final=[]
for ax,(name,mask) in zip(axes,[('Perceptron',scores.model=='Perceptron'),('MLP',scores.model!='Perceptron')]):
    index=scores[mask].val.idxmax()
    pred=models[index].predict(X[b:])
    matrix=confusion_matrix(y[b:],pred,labels=[0,1])
    final.append([name,index+1,accuracy_score(y[b:],pred),f1_score(y[b:],pred,zero_division=0),*matrix.ravel()])
    ConfusionMatrixDisplay(matrix,display_labels=['Открыты','Закрыты']).plot(ax=ax,cmap='Greys',colorbar=False)
    ax.set(title=name,xlabel='Прогноз',ylabel='Факт')
save(fig,'matrix.png')
out=pd.DataFrame(final,columns=['name','row','accuracy','f1','tn','fp','fn','tp'])
out.to_csv(folder/'test.csv',index=False)
print(out)
fig,ax=plt.subplots(figsize=(9,3.2))
for col,label in [('train','Обучение'),('val','Проверка')]:
    ax.plot(scores.index+1,scores[col],'o-',label=label)
ax.set(xticks=scores.index+1,xlabel='Номер опыта',ylabel='Доля верных ответов',ylim=(0,1.05))
ax.legend()
save(fig,'accuracy.png')

if '--no-show' not in sys.argv:
    plt.show()

