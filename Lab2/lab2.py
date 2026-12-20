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

# Вариант 8. В условии одна переменная x. Принимаем x = x1.
def f(x1, x2):
    return 3 / (2 + np.exp(-2*x1)) + 0*x2

axis = np.linspace(-3, 3, 41)
a, b = np.meshgrid(axis, axis)
df = pd.DataFrame({'x1': a.ravel(), 'x2': b.ravel(), 'y': f(a,b).ravel()})
df.to_csv(folder/'data.csv', index=False)
df = pd.read_csv(folder/'data.csv')
stats = df.agg(['min', 'mean', 'max'])
print(stats)
stats.to_csv(folder/'stats.csv')
# Строгое сравнение с нулём после устранения погрешности округления.
avg = df.mean().round(12)
part = df[(df.x1 < avg.x1) | (df.x2 < avg.x2)]
part.to_csv(folder/'filtered.csv', index=False)
print('Всего:', len(df), 'отобрано:', len(part))
fig, axes = plt.subplots(1, 2, figsize=(9, 3.7), sharey=True)
for ax, x, const in zip(axes, ['x1','x2'], ['x2','x1']):
    cut = df[np.isclose(df[const], 0)]
    ax.plot(cut[x], cut.y, 'o-', ms=4, color='#253d54')
    ax.set(xlabel=x, ylabel='y', title=const+' = 0', ylim=(-0.05,1.6))
    ax.grid(alpha=.25)
save(fig, 'cuts.png')
fig = plt.figure(figsize=(7,4.8))
ax = fig.add_subplot(projection='3d')
grid = df.pivot(index='x2', columns='x1', values='y')
ax.plot_surface(a, b, grid.to_numpy(), cmap='Blues', edgecolor='0.3', linewidth=.2)
ax.set(xlabel='x1',ylabel='x2',zlabel='y')
ax.view_init(27,-59)
save(fig,'surface.png')

if '--no-show' not in sys.argv:
    plt.show()

