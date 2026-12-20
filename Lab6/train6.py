from pathlib import Path
import os
os.environ.setdefault("KERAS_BACKEND", "tensorflow")
os.environ.setdefault("TF_ENABLE_ONEDNN_OPTS", "0")
os.environ.setdefault("TF_NUM_INTRAOP_THREADS", "2")
os.environ.setdefault("TF_NUM_INTEROP_THREADS", "1")
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
import numpy as np
import keras

ROOT = Path(__file__).resolve().parent

from sklearn.datasets import load_digits
from sklearn.model_selection import train_test_split
from keras import layers
import matplotlib.pyplot as plt

# Делим один раз по классам. Тестовая часть не используется при обучении.
keras.utils.set_random_seed(28)
data = ROOT / "digits.npz"
if not data.exists():
    x, y = load_digits(return_X_y=True)
    x = x.reshape(-1, 8, 8, 1).astype("float32") / 16
    train, test = train_test_split(np.arange(len(y)), test_size=360,
                                   stratify=y, random_state=28)
    train, val = train_test_split(train, test_size=270, stratify=y[train], random_state=28)
    np.savez_compressed(data, x=x, y=y, train=train, test=test, val=val)

class Digits(keras.utils.PyDataset):
    """Загрузка изображений и меток из локального файла порциями по 32."""
    def __init__(self, part):
        super().__init__()
        with np.load(data) as d:
            self.x, self.y = d["x"][d[part]], d["y"][d[part]]
    def __len__(self):
        return (len(self.y)+31)//32
    def __getitem__(self, i):
        return self.x[i*32:(i+1)*32], self.y[i*32:(i+1)*32]

train, val = Digits("train"), Digits("val")
model = keras.Sequential([
    layers.Input((8,8,1)),
    layers.Conv2D(32, 3, padding="same", activation="relu"),
    layers.Conv2D(64, 3, padding="same", activation="relu"),
    layers.MaxPooling2D(2),
    layers.Dropout(.25),
    layers.Flatten(),
    layers.Dense(64, activation="relu"),
    layers.Dropout(.4),
    layers.Dense(10, activation="softmax")
])
model.compile(optimizer="adam", loss="sparse_categorical_crossentropy", metrics=["accuracy"])
print("Число параметров:", model.count_params())
# Выбираем модель по минимуму ошибки на проверочной части.
callbacks = [keras.callbacks.CSVLogger(str(ROOT/"epochs.csv")),
             keras.callbacks.EarlyStopping(monitor="val_loss", patience=21,
                                            restore_best_weights=True)]
h = model.fit(train, epochs=20, validation_data=val, callbacks=callbacks, verbose=2).history
model.save(ROOT/"digits.h5", include_optimizer=False)
print("Сохранена эпоха", np.argmin(h["val_loss"])+1)
fig, axes = plt.subplots(1, 2, figsize=(10, 3.8), layout="constrained")
for ax, key, label in zip(axes, ["accuracy","loss"], ["Доля верных ответов","Кросс-энтропия"]):
    for prefix, name, fmt in [("", "Обучение","o-"),("val_", "Проверка","s--")]:
        ax.plot(range(1,21),h[prefix+key],fmt,label=name,ms=3)
    ax.set(xlabel="Эпоха", ylabel=label, xticks=[1,5,10,15,20])
    ax.legend()
    ax.grid(alpha=.2)
fig.savefig(ROOT/"training.png",dpi=180)

