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

import argparse, csv
from PIL import Image, ImageOps
import matplotlib.pyplot as plt
from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay

def prepare(path):
    # В обучающем наборе фон тёмный, а штрихи светлые.
    im = Image.open(path).convert("RGBA")
    canvas = Image.new("RGBA", im.size, "white")
    canvas.alpha_composite(im)
    im = ImageOps.autocontrast(canvas.convert("L"))
    a = np.asarray(im)
    if np.median(np.r_[a[0],a[-1],a[:,0],a[:,-1]]) > 127:
        im = ImageOps.invert(im)
    if im.size != (8,8):
        box = im.point(lambda x: 255 if x>60 else 0).getbbox()
        if not box:
            raise ValueError("На изображении не видно цифры.")
        im = ImageOps.contain(im.crop(box),(6,8),Image.Resampling.LANCZOS)
        bg = Image.new("L",(8,8))
        bg.paste(im,((8-im.width)//2,(8-im.height)//2))
        im = bg
    return np.asarray(im,dtype="float32").reshape(1,8,8,1)/255

parser=argparse.ArgumentParser(description="Проверка сохранённой сети на цифрах")
parser.add_argument("file",nargs="?",help="Изображение PNG или JPG с одной цифрой")
parser.add_argument("--choose",action="store_true",help="Выбрать изображение в окне")
args=parser.parse_args()
if args.choose:
    from tkinter import Tk, filedialog
    window=Tk()
    window.withdraw()
    args.file=filedialog.askopenfilename(filetypes=[("Изображения","*.png *.jpg *.jpeg *.bmp")])
    window.destroy()
    if not args.file:
        raise SystemExit("Выбор отменён.")

model=keras.models.load_model(ROOT/"digits.h5",compile=False)
if args.file:
    prob=model(prepare(args.file),training=False).numpy()[0]
    print("Прогноз:",int(prob.argmax()))
    for i in prob.argsort()[::-1][:3]:
        print(f"Цифра {i}: {prob[i]:.2%}")
else:
    # Проверяем модель на отложенных изображениях и сохраняем протокол.
    with np.load(ROOT/"digits.npz") as d:
        ids=d["test"]
        x,y=d["x"][ids],d["y"][ids]
    prob=model(x,training=False).numpy()
    pred=prob.argmax(axis=1)
    print(f"Верно: {(pred==y).sum()} из {len(y)}. Точность: {(pred==y).mean():.2%}")
    with open(ROOT/"predictions.csv","w",newline="",encoding="utf-8") as f:
        w=csv.writer(f)
        w.writerow(["index","true","pred","score"])
        w.writerows(zip(ids,y,pred,prob.max(axis=1)))
    matrix=confusion_matrix(y,pred,labels=range(10))
    print(matrix)
    fig,ax=plt.subplots(figsize=(6,5),layout="constrained")
    ConfusionMatrixDisplay(matrix).plot(ax=ax,cmap="Blues",colorbar=False,values_format="d")
    ax.set(xlabel="Прогноз",ylabel="Истинная цифра")
    fig.savefig(ROOT/"matrix.png",dpi=170)
    samples=ROOT/"examples"
    samples.mkdir(exist_ok=True)
    for i in range(10):
        j=np.flatnonzero(y==i)[0]
        Image.fromarray(np.rint(x[j,:,:,0]*255).astype("uint8")).save(samples/f"{i}.png")
    indices=np.r_[np.flatnonzero(pred!=y),np.flatnonzero(pred==y)][:6]
    fig,axes=plt.subplots(1,6,figsize=(10,2.1),layout="constrained")
    for ax,j in zip(axes,indices):
        ax.imshow(x[j,:,:,0],cmap="gray",interpolation="nearest")
        ax.set_title(f"{y[j]} → {pred[j]}")
        ax.axis("off")
    fig.savefig(ROOT/"examples.png",dpi=170)

