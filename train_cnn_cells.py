# train_cnn_cells.py
import os
from pathlib import Path
import numpy as np
import cv2
from tqdm import tqdm
import tensorflow as tf
import keras

from keras import layers

from cnn_hybrid import build_cnn, _prep_cell_for_cnn, CLASS_ORDER

def load_dataset(root="cell_dataset", max_per_class=None):
    X, y = [], []



    root = Path(root)
    for label in CLASS_ORDER:
        files = sorted((root/label).glob("*.png"))
        if max_per_class:
            files = files[:max_per_class]
        for p in tqdm(files, desc=f"load {label}"):
            bgr = cv2.imread(str(p), cv2.IMREAD_COLOR)
            if bgr is None:
                continue
            rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
            arr = _prep_cell_for_cnn(rgb)  # (64,64,1)
            X.append(arr)
            y.append(CLASS_ORDER.index(label))
    X = np.stack(X, axis=0).astype("float32")
    y = keras.utils.to_categorical(np.array(y), num_classes=len(CLASS_ORDER))
    return X, y

def augment_batch(x):
    x = tf.image.random_flip_left_right(x)
    x = tf.image.random_brightness(x, 0.10)
    x = tf.image.random_contrast(x, 0.9, 1.1)
    x = tf.clip_by_value(x, 0.0, 1.0)
    return x

if __name__ == "__main__":
    X, y = load_dataset("cell_dataset", max_per_class=None)

    # --- stratifikované dělení na train/val ---
    from collections import defaultdict
    idx_per_cls = defaultdict(list)
    y_idx = np.argmax(y, axis=1)
    for i, cls in enumerate(y_idx):
        idx_per_cls[int(cls)].append(i)

    tr_idx, va_idx = [], []
    val_ratio = 0.20  # 20 %
    rng = np.random.default_rng(42)  # pro reprodukovatelnost
    for cls, idxs in idx_per_cls.items():
        idxs = np.array(idxs)
        rng.shuffle(idxs)
        n_va = max(1, int(len(idxs) * val_ratio))
        va_idx.extend(idxs[:n_va])
        tr_idx.extend(idxs[n_va:])

    Xtr, ytr = X[tr_idx], y[tr_idx]
    Xva, yva = X[va_idx], y[va_idx]

    # --- class weights kvůli nevyváženosti (málo "S") ---
    counts = np.bincount(y_idx, minlength=len(CLASS_ORDER)).astype(float)
    # ochrana proti 0: dej 1.0 když je některá třída prázdná
    class_weight = {i: (float(counts.max() / c) if c > 0 else 1.0)
                    for i, c in enumerate(counts)}
    print("Class counts:", counts, " | class_weight:", class_weight)

    # --- model + trénování ---
    model = build_cnn()
    model.compile(optimizer=keras.optimizers.Adam(1e-3),
                  loss="categorical_crossentropy",
                  metrics=["accuracy"])

    cb = [
        keras.callbacks.ReduceLROnPlateau(monitor="val_accuracy",
                                          factor=0.5, patience=4, verbose=1),
        keras.callbacks.EarlyStopping(monitor="val_accuracy",
                                      patience=8, restore_best_weights=True, verbose=1)
    ]

    Xtr_aug, ytr_aug = Xtr, ytr
    s_idx = np.where(np.argmax(ytr, 1) == CLASS_ORDER.index("S"))[0]
    if len(s_idx) > 0:
        reps = max(1, (np.bincount(np.argmax(ytr, 1)).max() // len(s_idx)) - 1)
        Xs = np.repeat(Xtr[s_idx], reps, axis=0)
        ys = np.repeat(ytr[s_idx], reps, axis=0)
        Xs = augment_batch(Xs)
        Xtr_aug = np.concatenate([Xtr, Xs], axis=0)
        ytr_aug = np.concatenate([ytr, ys], axis=0)

    model.fit(Xtr_aug, ytr_aug, validation_data=(Xva, yva),
              epochs=80, batch_size=64, callbacks=cb, verbose=2,
              class_weight=class_weight)



    import numpy as np
    from sklearn.metrics import confusion_matrix, classification_report

    y_true = np.argmax(yva, axis=1)
    y_pred = np.argmax(model.predict(Xva, verbose=0), axis=1)
    print(confusion_matrix(y_true, y_pred))
    print(classification_report(y_true, y_pred, target_names=CLASS_ORDER))

    # --- uložení vah (Keras 3 vyžaduje .weights.h5) ---
    Path("models").mkdir(exist_ok=True, parents=True)
    model.save_weights("models/cell_cnn.weights.h5")
    print("Saved: models/cell_cnn.weights.h5")