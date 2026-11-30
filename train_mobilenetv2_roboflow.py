"""
FarmaCheck IA — entrenamiento MobileNetV2 con Counterfeit Drugs 2.0 (Roboflow).

El dataset se descarga en formato YOLOv8 solo para leer sus bounding boxes.
YOLO NO es el modelo entrenado. Cada caja se recorta y se clasifica con
MobileNetV2, según el diseño aprobado para FarmaCheck IA.
"""
import os
import json
import hashlib
import shutil
import time
from pathlib import Path

import numpy as np
import pandas as pd
import tensorflow as tf
import yaml
from PIL import Image
from roboflow import Roboflow
from sklearn.utils.class_weight import compute_class_weight
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    confusion_matrix, classification_report
)
import matplotlib.pyplot as plt

SEED = 42
IMG_SIZE = (224, 224)
BATCH_SIZE = 16
CLASS_NAMES = ["authentic", "counterfeit"]  # índice 0 y 1: no cambiar el orden
IMAGE_EXTENSIONS = [".jpg", ".jpeg", ".png", ".bmp", ".webp"]
SPLIT_MAP = {
    "train": "train",
    "valid": "validation",
    "val": "validation",
    "validation": "validation",
    "test": "test",
}

api_key = os.environ.get("ROBOFLOW_API_KEY")
if not api_key:
    raise RuntimeError(
        "Falta la API Key de Roboflow. Ejecuta la celda privada de autenticación en Colab."
    )

output_root = Path(os.environ.get(
    "FARMACHECK_OUTPUT_DIR",
    "/content/FarmaCheckIA_Roboflow"
))
download_dir = output_root / "roboflow_yolo_export_clean_v2"
crops_dir = output_root / "classification_crops"
model_dir = output_root / "models"
report_dir = output_root / "reports"

for folder in [output_root, download_dir, crops_dir, model_dir, report_dir]:
    folder.mkdir(parents=True, exist_ok=True)

print("TensorFlow:", tf.__version__)
print("Salida temporal:", output_root)

# 1. Reutilizar una descarga completa si ya existe; descargar solo si falta.
# El formato YOLOv8 se usa únicamente como contenedor de anotaciones.
print("\n[1/8] Comprobando Counterfeit Drugs 2.0, versión 1...")
yaml_candidates = list(download_dir.rglob("data.yaml")) + list(download_dir.rglob("data.yml"))
existing_labels = list(download_dir.rglob("labels"))
if yaml_candidates and existing_labels:
    dataset_root = download_dir
    print("Se reutiliza la descarga existente:", dataset_root)
else:
    print("No hay una descarga completa. Descargando desde Roboflow...")
    if download_dir.exists():
        shutil.rmtree(download_dir)
    download_dir.mkdir(parents=True, exist_ok=True)
    rf = Roboflow(api_key=api_key)
    project = rf.workspace("dacndatn").project("counterfeit-drugs-2.0-rros5-5nddv")
    dataset = project.version(1).download(
        "yolov8", location=str(download_dir), overwrite=True
    )
    dataset_root = Path(dataset.location)
    print("Dataset descargado en:", dataset_root)

# 2. Leer el YAML con los nombres de clases.
yaml_candidates = list(dataset_root.rglob("data.yaml")) + list(dataset_root.rglob("data.yml"))
if not yaml_candidates:
    preview = [str(p.relative_to(dataset_root)) for p in list(dataset_root.rglob("*")) if p.is_file()][:60]
    raise RuntimeError(
        "Roboflow descargó archivos, pero no encuentro data.yaml/data.yml. "
        "Primeros archivos encontrados: " + repr(preview)
    )

yaml_path = yaml_candidates[0]
with yaml_path.open("r", encoding="utf-8") as handle:
    config = yaml.safe_load(handle)

raw_names = config.get("names")
if isinstance(raw_names, dict):
    class_names_from_yaml = [str(raw_names[k]).strip().lower() for k in sorted(raw_names, key=lambda x: int(x))]
elif isinstance(raw_names, list):
    class_names_from_yaml = [str(x).strip().lower() for x in raw_names]
else:
    raise ValueError("No pude leer 'names' dentro de data.yaml.")

normalized_names = [name.replace(" ", "_") for name in class_names_from_yaml]
if set(normalized_names) != set(CLASS_NAMES):
    raise ValueError(
        "Las clases del dataset no coinciden con authentic/counterfeit. "
        f"Clases encontradas: {class_names_from_yaml}"
    )
class_id_to_name = {i: name for i, name in enumerate(normalized_names)}
print("Clases detectadas:", class_id_to_name)

# 3. Preparar recortes en el tamaño final requerido por la CNN.
# Si una ejecución anterior fue interrumpida, se eliminan solo los recortes parciales.
print("\n[2/8] Preparando recortes de empaques para MobileNetV2...")
manifest_path = report_dir / "roboflow_crops_manifest.csv"
completion_marker = crops_dir / ".crops_completed"

if not completion_marker.exists():
    if crops_dir.exists():
        shutil.rmtree(crops_dir)

for split in ("train", "validation", "test"):
    for class_name in CLASS_NAMES:
        (crops_dir / split / class_name).mkdir(parents=True, exist_ok=True)

def split_from_path(path):
    for part in reversed(path.parts):
        if part.lower() in SPLIT_MAP:
            return SPLIT_MAP[part.lower()]
    raise ValueError("No se pudo identificar train/valid/test en: " + str(path))

image_lookup = {}
for path in dataset_root.rglob("*"):
    if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS:
        image_lookup[(path.parent, path.stem)] = path

label_dirs = [p for p in dataset_root.rglob("labels") if p.is_dir()]
if not label_dirs:
    raise RuntimeError(
        "No encuentro carpetas labels/ del formato YOLOv8. "
        "Comprueba que el dataset se haya descargado completamente."
    )

records = []
seen_hashes = {}
duplicate_images = 0
skipped_labels = 0
source_images_by_split = {"train": 0, "validation": 0, "test": 0}
processed_label_files = 0
crop_start_time = time.time()

for labels_dir in label_dirs:
    split = split_from_path(labels_dir)
    images_dir = labels_dir.parent / "images"
    if not images_dir.is_dir():
        # Compatibilidad con exportaciones que guardan las imágenes junto a labels.
        images_dir = labels_dir.parent

    for label_path in sorted(labels_dir.glob("*.txt")):
        image_path = None
        for ext in IMAGE_EXTENSIONS:
            candidate = images_dir / (label_path.stem + ext)
            if candidate.is_file():
                image_path = candidate
                break
        if image_path is None:
            skipped_labels += 1
            continue

        digest = hashlib.sha256(image_path.read_bytes()).hexdigest()
        if digest in seen_hashes:
            duplicate_images += 1
            continue
        seen_hashes[digest] = split

        try:
            source_image = Image.open(image_path).convert("RGB")
        except Exception:
            skipped_labels += 1
            continue

        width, height = source_image.size
        source_images_by_split[split] += 1

        lines = label_path.read_text(encoding="utf-8").strip().splitlines()
        for annotation_index, line in enumerate(lines):
            values = line.strip().split()
            if len(values) < 5:
                skipped_labels += 1
                continue
            try:
                class_id = int(float(values[0]))
                x_center, y_center, box_w, box_h = map(float, values[1:5])
            except ValueError:
                skipped_labels += 1
                continue

            class_name = class_id_to_name.get(class_id)
            if class_name not in CLASS_NAMES:
                skipped_labels += 1
                continue

            # Roboflow YOLO export usa coordenadas normalizadas 0-1.
            x_center *= width
            y_center *= height
            box_w *= width
            box_h *= height

            if box_w <= 1 or box_h <= 1:
                skipped_labels += 1
                continue

            # Margen de 6% alrededor de la caja.
            pad_x = box_w * 0.06
            pad_y = box_h * 0.06
            left = max(0, int(np.floor(x_center - box_w / 2 - pad_x)))
            top = max(0, int(np.floor(y_center - box_h / 2 - pad_y)))
            right = min(width, int(np.ceil(x_center + box_w / 2 + pad_x)))
            bottom = min(height, int(np.ceil(y_center + box_h / 2 + pad_y)))

            if right <= left or bottom <= top:
                skipped_labels += 1
                continue

            crop = source_image.crop((left, top, right, bottom))
            # La CNN recibe 224x224; guardar directamente ese tamaño reduce mucho
            # el tiempo de escritura y el espacio temporal de Colab.
            crop = crop.resize(IMG_SIZE, Image.Resampling.BILINEAR)
            crop_name = f"{split}_{label_path.stem}_ann{annotation_index}_{class_name}.jpg"
            crop_path = crops_dir / split / class_name / crop_name
            crop.save(crop_path, format="JPEG", quality=85, optimize=False)

            records.append({
                "crop_path": str(crop_path),
                "source_image": str(image_path),
                "source_split": split,
                "source_sha256": digest,
                "class_name": class_name,
                "label": CLASS_NAMES.index(class_name),
                "bbox_x": left,
                "bbox_y": top,
                "bbox_width": right - left,
                "bbox_height": bottom - top,
            })

        processed_label_files += 1
        if processed_label_files % 250 == 0:
            elapsed = time.time() - crop_start_time
            print(
                f"Imágenes procesadas: {processed_label_files} | "
                f"Recortes guardados: {len(records)} | "
                f"Tiempo: {elapsed/60:.1f} min",
                flush=True,
            )

manifest = pd.DataFrame(records)
if manifest.empty:
    raise RuntimeError(
        "No se pudieron generar recortes desde las etiquetas YOLO. "
        "No se ha iniciado entrenamiento ni se han generado métricas."
    )

manifest.to_csv(manifest_path, index=False)
completion_marker.write_text(
    f"Recortes completados: {len(manifest)}",
    encoding="utf-8"
)
print(f"Preparación de recortes completada en {(time.time()-crop_start_time)/60:.1f} min.")

counts = manifest.groupby(["source_split", "class_name"]).size().unstack(fill_value=0)
print("\nRecortes generados por split y clase:")
print(counts)
print("Imágenes fuente utilizadas:", source_images_by_split)
print("Duplicados exactos omitidos:", duplicate_images)
print("Etiquetas omitidas:", skipped_labels)
print("Manifiesto:", manifest_path)

for split in ("train", "validation", "test"):
    split_counts = manifest[manifest["source_split"] == split]["class_name"].value_counts()
    missing = [name for name in CLASS_NAMES if split_counts.get(name, 0) == 0]
    if missing:
        raise RuntimeError(
            f"El split {split} no contiene recortes de {missing}. "
            "No se puede evaluar la clasificación binaria correctamente."
        )

# 4. Crear los conjuntos de TensorFlow. Clase 0=authentic, 1=counterfeit.
print("\n[3/8] Cargando imágenes 224x224...")
AUTOTUNE = tf.data.AUTOTUNE

def load_split(split, shuffle):
    ds = tf.keras.utils.image_dataset_from_directory(
        str(crops_dir / split),
        labels="inferred",
        label_mode="int",
        class_names=CLASS_NAMES,
        image_size=IMG_SIZE,
        batch_size=BATCH_SIZE,
        shuffle=shuffle,
        seed=SEED,
    )
    return ds.prefetch(AUTOTUNE)

train_ds = load_split("train", True)
val_ds = load_split("validation", False)
test_ds = load_split("test", False)

train_labels = manifest[manifest["source_split"] == "train"]["label"].to_numpy()
weights = compute_class_weight(
    class_weight="balanced",
    classes=np.array([0, 1]),
    y=train_labels,
)
class_weights = {0: float(weights[0]), 1: float(weights[1])}
print("Pesos de clase:", class_weights)

# 5. Arquitectura MobileNetV2. Se conserva el diseño aprobado.
print("\n[4/8] Construyendo MobileNetV2...")
augmentation = tf.keras.Sequential([
    tf.keras.layers.RandomRotation(0.04),
    tf.keras.layers.RandomTranslation(0.05, 0.05),
    tf.keras.layers.RandomZoom(0.08),
    tf.keras.layers.RandomContrast(0.12),
], name="data_augmentation")

base_model = tf.keras.applications.MobileNetV2(
    input_shape=(224, 224, 3),
    include_top=False,
    weights="imagenet",
)
base_model.trainable = False

inputs = tf.keras.Input(shape=(224, 224, 3), name="package_image")
x = augmentation(inputs)
# Preprocesamiento dentro del propio modelo para evitar doble normalización en la web.
x = tf.keras.applications.mobilenet_v2.preprocess_input(x)
x = base_model(x, training=False)
x = tf.keras.layers.GlobalAveragePooling2D()(x)
x = tf.keras.layers.Dropout(0.30)(x)
outputs = tf.keras.layers.Dense(2, activation="softmax", name="authentic_counterfeit")(x)
model = tf.keras.Model(inputs, outputs, name="FarmaCheck_MobileNetV2")
model.summary()

model_path = model_dir / "mobilenetv2_farmacos.keras"
callbacks = [
    tf.keras.callbacks.EarlyStopping(
        monitor="val_loss", patience=5, restore_best_weights=True
    ),
    tf.keras.callbacks.ModelCheckpoint(
        filepath=str(model_path), monitor="val_loss", save_best_only=True
    ),
    tf.keras.callbacks.ReduceLROnPlateau(
        monitor="val_loss", factor=0.3, patience=2, min_lr=1e-6
    ),
]

# 6. Fase 1: base congelada, LR=1e-3.
print("\n[5/8] Fase 1: entrenamiento de la cabeza clasificadora...")
model.compile(
    optimizer=tf.keras.optimizers.Adam(learning_rate=1e-3),
    loss="sparse_categorical_crossentropy",
    metrics=[tf.keras.metrics.SparseCategoricalAccuracy(name="accuracy")],
)
history1 = model.fit(
    train_ds, validation_data=val_ds, epochs=20,
    class_weight=class_weights, callbacks=callbacks,
)

# 7. Fase 2: últimas 30 capas, LR=1e-5.
print("\n[6/8] Fase 2: ajuste fino...")
base_model.trainable = True
for layer in base_model.layers[:-30]:
    layer.trainable = False
for layer in base_model.layers:
    if isinstance(layer, tf.keras.layers.BatchNormalization):
        layer.trainable = False

model.compile(
    optimizer=tf.keras.optimizers.Adam(learning_rate=1e-5),
    loss="sparse_categorical_crossentropy",
    metrics=[tf.keras.metrics.SparseCategoricalAccuracy(name="accuracy")],
)
history2 = model.fit(
    train_ds, validation_data=val_ds, epochs=10,
    class_weight=class_weights, callbacks=callbacks,
)

if model_path.exists():
    model = tf.keras.models.load_model(model_path)
else:
    model.save(model_path)

with (model_dir / "class_names.json").open("w", encoding="utf-8") as handle:
    json.dump(CLASS_NAMES, handle, ensure_ascii=False, indent=2)

with (model_dir / "model_metadata.json").open("w", encoding="utf-8") as handle:
    json.dump({
        "architecture": "MobileNetV2",
        "input_size": [224, 224],
        "class_names": CLASS_NAMES,
        "preprocessing": "preprocess_input is integrated inside the model; input RGB 0-255",
        "dataset": "Counterfeit Drugs 2.0, Roboflow Universe, DACNDATN, version 1",
        "license": "CC BY 4.0 (as indicated by source)",
        "annotation_format_used": "YOLOv8 TXT bounding boxes; format only, not the trained model",
        "classification_adaptation": "Each annotated bounding box converted to an image crop",
        "split_source": "Original Roboflow train/valid/test split",
    }, handle, ensure_ascii=False, indent=2)

# 8. Evaluación final en test.
print("\n[7/8] Evaluación final...")
y_true = np.concatenate([labels.numpy() for _, labels in test_ds])
probabilities = model.predict(test_ds, verbose=0)
y_pred = np.argmax(probabilities, axis=1)

cm = confusion_matrix(y_true, y_pred, labels=[0, 1])
metrics = {
    "accuracy": accuracy_score(y_true, y_pred),
    "precision_counterfeit": precision_score(y_true, y_pred, pos_label=1, zero_division=0),
    "recall_counterfeit": recall_score(y_true, y_pred, pos_label=1, zero_division=0),
    "f1_counterfeit": f1_score(y_true, y_pred, pos_label=1, zero_division=0),
    "specificity_authentic": cm[0, 0] / max(1, cm[0, 0] + cm[0, 1]),
}

print("Orden de clases:", CLASS_NAMES)
print("Matriz de confusión (filas=real, columnas=predicción):\n", cm)
print(json.dumps(metrics, indent=2))
print(classification_report(
    y_true, y_pred, labels=[0, 1],
    target_names=CLASS_NAMES, zero_division=0,
))

pd.DataFrame([metrics]).to_csv(report_dir / "metrics_test.csv", index=False)
pd.DataFrame(cm, index=CLASS_NAMES, columns=CLASS_NAMES).to_csv(
    report_dir / "confusion_matrix_test.csv"
)

# image_dataset_from_directory devuelve un tf.data.Dataset (y, tras prefetch,
# un PrefetchDataset), que no expone el atributo .file_paths. Reconstruimos
# las rutas con el mismo orden: clase indicada y nombres ordenados.
file_paths = []
for class_name in CLASS_NAMES:
    class_folder = crops_dir / "test" / class_name
    file_paths.extend(
        str(path) for path in sorted(class_folder.iterdir())
        if path.is_file() and path.suffix.lower() in {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
    )

if len(file_paths) != len(y_true) or len(file_paths) != len(probabilities):
    raise RuntimeError(
        "No coincide el número de rutas del test con las predicciones: "
        f"rutas={len(file_paths)}, etiquetas={len(y_true)}, predicciones={len(probabilities)}. "
        "El modelo y las métricas principales ya se guardaron antes de este paso."
    )

predictions = pd.DataFrame({
    "crop_path": file_paths,
    "probability_counterfeit": probabilities[:, 1],
    "predicted_class": [CLASS_NAMES[i] for i in y_pred],
    "true_class": [CLASS_NAMES[i] for i in y_true],
})
predictions.to_csv(report_dir / "predictions_test.csv", index=False)

train_loss = history1.history["loss"] + history2.history["loss"]
val_loss = history1.history["val_loss"] + history2.history["val_loss"]
train_acc = history1.history["accuracy"] + history2.history["accuracy"]
val_acc = history1.history["val_accuracy"] + history2.history["val_accuracy"]

fig, axes = plt.subplots(1, 2, figsize=(12, 4))
axes[0].plot(train_loss, label="Entrenamiento")
axes[0].plot(val_loss, label="Validación")
axes[0].set_title("Pérdida")
axes[0].set_xlabel("Época")
axes[0].legend()
axes[1].plot(train_acc, label="Entrenamiento")
axes[1].plot(val_acc, label="Validación")
axes[1].set_title("Exactitud")
axes[1].set_xlabel("Época")
axes[1].legend()
plt.tight_layout()
plt.savefig(report_dir / "training_curves.png", dpi=160)
plt.show()

print("\n[8/8] ENTRENAMIENTO COMPLETADO")
print("Modelo:", model_path)
print("Clases:", model_dir / "class_names.json")
print("Metadatos:", model_dir / "model_metadata.json")
print("Reportes:", report_dir)
print(
    "\nIMPORTANTE: las métricas corresponden a recortes del dataset internacional. "
    "No demuestran por sí solas rendimiento con fotos de celulares ni con empaques peruanos."
)
