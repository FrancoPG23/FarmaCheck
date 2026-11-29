"""
FarmaCheck IA — entrenamiento MobileNetV2 con Counterfeit Drugs 2.0 (Roboflow).

El dataset original está anotado para detección de objetos. Para mantener el modelo
aprobado (MobileNetV2 de clasificación), este script convierte cada bounding box
COCO en un recorte etiquetado como authentic o counterfeit.

No se entrena YOLO ni se cambia la arquitectura definida en el informe.
"""
import os
import json
import csv
import hashlib
from pathlib import Path

import numpy as np
import pandas as pd
import tensorflow as tf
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
CLASS_NAMES = ["authentic", "counterfeit"]  # índice 0 y 1; no cambiar el orden
SPLIT_NAMES = {"train": "train", "valid": "validation", "val": "validation",
               "validation": "validation", "test": "test"}

api_key = os.environ.get("ROBOFLOW_API_KEY")
if not api_key:
    raise RuntimeError(
        "Falta ROBOFLOW_API_KEY. En Colab, define la variable usando getpass "
        "en una celda antes de ejecutar este script. No publiques esa clave en GitHub."
    )

output_root = Path(os.environ.get(
    "FARMACHECK_OUTPUT_DIR",
    "/content/drive/MyDrive/FarmaCheckIA_Roboflow"
))
export_dir = output_root / "roboflow_coco_export"
crops_dir = output_root / "classification_crops"
model_dir = output_root / "models"
report_dir = output_root / "reports"
for directory in [output_root, export_dir, crops_dir, model_dir, report_dir]:
    directory.mkdir(parents=True, exist_ok=True)

print("TensorFlow:", tf.__version__)
print("Salida persistente:", output_root)

# 1) Descargar la versión 1 del dataset público en formato COCO.
# Roboflow usa la API key de la cuenta para autorizar la exportación.
print("\n[1/8] Descargando Counterfeit Drugs 2.0, versión 1, en formato COCO...")
rf = Roboflow(api_key=api_key)
project = rf.workspace("dacndatn").project("counterfeit-drugs-2.0-rros5-5nddv")
version = project.version(1)
dataset = version.download("coco", location=str(export_dir))
dataset_root = Path(dataset.location)
print("Dataset descargado en:", dataset_root)

# 2) Localizar los JSON COCO de train, valid y test.
annotation_files = []
for json_path in dataset_root.rglob("*.json"):
    try:
        with json_path.open("r", encoding="utf-8") as handle:
            payload = json.load(handle)
        if all(k in payload for k in ("images", "annotations", "categories")):
            annotation_files.append((json_path, payload))
    except (json.JSONDecodeError, OSError):
        continue

if not annotation_files:
    raise RuntimeError(
        "No se encontraron archivos COCO con images/annotations/categories. "
        "Revisa la estructura descargada en: " + str(dataset_root)
    )

def identify_split(annotation_path):
    for part in reversed(annotation_path.parts):
        key = part.lower()
        if key in SPLIT_NAMES:
            return SPLIT_NAMES[key]
    raise ValueError("No se pudo identificar el split de: " + str(annotation_path))

split_order = {"train": 0, "validation": 1, "test": 2}
annotation_files.sort(key=lambda item: split_order[identify_split(item[0])])

# Crear índice por nombre de archivo para resolver file_name de COCO.
all_image_paths = [
    p for p in dataset_root.rglob("*")
    if p.is_file() and p.suffix.lower() in {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
]
basename_index = {}
for path in all_image_paths:
    basename_index.setdefault(path.name, []).append(path)

def resolve_image(json_path, file_name):
    file_path = Path(file_name)
    candidates = [
        json_path.parent / file_path,
        json_path.parent / file_path.name,
        dataset_root / file_path,
        dataset_root / file_path.name,
    ]
    for candidate in candidates:
        if candidate.is_file():
            return candidate
    matches = basename_index.get(file_path.name, [])
    if len(matches) == 1:
        return matches[0]
    if len(matches) > 1:
        suffix_matches = [
            p for p in matches
            if str(p).replace("\\", "/").endswith(str(file_path).replace("\\", "/"))
        ]
        if len(suffix_matches) == 1:
            return suffix_matches[0]
    raise FileNotFoundError("No se pudo resolver la imagen COCO: " + str(file_name))

# 3) Convertir cada bounding box a un recorte de clasificación.
# Se mantiene el split original de Roboflow; no se vuelven a repartir imágenes.
print("\n[2/8] Convirtiendo bounding boxes COCO en recortes para MobileNetV2...")
for split in ("train", "validation", "test"):
    for class_name in CLASS_NAMES:
        (crops_dir / split / class_name).mkdir(parents=True, exist_ok=True)

records = []
seen_source_hashes = {}
duplicate_source_count = 0
skipped_annotations = 0
image_count_by_split = {"train": 0, "validation": 0, "test": 0}

for json_path, coco in annotation_files:
    split = identify_split(json_path)
    categories = {int(item["id"]): str(item["name"]).strip().lower()
                  for item in coco["categories"]}
    category_map = {}
    for category_id, name in categories.items():
        normalized = name.replace(" ", "_")
        if normalized in ("authentic", "counterfeit"):
            category_map[category_id] = normalized

    if set(category_map.values()) != set(CLASS_NAMES):
        raise ValueError(
            "Las clases COCO no coinciden con authentic/counterfeit. "
            f"Clases encontradas: {sorted(categories.values())}"
        )

    images_by_id = {int(item["id"]): item for item in coco["images"]}
    anns_by_image = {}
    for ann in coco["annotations"]:
        if ann.get("iscrowd", 0):
            continue
        anns_by_image.setdefault(int(ann["image_id"]), []).append(ann)

    for image_id, image_info in images_by_id.items():
        anns = anns_by_image.get(image_id, [])
        if not anns:
            continue
        image_path = resolve_image(json_path, image_info["file_name"])
        file_digest = hashlib.sha256(image_path.read_bytes()).hexdigest()
        if file_digest in seen_source_hashes:
            duplicate_source_count += 1
            continue
        seen_source_hashes[file_digest] = split

        with Image.open(image_path) as opened:
            source_image = opened.convert("RGB")
        width, height = source_image.size
        image_count_by_split[split] += 1

        for ann_index, ann in enumerate(anns):
            category_id = int(ann["category_id"])
            class_name = category_map.get(category_id)
            bbox = ann.get("bbox")
            if class_name is None or not bbox or len(bbox) != 4:
                skipped_annotations += 1
                continue

            x, y, box_w, box_h = map(float, bbox)
            if box_w <= 1 or box_h <= 1:
                skipped_annotations += 1
                continue

            # Margen pequeño alrededor de la caja para no cortar bordes del empaque.
            pad_x = box_w * 0.06
            pad_y = box_h * 0.06
            left = max(0, int(np.floor(x - pad_x)))
            top = max(0, int(np.floor(y - pad_y)))
            right = min(width, int(np.ceil(x + box_w + pad_x)))
            bottom = min(height, int(np.ceil(y + box_h + pad_y)))
            if right <= left or bottom <= top:
                skipped_annotations += 1
                continue

            crop = source_image.crop((left, top, right, bottom))
            crop_name = (
                f"{split}_{image_id}_ann{ann.get('id', ann_index)}_"
                f"{class_name}.jpg"
            )
            crop_path = crops_dir / split / class_name / crop_name
            crop.save(crop_path, quality=95)

            records.append({
                "crop_path": str(crop_path),
                "source_image": str(image_path),
                "source_split": split,
                "image_id": image_id,
                "annotation_id": ann.get("id", ann_index),
                "class_name": class_name,
                "label": CLASS_NAMES.index(class_name),
                "bbox_x": left, "bbox_y": top,
                "bbox_width": right - left, "bbox_height": bottom - top,
                "source_sha256": file_digest,
            })

manifest = pd.DataFrame(records)
if manifest.empty:
    raise RuntimeError("No se generaron recortes. Revisa las anotaciones y el formato COCO.")

manifest_path = report_dir / "roboflow_crops_manifest.csv"
manifest.to_csv(manifest_path, index=False)

counts = manifest.groupby(["source_split", "class_name"]).size().unstack(fill_value=0)
print("\nRecortes generados por split y clase:")
print(counts)
print("Imágenes fuente utilizadas:", image_count_by_split)
print("Fuentes duplicadas exactas omitidas entre/t dentro de splits:", duplicate_source_count)
print("Anotaciones omitidas:", skipped_annotations)
print("Manifiesto:", manifest_path)

# Validar que cada split tenga las dos clases. Si no, no producir métricas engañosas.
for split in ("train", "validation", "test"):
    split_counts = manifest[manifest["source_split"] == split]["class_name"].value_counts()
    missing = [name for name in CLASS_NAMES if split_counts.get(name, 0) == 0]
    if missing:
        raise RuntimeError(
            f"El split {split} no tiene recortes de: {missing}. "
            "No se debe continuar con una evaluación binaria incompleta."
        )

# 4) Crear datasets TensorFlow. Índice de salida: 0 authentic, 1 counterfeit.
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
class_weights_array = compute_class_weight(
    class_weight="balanced",
    classes=np.array([0, 1]),
    y=train_labels
)
class_weights = {0: float(class_weights_array[0]), 1: float(class_weights_array[1])}
print("Pesos de clase:", class_weights)

# 5) MobileNetV2: arquitectura y dos fases definidas en el informe.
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
# Preprocesamiento integrado en el propio modelo:
# la web deberá enviar RGB con rango 0–255, sin volver a normalizar.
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

# 6) Fase 1: cabeza clasificadora, base congelada, LR=1e-3.
print("\n[5/8] Fase 1: entrenamiento de la cabeza...")
model.compile(
    optimizer=tf.keras.optimizers.Adam(learning_rate=1e-3),
    loss="sparse_categorical_crossentropy",
    metrics=[tf.keras.metrics.SparseCategoricalAccuracy(name="accuracy")],
)
history1 = model.fit(
    train_ds, validation_data=val_ds, epochs=20,
    class_weight=class_weights, callbacks=callbacks
)

# 7) Fase 2: fine-tuning de las últimas 30 capas, LR=1e-5.
print("\n[6/8] Fase 2: fine-tuning...")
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
    class_weight=class_weights, callbacks=callbacks
)

# Guardar el mejor modelo seleccionado por validación.
if model_path.exists():
    model = tf.keras.models.load_model(model_path)
else:
    model.save(model_path)

with (model_dir / "class_names.json").open("w", encoding="utf-8") as file:
    json.dump(CLASS_NAMES, file, ensure_ascii=False, indent=2)

with (model_dir / "model_metadata.json").open("w", encoding="utf-8") as file:
    json.dump({
        "architecture": "MobileNetV2",
        "input_size": [224, 224],
        "class_names": CLASS_NAMES,
        "preprocessing": "tf.keras.applications.mobilenet_v2.preprocess_input inside model; input RGB 0-255",
        "dataset": "Counterfeit Drugs 2.0, Roboflow Universe, DACNDATN, version 1",
        "source_license": "CC BY 4.0",
        "task_adaptation": "COCO bounding-box crops converted to binary image classification",
        "split_source": "Original Roboflow train/valid/test split",
    }, file, ensure_ascii=False, indent=2)

# 8) Evaluación final en el test original de Roboflow.
print("\n[7/8] Evaluación en test...")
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
    target_names=CLASS_NAMES, zero_division=0
))

pd.DataFrame([metrics]).to_csv(report_dir / "metrics_test.csv", index=False)
pd.DataFrame(cm, index=CLASS_NAMES, columns=CLASS_NAMES).to_csv(
    report_dir / "confusion_matrix_test.csv"
)

# Guardar las predicciones y las curvas para documentar el informe.
test_manifest = manifest[manifest["source_split"] == "test"].reset_index(drop=True)
# image_dataset_from_directory is deterministic with shuffle=False; filenames are ordered.
file_paths = test_ds.file_paths
pred_df = pd.DataFrame({
    "crop_path": file_paths,
    "probability_counterfeit": probabilities[:, 1],
    "predicted_class": [CLASS_NAMES[i] for i in y_pred],
    "true_class": [CLASS_NAMES[i] for i in y_true],
})
pred_df.to_csv(report_dir / "predictions_test.csv", index=False)

train_loss = history1.history["loss"] + history2.history["loss"]
val_loss = history1.history["val_loss"] + history2.history["val_loss"]
train_acc = history1.history["accuracy"] + history2.history["accuracy"]
val_acc = history1.history["val_accuracy"] + history2.history["val_accuracy"]

fig, axes = plt.subplots(1, 2, figsize=(12, 4))
axes[0].plot(train_loss, label="Train")
axes[0].plot(val_loss, label="Validation")
axes[0].set_title("Loss")
axes[0].set_xlabel("Epoch")
axes[0].legend()
axes[1].plot(train_acc, label="Train")
axes[1].plot(val_acc, label="Validation")
axes[1].set_title("Accuracy")
axes[1].set_xlabel("Epoch")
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
    "\nIMPORTANTE: estas métricas corresponden a recortes anotados del dataset internacional. "
    "No demuestran por sí solas rendimiento con fotos de celulares o empaques vendidos en Perú."
)
