from __future__ import annotations

import argparse
import json
import pickle
import random
import time
import warnings
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Tuple

try:
    import numpy as np
except ImportError:
    np = None

try:
    import pandas as pd
except ImportError:
    pd = None

try:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
except ImportError:
    matplotlib = None
    plt = None

try:
    from PIL import Image, ImageEnhance, ImageOps
except ImportError:
    Image = None
    ImageEnhance = None
    ImageOps = None

try:
    from skimage.feature import hog
except ImportError:
    hog = None

try:
    from sklearn.ensemble import RandomForestClassifier
    from sklearn.metrics import (
        accuracy_score,
        classification_report,
        confusion_matrix,
        precision_recall_fscore_support,
    )
    from sklearn.model_selection import train_test_split
    from sklearn.neighbors import KNeighborsClassifier
    from sklearn.pipeline import Pipeline
    from sklearn.preprocessing import StandardScaler
    from sklearn.svm import LinearSVC
except ImportError:
    RandomForestClassifier = None
    accuracy_score = None
    classification_report = None
    confusion_matrix = None
    precision_recall_fscore_support = None
    train_test_split = None
    KNeighborsClassifier = None
    Pipeline = None
    StandardScaler = None
    LinearSVC = None


warnings.filterwarnings("ignore")


CLASS_NAMES: Dict[int, str] = {
    0: "Speed limit 20 km/h",
    1: "Speed limit 30 km/h",
    2: "Speed limit 50 km/h",
    3: "Speed limit 60 km/h",
    4: "Speed limit 70 km/h",
    5: "Speed limit 80 km/h",
    6: "End of speed limit 80 km/h",
    7: "Speed limit 100 km/h",
    8: "Speed limit 120 km/h",
    9: "No passing",
    10: "No passing for vehicles over 3.5 tons",
    11: "Right-of-way at the next intersection",
    12: "Priority road",
    13: "Yield",
    14: "Stop",
    15: "No vehicles",
    16: "Vehicles over 3.5 tons prohibited",
    17: "No entry",
    18: "General caution",
    19: "Dangerous curve to the left",
    20: "Dangerous curve to the right",
    21: "Double curve",
    22: "Bumpy road",
    23: "Slippery road",
    24: "Road narrows on the right",
    25: "Road work",
    26: "Traffic signals",
    27: "Pedestrians",
    28: "Children crossing",
    29: "Bicycles crossing",
    30: "Beware of ice or snow",
    31: "Wild animals crossing",
    32: "End of all speed and passing limits",
    33: "Turn right ahead",
    34: "Turn left ahead",
    35: "Ahead only",
    36: "Go straight or right",
    37: "Go straight or left",
    38: "Keep right",
    39: "Keep left",
    40: "Roundabout mandatory",
    41: "End of no passing",
    42: "End of no passing by vehicles over 3.5 tons",
}


@dataclass
class MetricResult:
    model_name: str
    accuracy: float
    precision: float
    recall: float
    f1_score: float
    train_seconds: float

    def to_dict(self) -> Dict[str, float | str]:
        return {
            "Model": self.model_name,
            "Accuracy": self.accuracy,
            "Precision": self.precision,
            "Recall": self.recall,
            "F1-score": self.f1_score,
            "TrainTimeSeconds": self.train_seconds,
        }


def check_common_dependencies() -> None:
    missing = []
    dependency_map = {
        "numpy": np,
        "pandas": pd,
        "matplotlib": plt,
        "Pillow": Image,
        "scikit-image": hog,
        "scikit-learn": accuracy_score,
    }
    for name, module in dependency_map.items():
        if module is None:
            missing.append(name)
    if missing:
        joined = ", ".join(missing)
        raise ImportError(
            "Ban can cai dat cac thu vien sau truoc khi chay script: "
            f"{joined}. Xem file requirements.txt."
        )


def check_tensorflow_dependency() -> None:
    try:
        import tensorflow  # noqa: F401
    except ImportError as exc:
        raise ImportError(
            "TensorFlow chua duoc cai dat. Hay cai bang `pip install tensorflow` "
            "hoac `pip install -r requirements.txt`."
        ) from exc


def set_seed(seed: int) -> None:
    random.seed(seed)
    if np is not None:
        np.random.seed(seed)


def create_output_dirs(output_dir: Path) -> Dict[str, Path]:
    directories = {
        "root": output_dir,
        "figures": output_dir / "figures",
        "models": output_dir / "models",
        "results": output_dir / "results",
        "cache": output_dir / "cache",
    }
    for directory in directories.values():
        directory.mkdir(parents=True, exist_ok=True)
    return directories


def load_metadata(csv_path: Path, data_dir: Path) -> pd.DataFrame:
    dataframe = pd.read_csv(csv_path)
    dataframe["ClassId"] = dataframe["ClassId"].astype(int)
    dataframe["Path"] = dataframe["Path"].apply(lambda x: str((data_dir / Path(x)).resolve()))
    return dataframe


def stratified_sample(dataframe: pd.DataFrame, max_samples: Optional[int], seed: int) -> pd.DataFrame:
    if max_samples is None or len(dataframe) <= max_samples:
        return dataframe.reset_index(drop=True)
    sampled, _ = train_test_split(
        dataframe,
        train_size=max_samples,
        stratify=dataframe["ClassId"],
        random_state=seed,
    )
    return sampled.reset_index(drop=True)


def print_dataset_summary(train_df: pd.DataFrame, test_df: pd.DataFrame) -> None:
    total_images = len(train_df) + len(test_df)
    num_classes = train_df["ClassId"].nunique()
    train_counts = train_df["ClassId"].value_counts().sort_index()

    print("=" * 80)
    print("TONG QUAN DU LIEU GTSRB")
    print("=" * 80)
    print(f"Tong so anh (Train + Test): {total_images}")
    print(f"So anh train: {len(train_df)}")
    print(f"So anh test: {len(test_df)}")
    print(f"So lop (class): {num_classes}")
    print(f"So anh it nhat trong 1 class: {train_counts.min()}")
    print(f"So anh nhieu nhat trong 1 class: {train_counts.max()}")
    print("=" * 80)


def crop_with_roi(image: Image.Image, row: pd.Series) -> Image.Image:
    if {"Roi.X1", "Roi.Y1", "Roi.X2", "Roi.Y2"}.issubset(row.index):
        x1 = int(max(0, row["Roi.X1"]))
        y1 = int(max(0, row["Roi.Y1"]))
        x2 = int(max(x1 + 1, row["Roi.X2"]))
        y2 = int(max(y1 + 1, row["Roi.Y2"]))
        x2 = min(x2, image.width)
        y2 = min(y2, image.height)
        if x2 > x1 and y2 > y1:
            return image.crop((x1, y1, x2, y2))
    return image


def load_pil_image(row: pd.Series, image_size: int, use_roi: bool = True) -> Image.Image:
    with Image.open(row["Path"]) as raw_image:
        image = raw_image.convert("RGB")
    if use_roi:
        image = crop_with_roi(image, row)
    return image.resize((image_size, image_size))


def image_to_array(image: Image.Image) -> np.ndarray:
    return np.asarray(image, dtype=np.uint8)


def plot_label_distribution(counts: pd.Series, title: str, output_path: Path) -> None:
    plt.figure(figsize=(14, 6))
    plt.bar(counts.index.astype(str), counts.values, color="#2E86AB")
    plt.title(title)
    plt.xlabel("Class ID")
    plt.ylabel("So luong anh")
    plt.xticks(rotation=90)
    plt.tight_layout()
    plt.savefig(output_path, dpi=200)
    plt.close()


def plot_random_samples(
    dataframe: pd.DataFrame,
    output_path: Path,
    image_size: int,
    use_roi: bool,
    num_images: int = 16,
    seed: int = 42,
) -> None:
    sample_df = dataframe.sample(n=min(num_images, len(dataframe)), random_state=seed)
    rows = 4
    cols = 4
    fig, axes = plt.subplots(rows, cols, figsize=(12, 12))
    axes = axes.flatten()

    for axis, (_, row) in zip(axes, sample_df.iterrows()):
        image = load_pil_image(row, image_size=image_size, use_roi=use_roi)
        axis.imshow(image)
        axis.set_title(f"Class {row['ClassId']}")
        axis.axis("off")

    for axis in axes[len(sample_df) :]:
        axis.axis("off")

    plt.tight_layout()
    plt.savefig(output_path, dpi=200)
    plt.close()


def zoom_image(image: Image.Image, zoom_factor: float = 1.2) -> Image.Image:
    width, height = image.size
    new_width = int(width / zoom_factor)
    new_height = int(height / zoom_factor)
    left = (width - new_width) // 2
    top = (height - new_height) // 2
    right = left + new_width
    bottom = top + new_height
    cropped = image.crop((left, top, right, bottom))
    return cropped.resize((width, height))


def plot_augmentation_examples(
    dataframe: pd.DataFrame,
    output_path: Path,
    image_size: int,
    use_roi: bool,
) -> None:
    row = dataframe.sample(n=1, random_state=42).iloc[0]
    original = load_pil_image(row, image_size=image_size, use_roi=use_roi)
    rotated = original.rotate(15)
    flipped = ImageOps.mirror(original)
    zoomed = zoom_image(original, zoom_factor=1.25)
    bright = ImageEnhance.Brightness(original).enhance(1.35)

    images = [original, rotated, flipped, zoomed, bright]
    titles = ["Original", "Rotation", "Flip", "Zoom", "Brightness"]

    fig, axes = plt.subplots(1, 5, figsize=(18, 4))
    for axis, image, title in zip(axes, images, titles):
        axis.imshow(image)
        axis.set_title(title)
        axis.axis("off")

    plt.tight_layout()
    plt.savefig(output_path, dpi=200)
    plt.close()


def run_eda(
    train_df: pd.DataFrame,
    test_df: pd.DataFrame,
    output_dirs: Dict[str, Path],
    image_size: int,
    use_roi: bool,
) -> None:
    train_counts = train_df["ClassId"].value_counts().sort_index()
    test_counts = test_df["ClassId"].value_counts().sort_index()

    stats_df = pd.DataFrame(
        {
            "ClassId": train_counts.index,
            "TrainCount": train_counts.values,
            "TestCount": test_counts.reindex(train_counts.index, fill_value=0).values,
            "ClassName": [CLASS_NAMES[class_id] for class_id in train_counts.index],
        }
    )
    stats_df.to_csv(output_dirs["results"] / "class_statistics.csv", index=False)

    plot_label_distribution(
        train_counts,
        "Phan phoi nhan trong tap Train",
        output_dirs["figures"] / "train_label_distribution.png",
    )
    plot_label_distribution(
        test_counts,
        "Phan phoi nhan trong tap Test",
        output_dirs["figures"] / "test_label_distribution.png",
    )
    plot_random_samples(
        train_df,
        output_dirs["figures"] / "sample_images.png",
        image_size=image_size,
        use_roi=use_roi,
    )
    plot_augmentation_examples(
        train_df,
        output_dirs["figures"] / "augmentation_examples.png",
        image_size=image_size,
        use_roi=use_roi,
    )

    print("EDA da hoan tat. Da luu thong ke va hinh anh vao thu muc output.")


def rgb_to_grayscale(image_array: np.ndarray) -> np.ndarray:
    return np.dot(image_array[..., :3], [0.299, 0.587, 0.114]).astype(np.float32)


def extract_hog_vector(image_array: np.ndarray) -> np.ndarray:
    gray_image = rgb_to_grayscale(image_array)
    return hog(
        gray_image,
        orientations=9,
        pixels_per_cell=(8, 8),
        cells_per_block=(2, 2),
        block_norm="L2-Hys",
        transform_sqrt=True,
        feature_vector=True,
    )


def extract_hog_features(
    dataframe: pd.DataFrame,
    cache_path: Path,
    image_size: int,
    use_roi: bool,
) -> Tuple[np.ndarray, np.ndarray]:
    # Cache lai feature de tranh trich xuat HOG nhieu lan.
    if cache_path.exists():
        cached = np.load(cache_path)
        print(f"Su dung cache HOG: {cache_path}")
        return cached["features"], cached["labels"]

    feature_list: List[np.ndarray] = []
    labels: List[int] = []
    total = len(dataframe)

    for index, (_, row) in enumerate(dataframe.iterrows(), start=1):
        image = load_pil_image(row, image_size=image_size, use_roi=use_roi)
        image_array = image_to_array(image)
        feature_list.append(extract_hog_vector(image_array))
        labels.append(int(row["ClassId"]))

        if index % 2000 == 0 or index == total:
            print(f"[HOG] Da xu ly {index}/{total} anh")

    features = np.asarray(feature_list, dtype=np.float32)
    labels_array = np.asarray(labels, dtype=np.int32)
    np.savez_compressed(cache_path, features=features, labels=labels_array)
    return features, labels_array


def compute_metrics(
    model_name: str,
    y_true: np.ndarray,
    y_pred: np.ndarray,
    train_seconds: float,
) -> MetricResult:
    precision, recall, f1_score, _ = precision_recall_fscore_support(
        y_true,
        y_pred,
        average="macro",
        zero_division=0,
    )
    accuracy = accuracy_score(y_true, y_pred)

    return MetricResult(
        model_name=model_name,
        accuracy=float(accuracy),
        precision=float(precision),
        recall=float(recall),
        f1_score=float(f1_score),
        train_seconds=float(train_seconds),
    )


def plot_confusion_matrix(
    cm: np.ndarray,
    title: str,
    output_path: Path,
    normalize: bool = False,
) -> None:
    matrix = cm.astype(np.float64)
    if normalize:
        row_sums = matrix.sum(axis=1, keepdims=True)
        row_sums[row_sums == 0] = 1
        matrix = matrix / row_sums

    plt.figure(figsize=(12, 10))
    plt.imshow(matrix, interpolation="nearest", cmap="Blues")
    plt.title(title)
    plt.colorbar()

    tick_marks = np.arange(len(CLASS_NAMES))
    plt.xticks(tick_marks, tick_marks, rotation=90, fontsize=6)
    plt.yticks(tick_marks, tick_marks, fontsize=6)
    plt.xlabel("Predicted label")
    plt.ylabel("True label")
    plt.tight_layout()
    plt.savefig(output_path, dpi=200)
    plt.close()


def save_classification_report(output_path: Path, y_true: np.ndarray, y_pred: np.ndarray) -> None:
    report = classification_report(y_true, y_pred, zero_division=0)
    output_path.write_text(report, encoding="utf-8")


def train_hog_models(
    x_train: np.ndarray,
    y_train: np.ndarray,
    x_test: np.ndarray,
    y_test: np.ndarray,
    output_dirs: Dict[str, Path],
    seed: int,
) -> Tuple[List[MetricResult], str]:
    model_definitions = {
        "SVM": Pipeline(
            [
                ("scaler", StandardScaler(with_mean=False)),
                ("classifier", LinearSVC(C=1.0, dual="auto", max_iter=10000, random_state=seed)),
            ]
        ),
        "Random Forest": RandomForestClassifier(
            n_estimators=300,
            random_state=seed,
            n_jobs=-1,
        ),
        "KNN": Pipeline(
            [
                ("scaler", StandardScaler(with_mean=False)),
                ("classifier", KNeighborsClassifier(n_neighbors=5, n_jobs=-1)),
            ]
        ),
    }

    results: List[MetricResult] = []
    best_model_name = ""
    best_model_f1 = -1.0

    for model_name, model in model_definitions.items():
        print(f"Bat dau train {model_name} voi dac trung HOG...")
        start_time = time.perf_counter()
        model.fit(x_train, y_train)
        train_seconds = time.perf_counter() - start_time

        predictions = model.predict(x_test)
        result = compute_metrics(model_name, y_test, predictions, train_seconds)
        results.append(result)

        with open(output_dirs["models"] / f"hog_{model_name.lower().replace(' ', '_')}.pkl", "wb") as file:
            pickle.dump(model, file)

        cm = confusion_matrix(y_test, predictions)
        plot_confusion_matrix(
            cm,
            title=f"Confusion Matrix - HOG + {model_name}",
            output_path=output_dirs["figures"] / f"cm_hog_{model_name.lower().replace(' ', '_')}.png",
            normalize=True,
        )
        save_classification_report(
            output_dirs["results"] / f"report_hog_{model_name.lower().replace(' ', '_')}.txt",
            y_test,
            predictions,
        )

        if result.f1_score > best_model_f1:
            best_model_f1 = result.f1_score
            best_model_name = model_name

        print(
            f"{model_name}: accuracy={result.accuracy:.4f}, "
            f"precision={result.precision:.4f}, recall={result.recall:.4f}, "
            f"f1={result.f1_score:.4f}, time={result.train_seconds:.2f}s"
        )

    return results, best_model_name


def save_metrics_csv(results: Iterable[MetricResult], output_path: Path) -> pd.DataFrame:
    dataframe = pd.DataFrame([result.to_dict() for result in results])
    dataframe.to_csv(output_path, index=False)
    return dataframe


def plot_grouped_metrics(dataframe: pd.DataFrame, title: str, output_path: Path) -> None:
    metric_columns = ["Accuracy", "Precision", "Recall", "F1-score"]
    model_names = dataframe["Model"].tolist()
    x_positions = np.arange(len(model_names))
    width = 0.2

    plt.figure(figsize=(12, 6))
    for index, metric_name in enumerate(metric_columns):
        plt.bar(
            x_positions + (index - 1.5) * width,
            dataframe[metric_name].values,
            width=width,
            label=metric_name,
        )

    plt.xticks(x_positions, model_names, rotation=15)
    plt.ylim(0, 1.05)
    plt.ylabel("Gia tri")
    plt.title(title)
    plt.legend()
    plt.tight_layout()
    plt.savefig(output_path, dpi=200)
    plt.close()


def plot_accuracy_bar(dataframe: pd.DataFrame, title: str, output_path: Path) -> None:
    plt.figure(figsize=(10, 6))
    plt.bar(dataframe["Model"], dataframe["Accuracy"], color="#F39C12")
    plt.ylim(0, 1.05)
    plt.ylabel("Accuracy")
    plt.title(title)
    plt.xticks(rotation=15)
    plt.tight_layout()
    plt.savefig(output_path, dpi=200)
    plt.close()


def get_tf_objects():
    import tensorflow as tf
    from tensorflow.keras import callbacks, layers, models, optimizers
    from tensorflow.keras.applications import EfficientNetB0, ResNet50, VGG16
    from tensorflow.keras.applications.efficientnet import preprocess_input as efficientnet_preprocess
    from tensorflow.keras.applications.resnet50 import preprocess_input as resnet_preprocess
    from tensorflow.keras.applications.vgg16 import preprocess_input as vgg_preprocess

    return {
        "tf": tf,
        "callbacks": callbacks,
        "layers": layers,
        "models": models,
        "optimizers": optimizers,
        "VGG16": VGG16,
        "ResNet50": ResNet50,
        "EfficientNetB0": EfficientNetB0,
        "vgg_preprocess": vgg_preprocess,
        "resnet_preprocess": resnet_preprocess,
        "efficientnet_preprocess": efficientnet_preprocess,
    }


def split_train_validation(
    train_df: pd.DataFrame,
    val_size: float,
    seed: int,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    train_part, val_part = train_test_split(
        train_df,
        test_size=val_size,
        stratify=train_df["ClassId"],
        random_state=seed,
    )
    return train_part.reset_index(drop=True), val_part.reset_index(drop=True)


def build_tf_dataset(
    dataframe: pd.DataFrame,
    image_size: int,
    batch_size: int,
    use_roi: bool,
    shuffle: bool,
    seed: int,
):
    tf_objects = get_tf_objects()
    tf = tf_objects["tf"]

    data = {
        "path": dataframe["Path"].astype(str).to_numpy(),
        "label": dataframe["ClassId"].astype("int32").to_numpy(),
    }

    has_roi = use_roi and {"Roi.X1", "Roi.Y1", "Roi.X2", "Roi.Y2"}.issubset(dataframe.columns)
    if has_roi:
        data["x1"] = dataframe["Roi.X1"].fillna(0).astype("int32").to_numpy()
        data["y1"] = dataframe["Roi.Y1"].fillna(0).astype("int32").to_numpy()
        data["x2"] = dataframe["Roi.X2"].fillna(0).astype("int32").to_numpy()
        data["y2"] = dataframe["Roi.Y2"].fillna(0).astype("int32").to_numpy()

    dataset = tf.data.Dataset.from_tensor_slices(data)

    def parse_example(example):
        image = tf.io.read_file(example["path"])
        image = tf.io.decode_png(image, channels=3)
        image = tf.cast(image, tf.float32)

        if has_roi:
            # Cat anh theo vung bien bao de giam nhieu nen.
            height = tf.shape(image)[0]
            width = tf.shape(image)[1]

            x1 = tf.clip_by_value(example["x1"], 0, tf.maximum(width - 1, 0))
            y1 = tf.clip_by_value(example["y1"], 0, tf.maximum(height - 1, 0))
            x2 = tf.clip_by_value(example["x2"], x1 + 1, width)
            y2 = tf.clip_by_value(example["y2"], y1 + 1, height)

            crop_width = tf.maximum(1, x2 - x1)
            crop_height = tf.maximum(1, y2 - y1)
            image = tf.image.crop_to_bounding_box(image, y1, x1, crop_height, crop_width)

        image = tf.image.resize(image, [image_size, image_size])
        return image, example["label"]

    if shuffle:
        dataset = dataset.shuffle(buffer_size=min(len(dataframe), 10000), seed=seed)

    dataset = dataset.map(parse_example, num_parallel_calls=tf.data.AUTOTUNE)
    dataset = dataset.batch(batch_size).prefetch(tf.data.AUTOTUNE)
    return dataset


def build_data_augmentation(layers):
    tf_objects = get_tf_objects()
    tf = tf_objects["tf"]
    augmentation_layers = [
        layers.RandomRotation(0.08),
        layers.RandomFlip("horizontal"),
        layers.RandomZoom(0.15),
    ]
    if hasattr(layers, "RandomBrightness"):
        augmentation_layers.append(layers.RandomBrightness(0.15))
    else:
        print("Canh bao: TensorFlow hien tai khong ho tro RandomBrightness. Bo qua buoc nay.")

    return tf.keras.Sequential(augmentation_layers, name="data_augmentation")


def build_basic_cnn(image_size: int, num_classes: int):
    tf_objects = get_tf_objects()
    layers = tf_objects["layers"]
    models = tf_objects["models"]
    optimizers = tf_objects["optimizers"]

    augmentation = build_data_augmentation(layers)

    inputs = layers.Input(shape=(image_size, image_size, 3))
    x = augmentation(inputs)
    x = layers.Rescaling(1.0 / 255.0)(x)
    x = layers.Conv2D(32, (3, 3), activation="relu", padding="same")(x)
    x = layers.MaxPooling2D((2, 2))(x)
    x = layers.Conv2D(64, (3, 3), activation="relu", padding="same")(x)
    x = layers.MaxPooling2D((2, 2))(x)
    x = layers.Conv2D(128, (3, 3), activation="relu", padding="same")(x)
    x = layers.MaxPooling2D((2, 2))(x)
    x = layers.Flatten()(x)
    x = layers.Dense(256, activation="relu")(x)
    x = layers.Dropout(0.3)(x)
    outputs = layers.Dense(num_classes, activation="softmax")(x)

    model = models.Model(inputs, outputs, name="basic_cnn")
    model.compile(
        optimizer=optimizers.Adam(learning_rate=1e-3),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )
    return model


def build_transfer_model(
    model_name: str,
    image_size: int,
    num_classes: int,
    pretrained: bool,
):
    tf_objects = get_tf_objects()
    layers = tf_objects["layers"]
    models = tf_objects["models"]
    optimizers = tf_objects["optimizers"]

    model_factories = {
        "VGG16": (tf_objects["VGG16"], tf_objects["vgg_preprocess"]),
        "ResNet50": (tf_objects["ResNet50"], tf_objects["resnet_preprocess"]),
        "EfficientNetB0": (
            tf_objects["EfficientNetB0"],
            tf_objects["efficientnet_preprocess"],
        ),
    }

    base_factory, preprocess_fn = model_factories[model_name]
    weights = "imagenet" if pretrained else None

    try:
        base_model = base_factory(
            include_top=False,
            weights=weights,
            input_shape=(image_size, image_size, 3),
        )
    except Exception as exc:
        print(
            f"Khong the tai pretrained weights cho {model_name}. "
            f"Script se fallback sang weights=None. Chi tiet: {exc}"
        )
        base_model = base_factory(
            include_top=False,
            weights=None,
            input_shape=(image_size, image_size, 3),
        )

    # Dong bang backbone pretrained, chi train phan classifier ben tren.
    base_model.trainable = False
    augmentation = build_data_augmentation(layers)

    inputs = layers.Input(shape=(image_size, image_size, 3))
    x = augmentation(inputs)
    x = layers.Lambda(preprocess_fn, name=f"{model_name.lower()}_preprocess")(x)
    x = base_model(x, training=False)
    x = layers.GlobalAveragePooling2D()(x)
    x = layers.Dense(256, activation="relu")(x)
    x = layers.Dropout(0.3)(x)
    outputs = layers.Dense(num_classes, activation="softmax")(x)

    model = models.Model(inputs, outputs, name=model_name.lower())
    model.compile(
        optimizer=optimizers.Adam(learning_rate=1e-4),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )
    return model


def plot_training_history(history, output_path: Path, title: str) -> None:
    history_dict = history.history
    epochs = range(1, len(history_dict["loss"]) + 1)

    plt.figure(figsize=(12, 5))

    plt.subplot(1, 2, 1)
    plt.plot(epochs, history_dict["loss"], label="Train Loss")
    plt.plot(epochs, history_dict["val_loss"], label="Val Loss")
    plt.title(f"{title} - Loss")
    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.legend()

    plt.subplot(1, 2, 2)
    plt.plot(epochs, history_dict["accuracy"], label="Train Accuracy")
    plt.plot(epochs, history_dict["val_accuracy"], label="Val Accuracy")
    plt.title(f"{title} - Accuracy")
    plt.xlabel("Epoch")
    plt.ylabel("Accuracy")
    plt.legend()

    plt.tight_layout()
    plt.savefig(output_path, dpi=200)
    plt.close()


def train_one_dl_model(
    model_name: str,
    model,
    train_dataset,
    val_dataset,
    test_dataset,
    y_test: np.ndarray,
    output_dirs: Dict[str, Path],
    epochs: int,
) -> Tuple[MetricResult, Path]:
    tf_objects = get_tf_objects()
    callbacks = tf_objects["callbacks"]

    weights_path = output_dirs["models"] / f"{model_name.lower()}_best.weights.h5"
    model_path = output_dirs["models"] / f"{model_name.lower()}_best.keras"
    callback_list = [
        callbacks.EarlyStopping(monitor="val_accuracy", patience=3, restore_best_weights=True),
        callbacks.ModelCheckpoint(
            filepath=weights_path,
            monitor="val_accuracy",
            save_best_only=True,
            save_weights_only=True,
        ),
    ]

    print(f"Bat dau train {model_name}...")
    start_time = time.perf_counter()
    history = model.fit(
        train_dataset,
        validation_data=val_dataset,
        epochs=epochs,
        callbacks=callback_list,
        verbose=1,
    )
    train_seconds = time.perf_counter() - start_time

    plot_training_history(
        history,
        output_dirs["figures"] / f"history_{model_name.lower()}.png",
        title=model_name,
    )

    # Nap lai trong so tot nhat tren validation truoc khi danh gia tap test.
    model.load_weights(weights_path)
    probabilities = model.predict(test_dataset, verbose=0)
    predictions = np.argmax(probabilities, axis=1)
    model.save(model_path)

    result = compute_metrics(model_name, y_test, predictions, train_seconds)

    cm = confusion_matrix(y_test, predictions)
    plot_confusion_matrix(
        cm,
        title=f"Confusion Matrix - {model_name}",
        output_path=output_dirs["figures"] / f"cm_{model_name.lower()}.png",
        normalize=True,
    )
    save_classification_report(
        output_dirs["results"] / f"report_{model_name.lower()}.txt",
        y_test,
        predictions,
    )

    print(
        f"{model_name}: accuracy={result.accuracy:.4f}, "
        f"precision={result.precision:.4f}, recall={result.recall:.4f}, "
        f"f1={result.f1_score:.4f}, time={result.train_seconds:.2f}s"
    )
    return result, model_path


def save_best_dl_metadata(
    best_model_name: str,
    best_model_path: Path,
    image_size: int,
    output_dirs: Dict[str, Path],
) -> None:
    metadata = {
        "best_model_name": best_model_name,
        "best_model_path": str(best_model_path.resolve()),
        "image_size": image_size,
        "class_names": CLASS_NAMES,
    }
    with open(output_dirs["results"] / "best_dl_model_info.json", "w", encoding="utf-8") as file:
        json.dump(metadata, file, indent=2)


def compare_level_2(
    hog_dataframe: pd.DataFrame,
    dl_dataframe: pd.DataFrame,
    best_hog_model_name: str,
    output_dirs: Dict[str, Path],
) -> None:
    best_hog_row = hog_dataframe[hog_dataframe["Model"] == best_hog_model_name]
    cnn_row = dl_dataframe[dl_dataframe["Model"] == "CNN"]
    if best_hog_row.empty or cnn_row.empty:
        return

    compare_df = pd.concat([best_hog_row, cnn_row], ignore_index=True)
    compare_df.to_csv(output_dirs["results"] / "level2_compare_hog_vs_cnn.csv", index=False)
    plot_grouped_metrics(
        compare_df,
        title="So sanh Level 2: HOG + best model vs CNN",
        output_path=output_dirs["figures"] / "level2_hog_vs_cnn.png",
    )


def parse_arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Pipeline hoan chinh cho bai toan GTSRB")
    parser.add_argument("--data-dir", type=str, default=".", help="Thu muc chua Train.csv, Test.csv")
    parser.add_argument("--output-dir", type=str, default="gtsrb_outputs", help="Thu muc luu ket qua")
    parser.add_argument("--image-size", type=int, default=64, help="Kich thuoc resize anh")
    parser.add_argument("--batch-size", type=int, default=64, help="Batch size cho deep learning")
    parser.add_argument("--epochs", type=int, default=10, help="So epoch")
    parser.add_argument("--val-size", type=float, default=0.2, help="Ti le validation")
    parser.add_argument("--seed", type=int, default=42, help="Random seed")
    parser.add_argument("--max-train", type=int, default=None, help="Gioi han so mau train de test nhanh")
    parser.add_argument("--max-test", type=int, default=None, help="Gioi han so mau test de test nhanh")
    parser.add_argument("--no-roi", action="store_true", help="Khong crop theo ROI")
    parser.add_argument("--run-eda", action="store_true", help="Chi chay EDA")
    parser.add_argument("--run-hog", action="store_true", help="Chi chay HOG + ML")
    parser.add_argument("--run-dl", action="store_true", help="Chi chay Deep Learning")
    parser.add_argument(
        "--no-pretrained",
        action="store_true",
        help="Tat pretrained weights cho VGG16/ResNet50/EfficientNetB0",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_arguments()
    check_common_dependencies()
    set_seed(args.seed)

    run_eda_flag = args.run_eda
    run_hog_flag = args.run_hog
    run_dl_flag = args.run_dl
    if not any([run_eda_flag, run_hog_flag, run_dl_flag]):
        run_eda_flag = True
        run_hog_flag = True
        run_dl_flag = True

    data_dir = Path(args.data_dir).resolve()
    output_dirs = create_output_dirs(Path(args.output_dir).resolve())
    use_roi = not args.no_roi

    train_df = load_metadata(data_dir / "Train.csv", data_dir)
    test_df = load_metadata(data_dir / "Test.csv", data_dir)

    train_df = stratified_sample(train_df, args.max_train, args.seed)
    test_df = stratified_sample(test_df, args.max_test, args.seed)

    print_dataset_summary(train_df, test_df)

    with open(output_dirs["results"] / "class_names.json", "w", encoding="utf-8") as file:
        json.dump(CLASS_NAMES, file, indent=2)

    if run_eda_flag:
        run_eda(
            train_df=train_df,
            test_df=test_df,
            output_dirs=output_dirs,
            image_size=args.image_size,
            use_roi=use_roi,
        )

    hog_results: List[MetricResult] = []
    best_hog_model_name = ""

    if run_hog_flag:
        x_train_hog, y_train_hog = extract_hog_features(
            train_df,
            output_dirs["cache"] / f"hog_train_{args.image_size}_{'roi' if use_roi else 'full'}.npz",
            image_size=args.image_size,
            use_roi=use_roi,
        )
        x_test_hog, y_test_hog = extract_hog_features(
            test_df,
            output_dirs["cache"] / f"hog_test_{args.image_size}_{'roi' if use_roi else 'full'}.npz",
            image_size=args.image_size,
            use_roi=use_roi,
        )

        hog_results, best_hog_model_name = train_hog_models(
            x_train_hog,
            y_train_hog,
            x_test_hog,
            y_test_hog,
            output_dirs,
            seed=args.seed,
        )
        hog_dataframe = save_metrics_csv(hog_results, output_dirs["results"] / "hog_metrics.csv")
        plot_grouped_metrics(
            hog_dataframe,
            title="So sanh HOG + SVM vs Random Forest vs KNN",
            output_path=output_dirs["figures"] / "level1_hog_models.png",
        )
        print(f"Model tot nhat voi HOG: {best_hog_model_name}")

    dl_results: List[MetricResult] = []

    if run_dl_flag:
        check_tensorflow_dependency()
        tf_objects = get_tf_objects()
        tf = tf_objects["tf"]

        train_part, val_part = split_train_validation(train_df, val_size=args.val_size, seed=args.seed)
        train_dataset = build_tf_dataset(
            train_part,
            image_size=args.image_size,
            batch_size=args.batch_size,
            use_roi=use_roi,
            shuffle=True,
            seed=args.seed,
        )
        val_dataset = build_tf_dataset(
            val_part,
            image_size=args.image_size,
            batch_size=args.batch_size,
            use_roi=use_roi,
            shuffle=False,
            seed=args.seed,
        )
        test_dataset = build_tf_dataset(
            test_df,
            image_size=args.image_size,
            batch_size=args.batch_size,
            use_roi=use_roi,
            shuffle=False,
            seed=args.seed,
        )
        y_test = test_df["ClassId"].to_numpy()

        dl_model_builders = {
            "CNN": lambda: build_basic_cnn(args.image_size, num_classes=len(CLASS_NAMES)),
            "VGG16": lambda: build_transfer_model(
                "VGG16",
                image_size=args.image_size,
                num_classes=len(CLASS_NAMES),
                pretrained=not args.no_pretrained,
            ),
            "ResNet50": lambda: build_transfer_model(
                "ResNet50",
                image_size=args.image_size,
                num_classes=len(CLASS_NAMES),
                pretrained=not args.no_pretrained,
            ),
            "EfficientNetB0": lambda: build_transfer_model(
                "EfficientNetB0",
                image_size=args.image_size,
                num_classes=len(CLASS_NAMES),
                pretrained=not args.no_pretrained,
            ),
        }

        best_dl_result: Optional[MetricResult] = None
        best_dl_model_path: Optional[Path] = None

        for model_name, builder in dl_model_builders.items():
            tf.keras.backend.clear_session()
            model = builder()
            result, model_path = train_one_dl_model(
                model_name=model_name,
                model=model,
                train_dataset=train_dataset,
                val_dataset=val_dataset,
                test_dataset=test_dataset,
                y_test=y_test,
                output_dirs=output_dirs,
                epochs=args.epochs,
            )
            dl_results.append(result)

            if best_dl_result is None or result.f1_score > best_dl_result.f1_score:
                best_dl_result = result
                best_dl_model_path = model_path

        dl_dataframe = save_metrics_csv(dl_results, output_dirs["results"] / "deep_learning_metrics.csv")
        plot_accuracy_bar(
            dl_dataframe,
            title="So sanh Accuracy giua cac mo hinh Deep Learning",
            output_path=output_dirs["figures"] / "deep_learning_accuracy.png",
        )
        plot_grouped_metrics(
            dl_dataframe,
            title="So sanh 4 metric cua cac mo hinh Deep Learning",
            output_path=output_dirs["figures"] / "deep_learning_metrics.png",
        )

        if best_dl_result is not None and best_dl_model_path is not None:
            save_best_dl_metadata(
                best_dl_result.model_name,
                best_dl_model_path,
                image_size=args.image_size,
                output_dirs=output_dirs,
            )
            print(f"Model Deep Learning tot nhat: {best_dl_result.model_name}")

    if hog_results:
        hog_dataframe = pd.read_csv(output_dirs["results"] / "hog_metrics.csv")
    else:
        hog_dataframe = None

    if dl_results:
        dl_dataframe = pd.read_csv(output_dirs["results"] / "deep_learning_metrics.csv")
    else:
        dl_dataframe = None

    if hog_dataframe is not None and dl_dataframe is not None and best_hog_model_name:
        compare_level_2(
            hog_dataframe=hog_dataframe,
            dl_dataframe=dl_dataframe,
            best_hog_model_name=best_hog_model_name,
            output_dirs=output_dirs,
        )

    print("Da hoan tat pipeline. Kiem tra thu muc output de xem ket qua.")


if __name__ == "__main__":
    main()
