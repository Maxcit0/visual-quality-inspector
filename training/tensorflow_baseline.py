from __future__ import annotations

import argparse
from pathlib import Path


def main() -> None:
    parser = argparse.ArgumentParser(description="TensorFlow MobileNetV2 comparison baseline")
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--epochs", type=int, default=5)
    args = parser.parse_args()

    import tensorflow as tf

    train = tf.keras.utils.image_dataset_from_directory(
        args.data_dir / "train", image_size=(224, 224), batch_size=32
    )
    validation = tf.keras.utils.image_dataset_from_directory(
        args.data_dir / "validation", image_size=(224, 224), batch_size=32
    )
    base = tf.keras.applications.MobileNetV2(
        input_shape=(224, 224, 3), include_top=False, weights="imagenet"
    )
    base.trainable = False
    model = tf.keras.Sequential(
        [
            tf.keras.layers.Rescaling(1.0 / 127.5, offset=-1),
            base,
            tf.keras.layers.GlobalAveragePooling2D(),
            tf.keras.layers.Dense(len(train.class_names)),
        ]
    )
    model.compile(
        optimizer="adam",
        loss=tf.keras.losses.SparseCategoricalCrossentropy(from_logits=True),
        metrics=["accuracy"],
    )
    model.fit(train, validation_data=validation, epochs=args.epochs)
    Path("artifacts").mkdir(exist_ok=True)
    model.save("artifacts/tensorflow_baseline.keras")


if __name__ == "__main__":
    main()
