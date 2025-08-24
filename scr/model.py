import warnings
import tensorflow as tf 
from preprocessing import create_data_generators
from directions import MODEL_PATH

warnings.filterwarnings("ignore")

def CNN_model(input_shape = (224,224,3)):

    model = tf.keras.Sequential([
        tf.keras.layers.Conv2D(filters = 32, kernel_size=(3,3), activation='relu', padding='same', input_shape=input_shape),
        tf.keras.layers.BatchNormalization(),
        tf.keras.layers.MaxPooling2D(pool_size=(2,2)),

        tf.keras.layers.Conv2D(filters = 64, kernel_size=(3,3), activation='relu', padding='same'),
        tf.keras.layers.BatchNormalization(),
        tf.keras.layers.MaxPooling2D(pool_size=(2,2)),
        tf.keras.layers.Dropout(0.3),

        tf.keras.layers.Conv2D(filters = 128, kernel_size=(3,3), activation='relu', padding='same'),
        tf.keras.layers.BatchNormalization(),
        tf.keras.layers.MaxPooling2D(pool_size=(2,2)),
        tf.keras.layers.Dropout(0.3),

        tf.keras.layers.Conv2D(filters = 256, kernel_size=(3,3), activation='relu', padding='same'),
        tf.keras.layers.BatchNormalization(),
        tf.keras.layers.GlobalAveragePooling2D(),

        tf.keras.layers.Flatten(),
        tf.keras.layers.Dense(units=128, activation='relu'),
        tf.keras.layers.Dropout(0.4),
        tf.keras.layers.Dense(units=1, activation='sigmoid')
    ])
    model.summary()
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=1e-4),
        loss='binary_crossentropy',
        metrics=[tf.keras.metrics.AUC(name='auroc'),
                 tf.keras.metrics.Recall(name='recall'),
                 tf.keras.metrics.Precision(name='precision')]
    )
    return model


def build_densenet(input_shape=(224,224,3)):
    base = tf.keras.applications.DenseNet121(
        weights='imagenet', 
        include_top=False, 
        input_shape=input_shape
    )
    base.trainable = False
    model = tf.keras.models.Sequential([
        base,
        tf.keras.layers.GlobalAveragePooling2D(),
        tf.keras.layers.Dropout(0.4),
        tf.keras.layers.Dense(1,activation='sigmoid')
    ])
    model.compile(optimizer=tf.keras.optimizers.Adam(1e-4),
                  loss='binary_crossentropy',
                  metrics=[tf.keras.metrics.AUC(name='auroc'),
                           tf.keras.metrics.Recall(name='recall'),
                           tf.keras.metrics.Precision(name='precision')])
    return model


if __name__ == "__main__":

    use_transfer_learning = True
    color_mode = "rgb" if use_transfer_learning else "grayscale"
    input_shape = (224,224,3) if use_transfer_learning else (224,224,1)

    train_gen, val_gen, test_gen, class_weights = create_data_generators()

    model = build_densenet(input_shape) if use_transfer_learning else CNN_model(input_shape)

    
    history = model.fit(
        train_gen,
        validation_data=val_gen,
        epochs=20,
        class_weight=class_weights,
        callbacks=[
            tf.keras.callbacks.EarlyStopping(
                monitor='val_auroc', patience=3, restore_best_weights=True
            )
        ]
    )

results = model.evaluate(test_gen)
print("Test Results:", dict(zip(model.metrics_names, results)))
model.save(MODEL_PATH)
