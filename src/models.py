"""Keras model builders for the three architectures compared in the capstone.

Every builder's DEFAULT arguments reproduce the architecture described in the
paper (baseline). Notebook 04 (Model Optimization) varies the keyword arguments.
"""
import keras
import tensorflow as tf
from keras import layers, regularizers


def _adam(learning_rate):
    """Adam optimizer (paper baseline: Keras default learning rate 1e-3)."""
    return keras.optimizers.Adam(learning_rate=learning_rate)


# ---------------------------------------------------------------------------
# Data augmentation (used only during tuning in notebook 04)
# ---------------------------------------------------------------------------
@keras.saving.register_keras_serializable(package="ser")
class SpecAugment(layers.Layer):
    """SpecAugment-style masking (Park et al., 2019) applied only while training.

    Zeroes one random band of up to `freq_mask` Mel bins and one random span of
    up to `time_mask` frames per example. Inputs are standardized, so 0 equals
    the training mean. At inference time the layer is the identity.
    """

    def __init__(self, freq_mask=15, time_mask=20, freq_axis=1, time_axis=2, **kwargs):
        super().__init__(**kwargs)
        self.freq_mask, self.time_mask = freq_mask, time_mask
        self.freq_axis, self.time_axis = freq_axis, time_axis

    def _mask(self, x, axis, max_width):
        shape = tf.shape(x)
        batch, size = shape[0], shape[axis]
        width = tf.random.uniform([batch], 0, max_width + 1, dtype=tf.int32)
        start = tf.cast(tf.random.uniform([batch]) * tf.cast(size - width, tf.float32), tf.int32)
        pos = tf.range(size)[tf.newaxis, :]                                  # (1, size)
        band = (pos >= start[:, None]) & (pos < (start + width)[:, None])    # (batch, size)
        # Reshape the band so it broadcasts along `axis` of x.
        new_shape = [batch] + [1] * (len(x.shape) - 1)
        new_shape[axis] = size
        band = tf.reshape(band, new_shape)
        return tf.where(band, tf.zeros_like(x), x)

    def call(self, x, training=None):
        if not training:
            return x
        x = self._mask(x, self.freq_axis, self.freq_mask)
        return self._mask(x, self.time_axis, self.time_mask)

    def get_config(self):
        cfg = super().get_config()
        cfg.update(freq_mask=self.freq_mask, time_mask=self.time_mask,
                   freq_axis=self.freq_axis, time_axis=self.time_axis)
        return cfg


# ---------------------------------------------------------------------------
# Model 1 - MLP on 80-dim aggregated MFCCs
# ---------------------------------------------------------------------------
def build_mlp(input_dim, num_classes, hidden_units=(256, 128), dropouts=(0.4, 0.3),
              learning_rate=1e-3, l2=0.0):
    """Dense(256)-Dropout(0.4)-Dense(128)-Dropout(0.3)-Dense(8, softmax) by default."""
    reg = regularizers.l2(l2) if l2 else None
    model = keras.Sequential(name="MLP")
    model.add(keras.Input(shape=(input_dim,)))
    for units, rate in zip(hidden_units, dropouts):
        model.add(layers.Dense(units, activation="relu", kernel_regularizer=reg))
        model.add(layers.Dropout(rate))
    model.add(layers.Dense(num_classes, activation="softmax"))
    model.compile(optimizer=_adam(learning_rate), loss="categorical_crossentropy",
                  metrics=["accuracy"])
    return model


# ---------------------------------------------------------------------------
# Model 2 - CNN on 128 x 130 x 1 log-Mel spectrograms
# ---------------------------------------------------------------------------
def build_cnn(input_shape, num_classes, filters=(32, 64, 128), dense_units=128,
              dropout=0.4, learning_rate=1e-3, l2=0.0, spec_augment=False):
    """Three Conv2D(3x3)+BatchNorm blocks (max-pool after the first two),
    global average pooling, Dense(128)+Dropout(0.4), softmax output."""
    reg = regularizers.l2(l2) if l2 else None
    inp = keras.Input(shape=input_shape)
    x = SpecAugment(freq_axis=1, time_axis=2)(inp) if spec_augment else inp
    for i, f in enumerate(filters):
        x = layers.Conv2D(f, (3, 3), activation="relu", kernel_regularizer=reg)(x)
        x = layers.BatchNormalization()(x)
        if i < len(filters) - 1:          # no pooling after the last conv block
            x = layers.MaxPooling2D((2, 2))(x)
    x = layers.GlobalAveragePooling2D()(x)
    x = layers.Dense(dense_units, activation="relu", kernel_regularizer=reg)(x)
    x = layers.Dropout(dropout)(x)
    out = layers.Dense(num_classes, activation="softmax")(x)
    model = keras.Model(inp, out, name="CNN")
    model.compile(optimizer=_adam(learning_rate), loss="categorical_crossentropy",
                  metrics=["accuracy"])
    return model


# ---------------------------------------------------------------------------
# Model 3 - Transformer encoder on 130 frames x 128 Mel bins
# ---------------------------------------------------------------------------
def transformer_encoder(inputs, head_size=64, num_heads=4, ff_dim=128, dropout=0.1):
    """Pre-norm encoder block: LN -> MHSA -> residual -> LN -> FFN -> residual."""
    x = layers.LayerNormalization(epsilon=1e-6)(inputs)
    attn = layers.MultiHeadAttention(key_dim=head_size, num_heads=num_heads, dropout=dropout)(x, x)
    x = layers.Add()([inputs, attn])
    y = layers.LayerNormalization(epsilon=1e-6)(x)
    y = layers.Dense(ff_dim, activation="relu")(y)
    y = layers.Dropout(dropout)(y)
    y = layers.Dense(inputs.shape[-1])(y)    # project back to model width (128)
    return layers.Add()([x, y])


def build_transformer(input_shape, num_classes, num_blocks=2, head_size=64, num_heads=4,
                      ff_dim=128, attn_dropout=0.1, dense_units=128, dropout=0.4,
                      learning_rate=1e-3, spec_augment=False):
    """Two encoder blocks, global average pooling over time, Dense(128)+Dropout(0.4), softmax."""
    inp = keras.Input(shape=input_shape)
    # Sequence layout is (time, freq): time axis 1, frequency axis 2.
    x = SpecAugment(freq_axis=2, time_axis=1)(inp) if spec_augment else inp
    for _ in range(num_blocks):
        x = transformer_encoder(x, head_size, num_heads, ff_dim, attn_dropout)
    x = layers.GlobalAveragePooling1D()(x)
    x = layers.Dense(dense_units, activation="relu")(x)
    x = layers.Dropout(dropout)(x)
    out = layers.Dense(num_classes, activation="softmax")(x)
    model = keras.Model(inp, out, name="Transformer")
    model.compile(optimizer=_adam(learning_rate), loss="categorical_crossentropy",
                  metrics=["accuracy"])
    return model
