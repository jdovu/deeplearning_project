import tensorflow as tf


AUTOTUNE = tf.data.AUTOTUNE

_AUGMENTER = tf.keras.Sequential(
	[
		tf.keras.layers.RandomFlip("horizontal"),
		tf.keras.layers.RandomRotation(0.05),
		tf.keras.layers.RandomZoom(0.10),
	],
	name="train_augmenter",
)

GAUSSIAN_BLUR_PROB = 0.2 # 20% of all samples
GAUSSIAN_KERNEL_SIZE = 5
GAUSSIAN_SIGMA = 1.0


def _gaussian_kernel_2d(kernel_size=5, sigma=1.0):
	"""Create a normalized 2D Gaussian kernel."""
	axis = tf.range(-(kernel_size // 2), kernel_size // 2 + 1, dtype=tf.float32)
	xx, yy = tf.meshgrid(axis, axis)
	kernel = tf.exp(-(xx**2 + yy**2) / (2.0 * sigma**2))
	kernel /= tf.reduce_sum(kernel)
	return kernel


def _apply_gaussian_blur(image, kernel_size=5, sigma=1.0):
	"""Apply Gaussian blur to a single RGB image tensor."""
	kernel_2d = _gaussian_kernel_2d(kernel_size=kernel_size, sigma=sigma)
	kernel = tf.reshape(kernel_2d, [kernel_size, kernel_size, 1, 1])
	kernel = tf.tile(kernel, [1, 1, 3, 1])
	image_4d = tf.expand_dims(image, axis=0)
	blurred = tf.nn.depthwise_conv2d(image_4d, kernel, strides=[1, 1, 1, 1], padding="SAME")
	return tf.squeeze(blurred, axis=0)


def gaussian_blur(image, prob=0.5, kernel_size=5, sigma=1.0):
	"""Apply Gaussian blur with probability prob."""
	return tf.cond(
		tf.random.uniform(()) < prob,
		lambda: _apply_gaussian_blur(image, kernel_size=kernel_size, sigma=sigma),
		lambda: image,
	)


def _augment_train(image, label):
	"""Apply training-only augmentations."""
	image = _AUGMENTER(image, training=True)
	image = gaussian_blur(
		image,
		prob=GAUSSIAN_BLUR_PROB,
		kernel_size=GAUSSIAN_KERNEL_SIZE,
		sigma=GAUSSIAN_SIGMA,
	)
	return image, label


def _decode_resize_preprocess(image_path, label, image_size):
	"""Load an image from disk and resize it for model input."""
	image_bytes = tf.io.read_file(image_path)
	image = tf.io.decode_jpeg(image_bytes, channels=3)
	image = tf.image.resize(image, image_size)
	label = tf.cast(label, tf.float32)
	return image, label


def _make_decode_map_fn(image_size):
	"""Create a map function bound to a specific image size."""
	def _decode_map_fn(image_path, label):
		return _decode_resize_preprocess(image_path, label, image_size)

	return _decode_map_fn


def inspect_one_batch(ds):
	"""Checks for one dataset batch."""
	for images, labels in ds.take(1):
		print("images shape:", images.shape)
		print("images dtype:", images.dtype)
		print("min pixel:", tf.reduce_min(images).numpy())
		print("max pixel:", tf.reduce_max(images).numpy())
		print("labels shape:", labels.shape)
		print("labels dtype:", labels.dtype)
		print("unique labels in batch:", tf.unique(tf.cast(labels, tf.int32))[0].numpy())


def build_image_pipeline(
	image_paths,
	labels,
	image_size=(224, 224),
	batch_size=32,
	training=False,
	shuffle_buffer=1000,
):
	"""Create a tf.data pipeline for image classification. Set training to True if augmenting images"""
	ds = tf.data.Dataset.from_tensor_slices((image_paths, labels))

	if training:
		ds = ds.shuffle(shuffle_buffer, reshuffle_each_iteration=True)

	decode_map_fn = _make_decode_map_fn(image_size)
	ds = ds.map(
		decode_map_fn,
		num_parallel_calls=AUTOTUNE,
	)

	if training:
		ds = ds.map(_augment_train, num_parallel_calls=AUTOTUNE)

	ds = ds.batch(batch_size)
	ds = ds.prefetch(AUTOTUNE)
	return ds


def build_convnext_tiny(
	input_shape=(224, 224, 3),
	dropout_rate=0.2,
	train_backbone=False, # convnext tiny feature extraction layers
):
	"""Build a ConvNeXt Tiny binary classifier with ImageNet weights."""
	backbone = tf.keras.applications.ConvNeXtTiny(
		include_top=False, # load ConvNeXt Tiny without original 1000-class output layer
		weights="imagenet",
		input_shape=input_shape,
		pooling="avg",
	)
	backbone.trainable = train_backbone # frozen during inital training so only newly added binary class layer is trained

	inputs = tf.keras.Input(shape=input_shape)
	x = backbone(inputs, training=False)
	x = tf.keras.layers.Dropout(dropout_rate)(x)
	outputs = tf.keras.layers.Dense(1, activation="sigmoid")(x) # replace with binary prediction

	model = tf.keras.Model(inputs=inputs, outputs=outputs, name="convnext_tiny_binary")
	return model


def compile_binary_model(model, learning_rate=1e-3):
	"""Compile a binary classification model."""
	model.compile(
		optimizer=tf.keras.optimizers.Adam(learning_rate=learning_rate), # Adam optimizer
		loss=tf.keras.losses.BinaryCrossentropy(),
		metrics=[
			tf.keras.metrics.BinaryAccuracy(name="accuracy"),
			tf.keras.metrics.Precision(name="precision"),
			tf.keras.metrics.Recall(name="recall"),
			tf.keras.metrics.AUC(name="auc"),
		],
	)
	return model


def train_model(model, train_ds, val_ds, epochs=5, class_weight=None, callbacks=None, initial_epoch=0):
	"""Train a compiled model and return training history."""
	history = model.fit(
		train_ds,
		validation_data=val_ds,
		initial_epoch=initial_epoch,
		epochs=epochs,
		class_weight=class_weight,
		callbacks=callbacks,
	)
	return history


def evaluate_model(model, test_ds):
	"""Evaluate model on a held-out test dataset."""
	return model.evaluate(test_ds, return_dict=True)

def predict_model(model, test_ds):
	return model.predict(test_ds)



