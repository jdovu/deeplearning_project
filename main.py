import helper
import model
import numpy as np
import os
import glob
import re
import shutil
import tensorflow as tf
from sklearn.utils.class_weight import compute_class_weight


FP_DATA_O = '/Users/juliedovu/Desktop/CS435 Deep Learning/deeplearning_project/dataset_dr/dr-resized/trainLabels_cropped.csv'
FP_DATA_C = '/Users/juliedovu/Desktop/CS435 Deep Learning/deeplearning_project/dataset_dr/dr-resized/trainLabels_prepared.csv'
FP_TRAIN = '/Users/juliedovu/Desktop/CS435 Deep Learning/deeplearning_project/dataset_dr/dr-resized/train_split.csv'
FP_VAL = '/Users/juliedovu/Desktop/CS435 Deep Learning/deeplearning_project/dataset_dr/dr-resized/val_split.csv'
FP_TEST = '/Users/juliedovu/Desktop/CS435 Deep Learning/deeplearning_project/dataset_dr/dr-resized/test_split.csv'
UPDATE_DATA = False
SPLIT_DATA = False

IMAGE_SIZE = (224, 224)
BATCH_SIZE = 32


##############################################################################################################
# Continue learning: train plus eval
#   - Set in deeplearning_project/main.py:
#   - TRAIN_BASELINE = True
#   - EVAL_FROM_CHECKPOINT = False (optional; eval still runs after training in your current code)
# Build visualizations from existing checkpoint only: eval without train
#   - Set in deeplearning_project/main.py:
#   - TRAIN_BASELINE = False
#   - EVAL_FROM_CHECKPOINT = True
# Do neither (just data/pipeline setup)
#   - Set both to False.
##############################################################################################################

# Train = True: build ConvNeXt Tiny with ImageNet, compile model, run training, apply class weights during training, save checkpoints and backup state each epoch, evaluate and prints metrics
TRAIN_BASELINE = False
# Evaluate = True: build and compiles ConvNeXt Tiny arch, finds newest weights checkpoint file, evaluate and prints metrics
EVAL_FROM_CHECKPOINT = False
# Choose training behavior: 'resume' continues from latest checkpoint, 'restart' starts at epoch 0.
TRAINING_MODE = 'resume'
# Number of additional epochs to run each training invocation.
BASELINE_EPOCHS = 3
CHECKPOINT_DIR = '/Users/juliedovu/Desktop/CS435 Deep Learning/deeplearning_project/checkpoints/baseline'
BACKUP_DIR = '/Users/juliedovu/Desktop/CS435 Deep Learning/deeplearning_project/checkpoints/baseline_backup'


def get_latest_checkpoint(checkpoint_dir):
    """Return the newest full-model checkpoint path, or None if not found."""
    ckpt_files = glob.glob(f'{checkpoint_dir}/*.keras')
    if not ckpt_files:
        return None
    ckpt_files.sort(key=os.path.getmtime)
    return ckpt_files[-1]


def get_latest_weights_checkpoint(checkpoint_dir):
    """Return newest legacy weights checkpoint path, or None if not found."""
    ckpt_files = glob.glob(f'{checkpoint_dir}/*.weights.h5')
    if not ckpt_files:
        return None
    ckpt_files.sort(key=os.path.getmtime)
    return ckpt_files[-1]


def get_checkpoint_epoch(ckpt_path):
    """Extract epoch number from checkpoint filename epoch_XX.keras or .weights.h5."""
    basename = os.path.basename(ckpt_path)
    match = re.search(r'epoch_(\d+)\.keras$', basename)
    if not match:
        match = re.search(r'epoch_(\d+)\.weights\.h5$', basename)
    if not match:
        return 0
    return int(match.group(1))

def main():
    if UPDATE_DATA:
        ######### Data prep #########
        df_o = helper.read_csv(FP_DATA_O)
        # Drop columns
        df_o = helper.remove_column(df_o, 'index')
        df_o = helper.remove_column(df_o, 'Unnamed: 0')
        # Add columns
        df_o = helper.add_column(df_o, 'binary_label')
        df_o = helper.add_column(df_o, 'image_path')

        print(sorted(df_o['level'].unique()))

        # Encode levels to binary
        helper.encode_label_binary(df_o)
        helper.add_image_path(df_o)

        print(sorted(df_o['binary_label'].unique()))
        counts = df_o['binary_label'].value_counts().sort_index()
        print(counts)

        helper.save_csv(df_o, 'trainLabels_prepared')
    
    df_c = helper.read_csv(FP_DATA_C)


    ######### Split data #########
    if SPLIT_DATA:
        X = df_c['image_path']
        Y = df_c['binary_label']
        helper.split_data(X, Y)

    train_df = helper.read_csv(FP_TRAIN)
    val_df = helper.read_csv(FP_VAL)
    test_df = helper.read_csv(FP_TEST)

    x_train = train_df['image_path']
    y_train = train_df['binary_label']

    x_val = val_df['image_path']
    y_val = val_df['binary_label']

    x_test = test_df['image_path']
    y_test = test_df['binary_label']

    ######### Build pipelines + Augmentation #########
    # Training=True will apply shuffle and augmentation; should only be for training data
    train_ds = model.build_image_pipeline(
        x_train,
        y_train,
        image_size=IMAGE_SIZE,
        batch_size=BATCH_SIZE,
        training=True,
    )
    val_ds = model.build_image_pipeline(
        x_val,
        y_val,
        image_size=IMAGE_SIZE,
        batch_size=BATCH_SIZE,
        training=False,
    )
    test_ds = model.build_image_pipeline(
        x_test,
        y_test,
        image_size=IMAGE_SIZE,
        batch_size=BATCH_SIZE,
        training=False,
    )


    ######### Class weights #########
    classes = np.array([0,1])
    weights = compute_class_weight(class_weight='balanced', classes=classes, y=y_train.to_numpy())
    class_weight = {0: float(weights[0]), 1: float(weights[1])}
    print('classweight: ', class_weight)

    baseline_model = None

    if TRAIN_BASELINE:
        os.makedirs(CHECKPOINT_DIR, exist_ok=True)

        if TRAINING_MODE not in ('resume', 'restart'):
            raise ValueError("TRAINING_MODE must be 'resume' or 'restart'")

        latest_ckpt = get_latest_checkpoint(CHECKPOINT_DIR)
        latest_weights_ckpt = get_latest_weights_checkpoint(CHECKPOINT_DIR)
        initial_epoch = 0

        if TRAINING_MODE == 'resume':
            os.makedirs(BACKUP_DIR, exist_ok=True)
            if latest_ckpt is not None:
                baseline_model = tf.keras.models.load_model(latest_ckpt)
                initial_epoch = get_checkpoint_epoch(latest_ckpt)
                print(f'Resuming training from checkpoint: {latest_ckpt}')
            elif latest_weights_ckpt is not None:
                baseline_model = model.build_convnext_tiny(
                    input_shape=(IMAGE_SIZE[0], IMAGE_SIZE[1], 3),
                    train_backbone=False,
                )
                model.compile_binary_model(baseline_model, learning_rate=1e-3)
                baseline_model.load_weights(latest_weights_ckpt)
                initial_epoch = get_checkpoint_epoch(latest_weights_ckpt)
                print(f'Resuming from legacy weights checkpoint: {latest_weights_ckpt}')
            else:
                # Phase 1: initialize pretrained ConvNeXt Tiny backbone.
                baseline_model = model.build_convnext_tiny(
                    input_shape=(IMAGE_SIZE[0], IMAGE_SIZE[1], 3),
                    train_backbone=False, # Freezes the pretrained backbone so only the new classifier head is trained.
                )
                # Phase 2: compile only when creating a fresh model.
                model.compile_binary_model(baseline_model, learning_rate=1e-3)
        else:
            if os.path.isdir(BACKUP_DIR):
                shutil.rmtree(BACKUP_DIR)
            os.makedirs(BACKUP_DIR, exist_ok=True)
            baseline_model = model.build_convnext_tiny(
                input_shape=(IMAGE_SIZE[0], IMAGE_SIZE[1], 3),
                train_backbone=False, # Freezes the pretrained backbone so only the new classifier head is trained.
            )
            model.compile_binary_model(baseline_model, learning_rate=1e-3)
            print('Starting fresh training from epoch 0 (restart mode).')

        target_epochs = initial_epoch + BASELINE_EPOCHS
        print(f'Training from epoch {initial_epoch} to {target_epochs}')

        callbacks = [
            tf.keras.callbacks.ModelCheckpoint(
                filepath=f'{CHECKPOINT_DIR}/epoch_{{epoch:02d}}.keras',
                save_best_only=False,
                verbose=1,
            ),
            tf.keras.callbacks.BackupAndRestore(
                backup_dir=BACKUP_DIR,
            ),
        ]

        ######### Train model #########
        model.train_model(
            baseline_model,
            train_ds,
            val_ds,
            initial_epoch=initial_epoch,
            epochs=target_epochs,
            class_weight=class_weight,
            callbacks=callbacks,
        )

    if EVAL_FROM_CHECKPOINT:
        latest_ckpt = get_latest_checkpoint(CHECKPOINT_DIR)
        latest_weights_ckpt = get_latest_weights_checkpoint(CHECKPOINT_DIR)
        if latest_ckpt is None and latest_weights_ckpt is None:
            raise FileNotFoundError(
                f'No checkpoint found in {CHECKPOINT_DIR}. Run training first with TRAIN_BASELINE=True.'
            )
        if latest_ckpt is not None:
            baseline_model = tf.keras.models.load_model(latest_ckpt)
            print(f'Loaded checkpoint for evaluation: {latest_ckpt}')
        else:
            baseline_model = model.build_convnext_tiny(
                input_shape=(IMAGE_SIZE[0], IMAGE_SIZE[1], 3),
                train_backbone=False,
            )
            model.compile_binary_model(baseline_model, learning_rate=1e-3)
            baseline_model.load_weights(latest_weights_ckpt)
            print(f'Loaded legacy weights for evaluation: {latest_weights_ckpt}')

    if TRAIN_BASELINE or EVAL_FROM_CHECKPOINT:
        ######### Result scores #########
        test_metrics = model.evaluate_model(baseline_model, test_ds)
        print('Baseline test metrics:', test_metrics)

    
    ######### Visualize #########
    

if __name__ == '__main__':
    main()