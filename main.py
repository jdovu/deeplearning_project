### Some code was added/written with assistance from AI to generate workflows that enabled restart/resume training due to resource/timing constraints to train the model each time a change was made.
import helper
import model
import json
import numpy as np
import os
import glob
import re
import shutil
import tensorflow as tf
from sklearn.utils.class_weight import compute_class_weight
from sklearn.metrics import confusion_matrix
import seaborn as sns
import matplotlib.pyplot as plt   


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
#   - EVAL_FROM_CHECKPOINT = False
# Build visualizations from existing checkpoint only: eval without train
#   - Set in deeplearning_project/main.py:
#   - TRAIN_BASELINE = False
#   - EVAL_FROM_CHECKPOINT = True
# Do neither (just data/pipeline setup)
#   - Set both to False.
##############################################################################################################

# Train = True: build ConvNeXt Tiny with ImageNet, compile model, run training, apply class weights during training, save checkpoints and backup state each epoch, evaluate and prints metrics
TRAIN_BASELINE = True
# Evaluate = True: build and compiles ConvNeXt Tiny arch, finds newest weights checkpoint file, evaluate and prints metrics
EVAL_FROM_CHECKPOINT = False
# Choose training behavior: 'resume' continues from latest checkpoint, 'restart' starts at epoch 0.
TRAINING_MODE = 'resume'
# Number of additional epochs to run each training invocation.
BASELINE_EPOCHS = 4
CHECKPOINT_DIR = '/Users/juliedovu/Desktop/CS435 Deep Learning/deeplearning_project/checkpoints/baseline'
BACKUP_DIR = '/Users/juliedovu/Desktop/CS435 Deep Learning/deeplearning_project/checkpoints/baseline_backup'
HISTORY_FILE = '/Users/juliedovu/Desktop/CS435 Deep Learning/deeplearning_project/checkpoints/baseline/training_history.json'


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


def load_training_history(history_file):
    """Load saved Keras history data, or return None if it does not exist."""
    if not os.path.exists(history_file):
        return None

    with open(history_file, 'r') as history_handle:
        return json.load(history_handle)


def merge_training_history(existing_history, new_history):
    """Append a new training run onto an existing history dictionary."""
    if existing_history is None:
        return {key: list(values) for key, values in new_history.items()}

    merged_history = {key: list(values) for key, values in existing_history.items()}
    for key, values in new_history.items():
        merged_history.setdefault(key, [])
        merged_history[key].extend(values)

    return merged_history


def save_training_history(history_file, history_data):
    """Persist Keras history data to disk as JSON."""
    with open(history_file, 'w') as history_handle:
        json.dump(history_data, history_handle)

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
    history_data = None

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
                input_shape=(IMAGE_SIZE[0], IMAGE_SIZE[1], 3), # Size and format of images (224, 224, 3)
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
        previous_history = load_training_history(HISTORY_FILE) if TRAINING_MODE == 'resume' else None
        history_train = model.train_model(
            baseline_model,
            train_ds,
            val_ds,
            initial_epoch=initial_epoch,
            epochs=target_epochs,
            class_weight=class_weight,
            callbacks=callbacks,
        )
        history_data = merge_training_history(previous_history, history_train.history)
        save_training_history(HISTORY_FILE, history_data)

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

    if history_data is None:
        history_data = load_training_history(HISTORY_FILE)

    
    ######### Visualize #########
    if history_data is not None:
        ## View the Accuracy
        plt.figure()
        plt.plot(history_data['accuracy'], label='accuracy')
        plt.plot(history_data['val_accuracy'], label='val_accuracy')
        plt.xlabel('Epoch')
        plt.ylabel('Accuracy')
        plt.ylim([0.5, 1])
        plt.legend(loc='lower right')

        plt.figure()
        plt.plot(history_data['precision'], label='precision')
        plt.plot(history_data['val_precision'], label='val_prevision')
        plt.xlabel('Epoch')
        plt.ylabel('Precision')
        plt.ylim([0.5, 1])
        plt.legend(loc='lower right')

        plt.figure()
        plt.plot(history_data['recall'], label='recall')
        plt.plot(history_data['val_recall'], label='val_recall')
        plt.xlabel('Epoch')
        plt.ylabel('Recall')
        plt.ylim([0.5, 1])
        plt.legend(loc='lower right')

        plt.figure()
        plt.plot(history_data['auc'], label='auc')
        plt.plot(history_data['val_auc'], label='val_auc')
        plt.xlabel('Epoch')
        plt.ylabel('AUC')
        plt.ylim([0.5, 1])
        plt.legend(loc='lower right')
    else:
        print('Skipping training history plots because no training history is available.')

    ######### Predict #########
    if TRAIN_BASELINE or EVAL_FROM_CHECKPOINT:
        CNNpredictions = model.predict_model(baseline_model, test_ds)
        print(CNNpredictions)
        print(CNNpredictions.shape)

        ## ---------------------------------------------------------
        ## View the test accuracy using a Confusion Matrix
        ## - --------------------------------------------------------
        Pred_Max_Values = (np.squeeze(np.array(CNNpredictions)) >= 0.5).astype(int)
        print(Pred_Max_Values)
        test_label = y_test.to_numpy()
        CNN_CM=confusion_matrix(test_label, Pred_Max_Values)
        print(CNN_CM)

        #########################################
        ## Pretty Confusion Matrix........................
        #######################################
    
        class_names = ['No DR', 'DR']
        fig, ax = plt.subplots(figsize=(15,15)) 
        sns.heatmap(CNN_CM, annot=True, fmt='g', ax=ax, annot_kws={'size': 18})
        #annot=True to annotate cells, ftm='g' to disable scientific notation
        # annot_kws si size  of font in heatmap
        # labels, title and ticks
        ax.set_xlabel('Predicted labels') 
        ax.set_ylabel('True labels')
        ax.set_title('Confusion Matrix: NN') 
        ax.xaxis.set_ticklabels(class_names,rotation=90, fontsize = 18)
        ax.yaxis.set_ticklabels(class_names,rotation=0, fontsize = 18)
        plt.show()
    

if __name__ == '__main__':
    main()