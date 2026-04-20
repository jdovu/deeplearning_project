from pathlib import Path
import pandas as pd
from sklearn.model_selection import train_test_split

DATA_BASEPATH = '/Users/juliedovu/Desktop/CS435 Deep Learning/deeplearning_project/dataset_dr/dr-resized/'
IMAGE_BASEPATH = '/Users/juliedovu/Desktop/CS435 Deep Learning/deeplearning_project/dataset_dr/dr-resized/resized_train_cropped/'

def read_csv(fp):
    '''Reads the csv files and returns the data as a dataframe.
    Args:
        fp: filepath
    '''
    df = pd.read_csv(fp)
    return df

def save_csv(df, filename):
    '''Reads datafram and file name and creates a csv in the same folder.
    Args:
        df: dataframe
        filename: filename to create
    '''
    df.to_csv(DATA_BASEPATH + filename + '.csv', index=False)

def remove_column(df, column):
    '''Removes the column from the dataframe and returns new df'''
    new_df = df.drop(column, axis=1)
    return new_df

def add_column(df, column):
    '''Adds a new column to the dataframe and returns new df'''
    df[column] = pd.NA
    return df

def encode_label_binary(df):
    '''Encode the level label into binary and add it to the csv'''
    df['binary_label'] = (df['level'] > 1).astype(int)
    return df

def add_image_path(df):
    '''Create image path for each record and add it to the csv'''
    df['image_path'] = (IMAGE_BASEPATH + df['image'] + '.jpeg')

def split_data(X, Y, val_size=0.15, test_size=0.15, random_state=42):
    '''Split data into train/validation/test sets.
    Args:
        X: features (DataFrame or array)
        Y: target/labels (DataFrame or array)
        val_size: proportion of full data for validation (default 0.15)
        test_size: proportion of full data for testing (default 0.15)
        random_state: random seed (default 42)
    '''
    if val_size + test_size >= 1:
        raise ValueError('val_size + test_size must be less than 1')

    # First split: Split Test data and Validation + Test data.
    x_train_val, x_test, y_train_val, y_test = train_test_split(
        X,
        Y,
        test_size=test_size,
        random_state=random_state,
        stratify=Y,
    )

    # Second split: Split Validation data from Validation + Test data.
    val_relative = val_size / (1 - test_size)
    x_train, x_val, y_train, y_val = train_test_split(
        x_train_val,
        y_train_val,
        test_size=val_relative,
        random_state=random_state,
        stratify=y_train_val,
    )

    save_splits(x_train, x_val, x_test, y_train, y_val, y_test, DATA_BASEPATH)

def save_splits(x_train, x_val, x_test, y_train, y_val, y_test, base_path):
    '''Save train/val/test splits to separate CSVs.'''
    
    train_df = pd.DataFrame({'image_path': x_train, 'binary_label': y_train})
    val_df = pd.DataFrame({'image_path': x_val, 'binary_label': y_val})
    test_df = pd.DataFrame({'image_path': x_test, 'binary_label': y_test})

    train_df.to_csv(f'{base_path}/train_split.csv', index=False)
    val_df.to_csv(f'{base_path}/val_split.csv', index=False)
    test_df.to_csv(f'{base_path}/test_split.csv', index=False)
