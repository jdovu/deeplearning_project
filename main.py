import helper
import model


FP_DATA_O = '/Users/juliedovu/Desktop/CS435 Deep Learning/deeplearning_project/dataset_dr/dr-resized/trainLabels_cropped.csv'
FP_DATA_C = '/Users/juliedovu/Desktop/CS435 Deep Learning/deeplearning_project/dataset_dr/dr-resized/trainLabels_prepared.csv'
UPDATE_DATA = False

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



    ######### Build pipelines #########



    ######### Augmentation #########



    ######### Class weights #########



    ######### Load ConvNeXt Tiny with ImageNet weights #########



    ######### Train model - transfer learning #########


    ######### Train model - RGB model #########


    ######### Train model - RGB + enhanced model #########


    ######### Result scores #########




if __name__ == '__main__':
    main()