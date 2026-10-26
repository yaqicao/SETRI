# coding: UTF-8
import time
import torch
import numpy as np
from train_eval_han import train
from importlib import import_module
import argparse
from utils_han import build_dataset, build_iterator, get_time_dif, validate_data_shape
import pandas as pd
import os

parser = argparse.ArgumentParser(description='Text Classification')
parser.add_argument('--model', type=str, required=True, help='choose a model: Bert, ERNIE')
args = parser.parse_args()


def save_error_predictions(config, model, data_iter, dataset_name, label_mapping=None):
    """Save samples with wrong predictions to Excel file"""
    model.eval()
    error_samples = []

    with torch.no_grad():
        for batch_idx, (texts, labels) in enumerate(data_iter):
            outputs = model(texts)
            predictions = torch.max(outputs.data, 1)[1].cpu().numpy()
            true_labels = labels.data.cpu().numpy()

            # Get input text (for BERT/HAN format)
            if len(texts) == 4:  # BERT/HAN format
                input_ids, attention_mask, token_type_ids, seq_lens = texts

                # For HAN format, we need to reconstruct original text (simplified version)
                # Note: This is only an approximate reconstruction, actual text may have slight differences
                batch_size = input_ids.shape[0]

                for i in range(batch_size):
                    if predictions[i] != true_labels[i]:
                        # Try to reconstruct text (take first few tokens of the first sentence)
                        sample_text = "HAN format text - original data required"
                        error_samples.append({
                            'batch_index': batch_idx,
                            'sample_index': i,
                            'text': sample_text,
                            'true_label': true_labels[i],
                            'predicted_label': predictions[i],
                            'true_label_name': config.class_list[true_labels[i]] if true_labels[i] < len(
                                config.class_list) else 'Unknown',
                            'predicted_label_name': config.class_list[predictions[i]] if predictions[i] < len(
                                config.class_list) else 'Unknown'
                        })

            elif len(texts) == 2:  # Traditional format
                x, seq_len = texts
                # Original text cannot be directly reconstructed for traditional format, only record indexes
                batch_size = x.shape[0]

                for i in range(batch_size):
                    if predictions[i] != true_labels[i]:
                        error_samples.append({
                            'batch_index': batch_idx,
                            'sample_index': i,
                            'text': f"Traditional format sample - batch{batch_idx}-sample{i}",
                            'true_label': true_labels[i],
                            'predicted_label': predictions[i],
                            'true_label_name': config.class_list[true_labels[i]] if true_labels[i] < len(
                                config.class_list) else 'Unknown',
                            'predicted_label_name': config.class_list[predictions[i]] if predictions[i] < len(
                                config.class_list) else 'Unknown'
                        })

    # Save to Excel
    if error_samples:
        df_errors = pd.DataFrame(error_samples)
        error_file_path = f'{dataset}/data/{dataset_name}_errors.xlsx'
        df_errors.to_excel(error_file_path, index=False)
        print(f"{dataset_name} samples with wrong predictions saved to: {error_file_path}")
        print(f"Total {len(error_samples)} wrongly predicted samples")
    else:
        print(f"No wrongly predicted samples in {dataset_name}")

    return len(error_samples)


def save_error_predictions_with_original_data(config, model, data_iter, dataset_name, original_data_path):
    """Save samples with wrong predictions to Excel file (using original raw data)"""
    model.eval()
    error_samples = []

    # Load original raw data
    try:
        original_df = pd.read_csv(original_data_path)
        print(f"Successfully loaded original data: {original_data_path}, total {len(original_df)} records")
    except Exception as e:
        print(f"Failed to load original data: {e}")
        return save_error_predictions(config, model, data_iter, dataset_name)

    with torch.no_grad():
        global_index = 0
        for batch_idx, (texts, labels) in enumerate(data_iter):
            outputs = model(texts)
            predictions = torch.max(outputs.data, 1)[1].cpu().numpy()
            true_labels = labels.data.cpu().numpy()

            batch_size = len(true_labels)

            for i in range(batch_size):
                if global_index < len(original_df):
                    if predictions[i] != true_labels[i]:
                        original_row = original_df.iloc[global_index]
                        error_samples.append({
                            'global_index': global_index,
                            'batch_index': batch_idx,
                            'sample_index': i,
                            'text': original_row['text'] if 'text' in original_row else str(original_row),
                            'true_label': true_labels[i],
                            'predicted_label': predictions[i],
                            'true_label_name': config.class_list[true_labels[i]] if true_labels[i] < len(
                                config.class_list) else 'Unknown',
                            'predicted_label_name': config.class_list[predictions[i]] if predictions[i] < len(
                                config.class_list) else 'Unknown'
                        })
                global_index += 1

    # Save to Excel
    if error_samples:
        df_errors = pd.DataFrame(error_samples)
        error_file_path = f'{dataset}/data/{dataset_name}_errors.xlsx'
        df_errors.to_excel(error_file_path, index=False)
        print(f"{dataset_name} samples with wrong predictions saved to: {error_file_path}")
        print(f"Total {len(error_samples)} wrongly predicted samples")

        # Save statistical information simultaneously
        error_stats = df_errors.groupby(['true_label_name', 'predicted_label_name']).size().reset_index(name='count')
        stats_file_path = f'{dataset}/data/{dataset_name}_error_stats.xlsx'
        error_stats.to_excel(stats_file_path, index=False)
        print(f"{dataset_name} error statistics saved to: {stats_file_path}")
    else:
        print(f"No wrongly predicted samples in {dataset_name}")

    return len(error_samples)


if __name__ == '__main__':
    dataset = 'our dataset'
    from utils_han import create_dataset_from_excel

    create_dataset_from_excel("our dataset/data/clinical dataset.xlsx")

    model_name = args.model  # bert

    x = import_module('models.' + model_name)
    config = x.Config(dataset)

    # Add required paths for BERT model
    if model_name.lower() in ['biobert_rnn_han_time_our']:
        config.is_pretrained = True
        # BERT model does not require vocab_path, but other paths are needed
        config.train_path = dataset + '/data/train.csv'
        config.dev_path = dataset + '/data/dev.csv'
        config.test_path = dataset + '/data/test.csv'
        # Read class list
        with open(dataset + '/data/class.txt', 'r', encoding='utf-8') as f:
            config.class_list = [line.strip() for line in f]
    else:
        config.is_pretrained = False
        config.vocab_path = dataset + '/data/vocab.pkl'  # vocab_path only required for non-BERT models

    np.random.seed(1)
    torch.manual_seed(1)
    torch.cuda.manual_seed_all(1)
    torch.backends.cudnn.deterministic = True

    start_time = time.time()
    print("Loading data...")
    # Modify receiving method: BERT returns 4 values (None, train, dev, test)
    _, train_data, dev_data, test_data = build_dataset(config)
    train_iter = build_iterator(train_data, config)
    dev_iter = build_iterator(dev_data, config)
    test_iter = build_iterator(test_data, config)
    time_dif = get_time_dif(start_time)
    print("Time usage:", time_dif)

    # Verify data shape
    try:
        validate_data_shape(train_iter, config)
    except Exception as e:
        print(f"Data shape verification failed: {e}")

    # train
    model = x.Model(config).to(config.device)
    train(config, model, train_iter, dev_iter, test_iter)

    # After training, save wrongly predicted samples
    print("\n" + "=" * 50)
    print("Start saving wrongly predicted samples...")
    print("=" * 50)

    # Ensure output directory exists
    os.makedirs(f'{dataset}/data', exist_ok=True)

    # Load best model
    try:
        model.load_state_dict(torch.load(config.save_path))
        print(f"Best model loaded: {config.save_path}")
    except Exception as e:
        print(f"Failed to load best model: {e}")
        print("Current model will be used for wrong prediction extraction")

    # Save wrong predictions for each dataset
    train_errors = save_error_predictions_with_original_data(config, model, train_iter, 'train', config.train_path)
    dev_errors = save_error_predictions_with_original_data(config, model, dev_iter, 'dev', config.dev_path)
    test_errors = save_error_predictions_with_original_data(config, model, test_iter, 'test', config.test_path)

    # Output summary
    print("\n" + "=" * 50)
    print("Wrong Prediction Summary:")
    print(f"Train set error count: {train_errors}")
    print(f"Dev set error count: {dev_errors}")
    print(f"Test set error count: {test_errors}")
    print(f"Total error count: {train_errors + dev_errors + test_errors}")
    print("=" * 50)