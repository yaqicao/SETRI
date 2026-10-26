# coding: UTF-8
import os
import re
from sre_parse import Tokenizer
import torch
import numpy as np
import pickle as pkl
from tqdm import tqdm
import time
from datetime import timedelta
import pandas as pd
from sklearn.model_selection import train_test_split

MAX_VOCAB_SIZE = 10000  # Vocabulary size limit
UNK, PAD = '<UNK>', '<PAD>'  # Unknown token, padding token


def create_dataset_from_excel(file_path):
    """Create dataset from Excel file and save as CSV format"""
    # Read Excel file
    df = pd.read_excel(file_path, sheet_name=0)  # Specify sheet index

    # Merge Question and Answer columns
    df['text'] = "Question: " + df['Question'] + " Answer: " + df['Answer']

    # Create label mapping
    unique_labels = sorted(df['label'].unique())
    label_mapping = {orig: idx for idx, orig in enumerate(unique_labels)}

    # Apply label mapping
    df['mapped_label'] = df['label'].map(label_mapping)

    # Split dataset (70% train, 15% dev, 15% test)
    train_df, temp_df = train_test_split(df, test_size=0.3, stratify=df['label'], random_state=42)
    dev_df, test_df = train_test_split(temp_df, test_size=0.5, stratify=temp_df['label'], random_state=42)

    # Create directory
    os.makedirs('our dataset', exist_ok=True)

    # Save as CSV (use mapped labels)
    train_df[['text', 'mapped_label']].to_csv('our dataset/data/train.csv', index=False)
    dev_df[['text', 'mapped_label']].to_csv('our dataset/data/dev.csv', index=False)
    test_df[['text', 'mapped_label']].to_csv('our dataset/data/test.csv', index=False)

    print("Dataset creation finished:")
    print(f"- Train set: {len(train_df)} samples")
    print(f"- Dev set: {len(dev_df)} samples")
    print(f"- Test set: {len(test_df)} samples")
    print(f"- Total label categories: {len(unique_labels)}")

    # Save label mapping
    with open('our dataset/data/label_mapping.pkl', 'wb') as f:
        pkl.dump(label_mapping, f)

    # Create class list file
    with open('our dataset/data/class.txt', 'w', encoding='utf-8') as f:
        f.write('\n'.join(str(label) for label in unique_labels))


def build_vocab(file_path, tokenizer, max_size, min_freq):
    """Build vocabulary dictionary"""
    vocab_dic = {}
    df = pd.read_csv(file_path)

    for text in tqdm(df['text'], desc="Building vocabulary"):
        for word in tokenizer(text):
            vocab_dic[word] = vocab_dic.get(word, 0) + 1

    # Filter and sort vocabulary tokens
    vocab_list = sorted([(word, count) for word, count in vocab_dic.items() if count >= min_freq],
                        key=lambda x: x[1], reverse=True)[:max_size]

    # Generate vocabulary index dict
    vocab_dic = {word: idx for idx, (word, _) in enumerate(vocab_list)}
    vocab_dic.update({UNK: len(vocab_dic), PAD: len(vocab_dic) + 1})

    return vocab_dic


def split_sentences(text):
    """Improved sentence splitting function"""
    # Split sentences with multiple punctuation marks
    sentences = re.split(r'[.!?。！？]', text)
    # Filter empty and too short sentences
    sentences = [s.strip() for s in sentences if len(s.strip()) > 10]
    return sentences


def build_dataset(config, use_word=False):
    """Build dataset - support BERT pre-trained models"""
    # For BERT/ERNIE pre-trained models
    if hasattr(config, 'is_pretrained') and config.is_pretrained:
        return build_pretrained_dataset(config)

    # Original processing flow for non-pre-trained models
    if use_word:
        tokenizer = lambda x: x.split(' ')  # Split by space, word-level tokenization
    else:
        tokenizer = lambda x: [y for y in x]  # char-level tokenization

    # Load or build vocabulary
    if os.path.exists(config.vocab_path):
        print(f"Load pre-built vocabulary: {config.vocab_path}")
        vocab = pkl.load(open(config.vocab_path, 'rb'))
    else:
        print("Construct new vocabulary...")
        vocab = build_vocab(config.train_path, tokenizer=tokenizer,
                            max_size=MAX_VOCAB_SIZE, min_freq=1)
        pkl.dump(vocab, open(config.vocab_path, 'wb'))

    print(f"Vocabulary size: {len(vocab)}")

    def load_dataset(path, pad_size=32):
        """Load dataset file"""
        contents = []
        df = pd.read_csv(path)

        for _, row in tqdm(df.iterrows(), total=len(df), desc=f"Processing dataset: {os.path.basename(path)}"):
            text = row['text']
            label = row['mapped_label']

            words_line = []
            token = tokenizer(text)
            seq_len = len(token)

            # Pad or truncate sequence to fixed length
            if pad_size:
                if len(token) < pad_size:
                    token.extend([PAD] * (pad_size - len(token)))
                else:
                    token = token[:pad_size]
                    seq_len = pad_size

            # Convert tokens to index numbers
            for word in token:
                words_line.append(vocab.get(word, vocab.get(UNK)))

            contents.append((words_line, int(label), seq_len))

        return contents

    # Load train, dev and test datasets
    train = load_dataset(config.train_path, config.pad_size)
    dev = load_dataset(config.dev_path, config.pad_size)
    test = load_dataset(config.test_path, config.pad_size)

    return vocab, train, dev, test


# New function for BERT dataset processing
def build_pretrained_dataset(config):
    """Build dataset for pre-trained models (e.g. BERT)"""
    from pytorch_pretrained import BertTokenizer
    tokenizer = BertTokenizer.from_pretrained(config.bert_path)

    def load_dataset(path, pad_size=config.pad_size):
        contents = []
        df = pd.read_csv(path)

        for _, row in tqdm(df.iterrows(), total=len(df), desc=f"Processing dataset: {os.path.basename(path)}"):
            text = row['text']
            label = row['mapped_label']

            # Tokenize full text (no sentence splitting)
            tokens = tokenizer.tokenize(text)

            # Truncate to max length (reserve space for  and )
            if len(tokens) > pad_size - 2:
                tokens = tokens[:pad_size - 2]

            # Add special tokens
            tokens = ["[CLS]"] + tokens + ["[SEP]"]
            input_ids = tokenizer.convert_tokens_to_ids(tokens)

            # Create attention mask
            attention_mask = [1] * len(input_ids)

            # Create token type ids (all 0 for single sentence task)
            token_type_ids = [0] * len(input_ids)

            # Pad to fixed length
            pad_length = pad_size - len(input_ids)
            if pad_length > 0:
                input_ids = input_ids + [0] * pad_length
                attention_mask = attention_mask + [0] * pad_length
                token_type_ids = token_type_ids + [0] * pad_length

            # Actual valid length (exclude padding)
            seq_len = len(tokens)

            # Each sample returns 4 elements now, no sentence-level structure required
            contents.append((input_ids, attention_mask, token_type_ids, label, seq_len))

        return contents

    print(f"Using pre-trained vocabulary: {config.bert_path}")

    # Get vocabulary size
    try:
        vocab_size = tokenizer.vocab_size
    except AttributeError:
        vocab_size = len(tokenizer.vocab)

    print(f"Vocabulary size: {vocab_size}")

    # Load datasets
    train = load_dataset(config.train_path, config.pad_size)
    dev = load_dataset(config.dev_path, config.pad_size)
    test = load_dataset(config.test_path, config.pad_size)

    return None, train, dev, test


class DatasetIterater(object):
    """Dataset iterator - support BERT input and HAN input"""

    def __init__(self, batches, batch_size, device):
        self.batch_size = batch_size
        self.batches = batches
        self.n_batches = len(batches) // batch_size
        self.residue = False

        if len(batches) % batch_size != 0:
            self.residue = True

        self.index = 0
        self.device = device

    def _to_tensor(self, datas):
        """Convert data to tensor"""
        # Check if data follows BERT format (5 elements)
        if len(datas[0]) == 5:
            input_ids = torch.LongTensor([_[0] for _ in datas]).to(self.device)
            attention_mask = torch.LongTensor([_[1] for _ in datas]).to(self.device)
            token_type_ids = torch.LongTensor([_[2] for _ in datas]).to(self.device)
            labels = torch.LongTensor([_[3] for _ in datas]).to(self.device)
            seq_lens = torch.LongTensor([_[4] for _ in datas]).to(self.device)
            return (input_ids, attention_mask, token_type_ids, seq_lens), labels

        # Non-BERT format data (3 elements)
        else:
            x = torch.LongTensor([_[0] for _ in datas]).to(self.device)
            y = torch.LongTensor([_[1] for _ in datas]).to(self.device)
            seq_len = torch.LongTensor([_[2] for _ in datas]).to(self.device)
            return (x, seq_len), y

    def __next__(self):
        if self.residue and self.index == self.n_batches:
            batches = self.batches[self.index * self.batch_size: len(self.batches)]
            self.index += 1
            batches = self._to_tensor(batches)
            return batches

        elif self.index >= self.n_batches:
            self.index = 0
            raise StopIteration
        else:
            batches = self.batches[self.index * self.batch_size: (self.index + 1) * self.batch_size]
            self.index += 1
            batches = self._to_tensor(batches)
            return batches

    def __iter__(self):
        return self

    def __len__(self):
        if self.residue:
            return self.n_batches + 1
        else:
            return self.n_batches


def build_iterator(dataset, config):
    """Construct data iterator"""
    return DatasetIterater(dataset, config.batch_size, config.device)


def get_time_dif(start_time):
    """Calculate elapsed time"""
    end_time = time.time()
    time_dif = end_time - start_time
    return timedelta(seconds=int(round(time_dif)))


# New data validation function - newly modified
def validate_data_shape(data_iter, config):
    """Verify data shape correctness and print token examples"""
    print("Verifying data shapes...")
    for i, (inputs, labels) in enumerate(data_iter):
        if i >= 2:  # Only check first 2 batches
            break

        print(f"\n=== Batch {i} ===")
        print(f"Labels shape: {labels.shape}")
        print(f"Labels values (first 10): {labels[:10].cpu().numpy()}")

        if len(inputs) == 4:  # BERT/HAN format
            input_ids, attention_mask, token_type_ids, seq_lens = inputs
            print(f"Input IDs shape: {input_ids.shape}")
            print(f"Attention Mask shape: {attention_mask.shape}")
            print(f"Token Type IDs shape: {token_type_ids.shape}")
            print(f"Seq Lens shape: {seq_lens.shape}")

            # Print detailed info of the first sample
            print(f"\n--- Detailed info of sample 0 ---")
            print(f"Sample 0 - Input ID shape: {input_ids[0].shape}")
            print(f"Sample 0 - Sequence length: {seq_lens[0]}")

            # Print token info of the first sentence
            if input_ids.dim() >= 3:  # HAN format [batch, sentences, tokens]
                print(f"\nToken info of first sentence in first sample:")
                print(f"Token IDs (first 64): {input_ids[0, 0, :64].cpu().numpy()}")
                print(f"Token IDs (first 64): {input_ids[0, 1, :64].cpu().numpy()}")
                print(f"Token IDs (first 64): {input_ids[0, 2, :64].cpu().numpy()}")
                print(f"Token IDs (first 64): {input_ids[0, 3, :64].cpu().numpy()}")
                print(f"Token IDs (first 64): {input_ids[0, 4, :64].cpu().numpy()}")
                print(f"Token IDs (first 64): {input_ids[0, 5, :64].cpu().numpy()}")
                print(f"Token IDs (first 64): {input_ids[0, 6, :64].cpu().numpy()}")
                print(f"Token IDs (first 64): {input_ids[0, 7, :64].cpu().numpy()}")
                print(f"Token IDs (first 64): {input_ids[0, 8, :64].cpu().numpy()}")
                print(f"Attention Mask (first 20): {attention_mask[0, 0, :20].cpu().numpy()}")
                print(f"Token Type IDs (first 20): {token_type_ids[0, 0, :20].cpu().numpy()}")

                # Try to decode tokens if tokenizer is available
                try:
                    from pytorch_pretrained import BertTokenizer
                    tokenizer = BertTokenizer.from_pretrained(config.bert_path)
                    tokens = tokenizer.convert_ids_to_tokens(input_ids[0, 0, :64].cpu().numpy())
                    print(f"Tokens (first 20): {tokens}")
                    tokens = tokenizer.convert_ids_to_tokens(input_ids[0, 1, :64].cpu().numpy())
                    print(f"Tokens (first 20): {tokens}")
                    tokens = tokenizer.convert_ids_to_tokens(input_ids[0, 2, :64].cpu().numpy())
                    print(f"Tokens (first 20): {tokens}")
                    tokens = tokenizer.convert_ids_to_tokens(input_ids[0, 3, :64].cpu().numpy())
                    print(f"Tokens (first 20): {tokens}")
                    tokens = tokenizer.convert_ids_to_tokens(input_ids[0, 4, :64].cpu().numpy())
                    print(f"Tokens (first 20): {tokens}")
                    tokens = tokenizer.convert_ids_to_tokens(input_ids[0, 5, :64].cpu().numpy())
                    print(f"Tokens (first 20): {tokens}")
                    tokens = tokenizer.convert_ids_to_tokens(input_ids[0, 6, :64].cpu().numpy())
                    print(f"Tokens (first 20): {tokens}")
                    tokens = tokenizer.convert_ids_to_tokens(input_ids[0, 7, :64].cpu().numpy())
                    print(f"Tokens (first 20): {tokens}")
                    tokens = tokenizer.convert_ids_to_tokens(input_ids[0, 8, :64].cpu().numpy())
                    print(f"Tokens (first 20): {tokens}")
                except:
                    print("Failed to decode tokens (tokenizer may be missing)")

            # Check if shape matches expectation
            if hasattr(config, 'sent_pad_size') and input_ids.dim() == 3:
                expected_shape = (config.batch_size, config.sent_pad_size, config.pad_size)
                if input_ids.shape != expected_shape:
                    print(f"Warning: Input shape {input_ids.shape} does not match expected {expected_shape}")

        elif len(inputs) == 2:  # Traditional format
            x, seq_len = inputs
            print(f"Input shape: {x.shape}")
            print(f"Seq Len shape: {seq_len.shape}")

            # Print token info of first sample
            print(f"\nToken info of first sample:")
            print(f"Token IDs (first 20): {x[0, :20].cpu().numpy()}")
            print(f"Sequence length: {seq_len[0].item()}")

    return True


if __name__ == "__main__":
    # Sample configuration class
    class Config:
        def __init__(self):
            self.train_path = 'our dataset/data/train.csv'
            self.dev_path = 'our dataset/data/dev.csv'
            self.test_path = 'our dataset/data/test.csv'
            self.vocab_path = 'our dataset/data/vocab.pkl'
            self.pad_size = 128
            self.batch_size = 64
            self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')


    config = Config()

    # Build dataset
    vocab, train, dev, test = build_dataset(config)

    # Build data iterator
    train_iter = build_iterator(train, config)
    dev_iter = build_iterator(dev, config)
    test_iter = build_iterator(test, config)

    print("\nDataset loading completed:")
    print(f"- Train batches: {len(train_iter)}")
    print(f"- Dev batches: {len(dev_iter)}")
    print(f"- Test batches: {len(test_iter)}")