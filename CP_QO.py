import torch
import numpy as np
import pandas as pd
from torch.utils.data import Dataset, DataLoader, Subset
import torch.nn as nn
import torch.nn.functional as F
import os
from sklearn.model_selection import train_test_split
from pytorch_pretrained import BertModel, BertTokenizer

class Config(object):
    def __init__(self, model_weight_path, bert_path, pad_size=128, batch_size=32):
        self.model_weight_path = model_weight_path
        self.bert_path = bert_path
        current_dir = os.path.dirname(os.path.abspath(__file__))
        class_file_path = os.path.join(current_dir, 'class.txt')
        
        if os.path.exists(class_file_path):
            with open(class_file_path, 'r', encoding='utf-8') as f:
                self.class_list = [x.strip() for x in f.readlines()]
        else:
            try:
                dev_data_path = os.path.join(current_dir, 'dev_QO.csv')
                if os.path.exists(dev_data_path):
                    dev_df = pd.read_csv(dev_data_path, encoding='utf-8')
                    unique_labels = sorted(dev_df['mapped_label'].unique())
                    self.class_list = [str(label) for label in unique_labels]
                else:
                    self.class_list = ['101','102','103','104','105','106','109','110']
            except Exception:
                self.class_list = ['101','102','103','104','105','106','109','110']
        
        self.num_classes = len(self.class_list)
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        
        self.batch_size = batch_size
        self.pad_size = pad_size
        self.sent_pad_size = 10
        self.word_pad_size = 64
        
        self.hidden_size = 768
        self.rnn_hidden = 768
        self.num_layers = 1
        self.dropout = 0.1
        
        self.head_sentence_weight = 3
        self.tail_sentence_weight = 1
        self.after_question_weight = 3
        self.head_sentence_num = 2
        self.tail_sentence_num = 1
        self.tokenizer = BertTokenizer.from_pretrained(self.bert_path)

class WordLevelAttention(nn.Module):
    def __init__(self, config):
        super(WordLevelAttention, self).__init__()
        self.attention_size = config.rnn_hidden * 2
        self.w_word = nn.Parameter(torch.zeros(self.attention_size))
        self.word_fc = nn.Linear(self.attention_size, self.attention_size)
        self.word_lstm = nn.LSTM(
            config.hidden_size, 
            config.rnn_hidden, 
            config.num_layers,
            bidirectional=True, 
            batch_first=True
        )
        self.dropout = nn.Dropout(config.dropout)
        nn.init.uniform_(self.w_word, -0.1, 0.1)

    def forward(self, x, word_mask=None):
        word_out, _ = self.word_lstm(x)
        word_out = self.dropout(word_out)
        u_word = torch.tanh(self.word_fc(word_out))
        score_word = torch.matmul(u_word, self.w_word)
        if word_mask is not None:
            score_word = score_word.masked_fill(word_mask == 0, -1e9)
        att_word = F.softmax(score_word, dim=1)
        att_word = att_word.unsqueeze(2)
        weighted_word_out = word_out * att_word
        sentence_vector = torch.sum(weighted_word_out, dim=1)
        return sentence_vector, att_word.squeeze(2)

class SentenceLevelAttention(nn.Module):
    def __init__(self, config):
        super(SentenceLevelAttention, self).__init__()
        self.attention_size = config.rnn_hidden * 2
        self.w_sent = nn.Parameter(torch.zeros(self.attention_size))
        self.sent_fc = nn.Linear(self.attention_size, self.attention_size)
        
        self.sent_lstm = nn.LSTM(
            self.attention_size, 
            config.rnn_hidden, 
            config.num_layers,
            bidirectional=True, 
            batch_first=True
        )
        self.dropout = nn.Dropout(config.dropout)
        self.head_sentence_weight = config.head_sentence_weight
        self.tail_sentence_weight = config.tail_sentence_weight
        self.after_question_weight = config.after_question_weight
        self.head_sentence_num = config.head_sentence_num
        self.tail_sentence_num = config.tail_sentence_num
        nn.init.uniform_(self.w_sent, -0.1, 0.1)

    def compute_sentence_bias(self, batch_idx, sent_num, valid_sent_len, after_question_indices):
        bias = torch.zeros(sent_num)
        
        for i in range(min(self.head_sentence_num, valid_sent_len)):
            bias[i] = self.head_sentence_weight
        
        for i in range(max(0, valid_sent_len - self.tail_sentence_num), valid_sent_len):
            bias[i] = self.tail_sentence_weight
        
        if after_question_indices is not None and batch_idx < len(after_question_indices):
            for idx in after_question_indices[batch_idx]:
                if idx < valid_sent_len:
                    bias[idx] = max(bias[idx], self.after_question_weight)
        
        middle_start = min(self.head_sentence_num, valid_sent_len)
        middle_end = max(0, valid_sent_len - self.tail_sentence_num)
        for i in range(middle_start, middle_end):
            if bias[i] == 0:
                bias[i] = 1.0
        
        return bias

    def forward(self, x, sent_mask=None, after_question_indices=None):
        sent_out, _ = self.sent_lstm(x)
        sent_out = self.dropout(sent_out)
        
        u_sent = torch.tanh(self.sent_fc(sent_out))
        score_sent = torch.matmul(u_sent, self.w_sent)
        
        batch_size, sent_num = score_sent.shape
        for i in range(batch_size):
            if sent_mask is not None and sent_mask[i].sum() > 0:
                valid_sent_len = int(sent_mask[i].sum().item())
                sentence_bias = self.compute_sentence_bias(
                    i, sent_num, valid_sent_len, after_question_indices
                ).to(score_sent.device)
                score_sent[i, :valid_sent_len] = score_sent[i, :valid_sent_len] * sentence_bias[:valid_sent_len]    
        
        if sent_mask is not None:
            score_sent = score_sent.masked_fill(sent_mask == 0, -1e9)
        
        att_sent = F.softmax(score_sent, dim=1)
        att_sent = att_sent.unsqueeze(2)
        weighted_sent_out = sent_out * att_sent
        doc_vector = torch.sum(weighted_sent_out, dim=1)
        
        return doc_vector, att_sent.squeeze(2)

class Model(nn.Module):
    def __init__(self, config):
        super(Model, self).__init__()
        self.bert = BertModel.from_pretrained(config.bert_path)
        self.dropout = nn.Dropout(config.dropout)
        self.word_attention = WordLevelAttention(config)
        self.sentence_attention = SentenceLevelAttention(config)
        self.fc = nn.Linear(config.rnn_hidden * 2, config.num_classes)
        
        self.config = config
        self.sent_pad_size = config.sent_pad_size
        self.word_pad_size = config.word_pad_size
        self.punctuation_ids = self.get_punctuation_ids()
        self.training_mode = True

    def get_punctuation_ids(self):
        punctuation_tokens = ['.', '?', '!', '。', '？', '！']
        punctuation_ids = []
        for token in punctuation_tokens:
            try:
                token_id = self.config.tokenizer.convert_tokens_to_ids(token)
                if token_id is not None and token_id != self.config.tokenizer.unk_token_id:
                    punctuation_ids.append(token_id)
            except:
                continue
        return list(set(punctuation_ids))

    def set_training_mode(self, mode):
        self.training_mode = mode

    def segment_sentences(self, input_ids, bert_output, attention_mask):
        batch_size, seq_len, hidden_size = bert_output.shape
        device = bert_output.device
        
        sentence_embeddings = torch.zeros(
            batch_size, self.sent_pad_size, self.word_pad_size, hidden_size, device=device
        )
        word_masks = torch.zeros(
            batch_size, self.sent_pad_size, self.word_pad_size, device=device
        )
        sentence_masks = torch.zeros(
            batch_size, self.sent_pad_size, device=device
        )
        after_question_indices = []
        
        question_token_id = self.config.tokenizer.convert_tokens_to_ids('?')
        if question_token_id is None:
            question_token_id = self.config.tokenizer.convert_tokens_to_ids('？')
        
        for batch_idx in range(batch_size):
            valid_indices = torch.where(attention_mask[batch_idx] == 1)[0]
            if len(valid_indices) == 0:
                after_question_indices.append([])
                continue
            
            boundary_positions = []
            for pos in valid_indices:
                token_id = input_ids[batch_idx, pos].item()
                if token_id in self.punctuation_ids:
                    boundary_positions.append(pos.item())
            
            if len(boundary_positions) == 0:
                sentence_starts = [valid_indices[0].item()]
                sentence_ends = [valid_indices[-1].item() + 1]
            else:
                sentence_starts = [valid_indices[0].item()]
                sentence_ends = []
                for boundary in boundary_positions:
                    if boundary > sentence_starts[-1]:
                        sentence_ends.append(boundary + 1)
                        if boundary < valid_indices[-1]:
                            sentence_starts.append(boundary + 1)
                if len(sentence_ends) < len(sentence_starts):
                    sentence_ends.append(valid_indices[-1].item() + 1)
            
            batch_after_question_indices = []
            question_sentences = []
            for sent_idx, (start, end) in enumerate(zip(sentence_starts, sentence_ends)):
                if sent_idx >= self.sent_pad_size:
                    break
                sentence_end_pos = end - 1
                if sentence_end_pos < seq_len:
                    end_token_id = input_ids[batch_idx, sentence_end_pos].item()
                    if end_token_id == question_token_id:
                        question_sentences.append(sent_idx)
            
            for question_idx in question_sentences:
                next_idx = question_idx + 1
                if next_idx < min(len(sentence_starts), self.sent_pad_size):
                    start_idx = sentence_starts[next_idx]
                    end_idx = sentence_ends[next_idx]
                    if start_idx < end_idx:
                        batch_after_question_indices.append(next_idx)
            
            batch_after_question_indices = sorted(list(set(batch_after_question_indices)))
            
            for sent_idx, (start, end) in enumerate(zip(sentence_starts, sentence_ends)):
                if sent_idx >= self.sent_pad_size:
                    break
                sentence_tokens = bert_output[batch_idx, start:end, :]
                sent_len = min(end - start, self.word_pad_size)
                
                if sent_len > 0:
                    if sent_len >= self.word_pad_size:
                        sentence_embeddings[batch_idx, sent_idx, :, :] = sentence_tokens[:self.word_pad_size, :]
                        word_masks[batch_idx, sent_idx, :] = 1.0
                    else:
                        sentence_embeddings[batch_idx, sent_idx, :sent_len, :] = sentence_tokens
                        word_masks[batch_idx, sent_idx, :sent_len] = 1.0
                    sentence_masks[batch_idx, sent_idx] = 1.0
            
            after_question_indices.append(batch_after_question_indices)
        
        return sentence_embeddings, word_masks, sentence_masks, after_question_indices

    def forward(self, x):
        input_ids = x[0]
        attention_mask = x[1]
        token_type_ids = x[2]
        seq_lens = x[3]

        all_encoder_outputs, _ = self.bert(
            input_ids=input_ids, 
            attention_mask=attention_mask,
            output_all_encoded_layers=False)

        sentence_embeddings, word_masks, sentence_masks, after_question_indices = self.segment_sentences(
            input_ids, all_encoder_outputs, attention_mask)
        
        batch_size, sent_num, word_num, hidden_size = sentence_embeddings.shape
        sentence_embeddings_reshaped = sentence_embeddings.view(-1, word_num, hidden_size)
        word_masks_reshaped = word_masks.view(-1, word_num)
        
        sentence_vectors_reshaped, _ = self.word_attention(
            sentence_embeddings_reshaped, 
            word_masks_reshaped)
        sentence_vectors = sentence_vectors_reshaped.view(batch_size, sent_num, -1)
        
        doc_vector, _ = self.sentence_attention(
            sentence_vectors, 
            sentence_masks,
            after_question_indices)
        
        out = self.dropout(doc_vector)
        out = self.fc(out)
        
        if self.training_mode:
            return out
        else:
            return out, None, None, sentence_masks

class CombinedDataset(Dataset):
    def __init__(self, calib_path, test_path, tokenizer, pad_size=128):
        self.calib_data = pd.read_csv(calib_path, encoding='utf-8')
        self.test_data = pd.read_csv(test_path, encoding='utf-8')
        self.combined_data = pd.concat([self.calib_data, self.test_data], ignore_index=True)
        self.tokenizer = tokenizer
        self.pad_size = pad_size
        self.texts = [str(self.combined_data.loc[i, 'text']) for i in range(len(self.combined_data))]
        self.labels = [int(self.combined_data.loc[i, 'mapped_label']) for i in range(len(self.combined_data))]

    def __len__(self):
        return len(self.combined_data)

    def __getitem__(self, index):
        text = self.texts[index]
        label = self.labels[index]
        tokens = self.tokenizer.tokenize(str(text))
        
        if len(tokens) > self.pad_size - 2:
            tokens = tokens[:self.pad_size - 2]
        
        tokens = ["[CLS]"] + tokens + ["[SEP]"]
        input_ids = self.tokenizer.convert_tokens_to_ids(tokens)
        
        attention_mask = [1] * len(input_ids)
        token_type_ids = [0] * len(input_ids)
        
        pad_length = self.pad_size - len(input_ids)
        if pad_length > 0:
            input_ids = input_ids + [0] * pad_length
            attention_mask = attention_mask + [0] * pad_length
            token_type_ids = token_type_ids + [0] * pad_length
        
        seq_len = len(tokens)
        
        return (
            torch.tensor(input_ids, dtype=torch.long),
            torch.tensor(attention_mask, dtype=torch.long),
            torch.tensor(token_type_ids, dtype=torch.long),
            torch.tensor(seq_len, dtype=torch.long),
            torch.tensor(label, dtype=torch.long)
        )

def extract_probabilities(model, dataloader, device):
    model.eval()
    model.set_training_mode(True)  
    all_probs = []
    all_labels = []
    with torch.no_grad():
        for batch in dataloader:
            input_ids, attention_mask, token_type_ids, seq_lens, labels = batch
            input_ids = input_ids.to(device)
            attention_mask = attention_mask.to(device)
            token_type_ids = token_type_ids.to(device)
            seq_lens = seq_lens.to(device)
            
            outputs = model([input_ids, attention_mask, token_type_ids, seq_lens])
            probs = torch.softmax(outputs, dim=1)
            all_probs.extend(probs.cpu().numpy())
            all_labels.extend(labels.numpy())
    return np.array(all_probs), np.array(all_labels)

def run_single_experiment(exp_idx, alpha, combined_dataset, config, device, batch_size=32):
    total_size = len(combined_dataset)
    calib_indices, test_indices = train_test_split(
        range(total_size), 
        test_size=0.5, 
        random_state=exp_idx,
        stratify=combined_dataset.labels
    )
    
    calib_subset = Subset(combined_dataset, calib_indices)
    test_subset = Subset(combined_dataset, test_indices)
    
    calib_loader = DataLoader(calib_subset, batch_size=batch_size, shuffle=False)
    test_loader = DataLoader(test_subset, batch_size=batch_size, shuffle=False)
    
    model = Model(config).to(device)
    state_dict = torch.load(config.model_weight_path, map_location=device)
    model.load_state_dict(state_dict, strict=False)
    
    calib_probs, calib_labels = extract_probabilities(model, calib_loader, device)
    test_probs, test_labels = extract_probabilities(model, test_loader, device)
    
    scores = 1 - calib_probs[np.arange(len(calib_labels)), calib_labels]
    q_level = np.ceil((len(scores) + 1) * (1 - alpha)) / len(scores)
    q_level = np.clip(q_level, 0, 1)
    sorted_scores = np.sort(scores)
    index = int(np.ceil(q_level * len(sorted_scores))) - 1
    index = min(index, len(sorted_scores) - 1)
    qhat = sorted_scores[index]
    
    prediction_sets = []
    for i in range(len(test_probs)):
        pred_set = np.where(1 - test_probs[i] <= qhat)[0]
        prediction_sets.append(pred_set.tolist())
    
    overall_coverage = np.mean([test_labels[i] in pred_set for i, pred_set in enumerate(prediction_sets)])
    overall_avg_size = np.mean([len(s) for s in prediction_sets])
    
    dept_metrics = []
    dept_to_label = {dept: i for i, dept in enumerate(config.class_list)}
    
    for dept in config.class_list:
        label = dept_to_label[dept]
        dept_sample_indices = [i for i, lbl in enumerate(test_labels) if lbl == label]
        if len(dept_sample_indices) == 0:
            dept_coverage = 0.0
            dept_avg_size = 0.0
        else:
            dept_coverage = np.mean([label in prediction_sets[i] for i in dept_sample_indices])
            dept_avg_size = np.mean([len(prediction_sets[i]) for i in dept_sample_indices])
        
        dept_metrics.append({
            'Dept_Code': dept,
            'Coverage': dept_coverage,
            'Avg_Set_Size': dept_avg_size
        })
    
    return {
        'exp_idx': exp_idx,
        'overall_coverage': overall_coverage,
        'overall_avg_size': overall_avg_size,
        'dept_metrics': dept_metrics,
        'qhat': qhat
    }

def main():
    current_dir = os.path.dirname(os.path.abspath(__file__))
    config = Config(
        model_weight_path=os.path.join(current_dir, "biobert_HAN_LSTM_our_time_new_QO.pth"),
        bert_path=os.path.join(current_dir, "biobert_pretrain"),
        pad_size=128,
        batch_size=32
    )
    
    combined_dataset = CombinedDataset(
        calib_path=os.path.join(current_dir, "dev_QO.csv"),
        test_path=os.path.join(current_dir, "test_QO.csv"),
        tokenizer=config.tokenizer,
        pad_size=config.pad_size
    )
    
    alpha_list = [0.1, 0.05, 0.01]
    num_experiments = 2
    
    for alpha in alpha_list:
        all_exp_metrics = []
        for exp_idx in range(num_experiments):
            exp_metric = run_single_experiment(
                exp_idx,
                alpha,
                combined_dataset,
                config,
                device=config.device,
                batch_size=config.batch_size
            )
            all_exp_metrics.append(exp_metric)
        
        summary_metrics = []
        for exp_metric in all_exp_metrics:
            summary_metrics.append({
                'Experiment_ID': exp_metric['exp_idx'] + 1,
                'Overall_Coverage': exp_metric['overall_coverage'],
                'Overall_Avg_Set_Size': exp_metric['overall_avg_size'],
                'Conformal_Threshold_qhat': exp_metric['qhat']
            })
        summary_df = pd.DataFrame(summary_metrics)

if __name__ == "__main__":
    main()