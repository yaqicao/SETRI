import torch
import torch.nn as nn
import torch.nn.functional as F
from pytorch_pretrained import BertModel, BertTokenizer


class Config(object):
    """Configuration Parameters"""

    def __init__(self, dataset):
        self.model_name = 'biobert_HAN_LSTM_our_time_new'
        self.train_path = dataset + '/data/train.csv'
        self.dev_path = dataset + '/data/dev.csv'
        self.test_path = dataset + '/data/test.csv'
        self.class_list = [x.strip() for x in open(
            dataset + '/data/class.txt').readlines()]
        self.save_path = dataset + '/saved_dict/' + self.model_name + '.ckpt'
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

        self.require_improvement = 1000
        self.num_classes = len(self.class_list)
        self.num_epochs = 3
        self.batch_size = 64
        self.pad_size = 512  # Maximum token count of full document
        self.sent_pad_size = 10  # Maximum sentence count per document
        self.word_pad_size = 64  # Maximum token count per sentence
        self.learning_rate = 5e-5
        self.bert_path = './biobert_origindmis_pretrain'
        self.tokenizer = BertTokenizer.from_pretrained(self.bert_path)
        self.hidden_size = 768
        self.dropout = 0.1
        self.rnn_hidden = 768
        self.num_layers = 1
        # Bias hyperparameters for sentence attention
        self.head_sentence_weight = 3  # Weight of leading sentences
        self.tail_sentence_weight = 1  # Weight of trailing sentences
        self.after_question_weight = 3  # Weight of sentences after question marks
        self.head_sentence_num = 2  # Count of leading sentences
        self.tail_sentence_num = 1  # Count of trailing sentences


class WordLevelAttention(nn.Module):
    """Word-level Attention with BiLSTM Backbone"""

    def __init__(self, config):
        super(WordLevelAttention, self).__init__()
        self.attention_size = config.rnn_hidden * 2
        self.w_word = nn.Parameter(torch.zeros(self.attention_size))
        self.word_fc = nn.Linear(self.attention_size, self.attention_size)

        # Bi-directional LSTM Encoder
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
        """
        Forward propagation
        Args:
            x: [batch_size, word_seq_len, hidden_size]
            word_mask: [batch_size, word_seq_len] mask for word attention
        """
        # LSTM feature encoding
        word_out, _ = self.word_lstm(x)  # [batch_size, word_seq_len, rnn_hidden*2]
        word_out = self.dropout(word_out)

        # Compute word attention scores
        u_word = torch.tanh(self.word_fc(word_out))  # [batch_size, word_seq_len, attention_size]
        score_word = torch.matmul(u_word, self.w_word)  # [batch_size, word_seq_len]

        # Apply padding mask
        if word_mask is not None:
            score_word = score_word.masked_fill(word_mask == 0, -1e9)

        # Normalize attention weights via softmax
        att_word = F.softmax(score_word, dim=1)  # [batch_size, word_seq_len]

        # Weighted summation for sentence representation
        att_word = att_word.unsqueeze(2)  # [batch_size, word_seq_len, 1]
        weighted_word_out = word_out * att_word  # [batch_size, word_seq_len, rnn_hidden*2]
        sentence_vector = torch.sum(weighted_word_out, dim=1)  # [batch_size, rnn_hidden*2]

        return sentence_vector, att_word.squeeze(2)


class SentenceLevelAttention(nn.Module):
    """Sentence-level Attention with BiLSTM Backbone"""

    def __init__(self, config):
        super(SentenceLevelAttention, self).__init__()
        self.attention_size = config.rnn_hidden * 2
        self.w_sent = nn.Parameter(torch.zeros(self.attention_size))
        self.sent_fc = nn.Linear(self.attention_size, self.attention_size)

        # Bi-directional LSTM Encoder
        self.sent_lstm = nn.LSTM(
            self.attention_size,
            config.rnn_hidden,
            config.num_layers,
            bidirectional=True,
            batch_first=True
        )
        self.dropout = nn.Dropout(config.dropout)

        # Attention bias coefficients
        self.head_sentence_weight = config.head_sentence_weight
        self.tail_sentence_weight = config.tail_sentence_weight
        self.after_question_weight = config.after_question_weight
        self.head_sentence_num = config.head_sentence_num
        self.tail_sentence_num = config.tail_sentence_num

        nn.init.uniform_(self.w_sent, -0.1, 0.1)

    def compute_sentence_bias(self, batch_idx, sent_num, valid_sent_len, after_question_indices):
        """
        Calculate bias term for sentence attention: amplify head & post-question sentences, suppress tail sentences
        """
        bias = torch.zeros(sent_num)

        # Assign high weight to leading sentences
        for i in range(min(self.head_sentence_num, valid_sent_len)):
            bias[i] = self.head_sentence_weight

        # Assign low weight to trailing sentences
        for i in range(max(0, valid_sent_len - self.tail_sentence_num), valid_sent_len):
            bias[i] = self.tail_sentence_weight

        # Boost weight of sentences after question marks
        if after_question_indices is not None and batch_idx < len(after_question_indices):
            for idx in after_question_indices[batch_idx]:
                if idx < valid_sent_len:
                    bias[idx] = max(bias[idx], self.after_question_weight)

        # Neutral weight for intermediate sentences
        middle_start = min(self.head_sentence_num, valid_sent_len)
        middle_end = max(0, valid_sent_len - self.tail_sentence_num)
        for i in range(middle_start, middle_end):
            if bias[i] == 0:
                bias[i] = 1.0

        return bias

    def forward(self, x, sent_mask=None, after_question_indices=None):
        """
        Forward propagation
        Args:
            x: [batch_size, sent_num, rnn_hidden*2]
            sent_mask: [batch_size, sent_num] mask for sentence attention
            after_question_indices: nested list storing indices of sentences following question marks per sample
        """
        # LSTM feature encoding
        sent_out, _ = self.sent_lstm(x)  # [batch_size, sent_num, rnn_hidden*2]
        sent_out = self.dropout(sent_out)

        # Compute sentence attention scores
        u_sent = torch.tanh(self.sent_fc(sent_out))  # [batch_size, sent_num, attention_size]
        score_sent = torch.matmul(u_sent, self.w_sent)  # [batch_size, sent_num]

        # Inject position-aware bias
        batch_size, sent_num = score_sent.shape
        for i in range(batch_size):
            if sent_mask is not None and sent_mask[i].sum() > 0:
                valid_sent_len = int(sent_mask[i].sum().item())

                sentence_bias = self.compute_sentence_bias(
                    i, sent_num, valid_sent_len, after_question_indices
                ).to(score_sent.device)

                score_sent[i, :valid_sent_len] = score_sent[i, :valid_sent_len] * sentence_bias[:valid_sent_len]

        # Apply sentence padding mask
        if sent_mask is not None:
            score_sent = score_sent.masked_fill(sent_mask == 0, -1e9)

        # Normalize sentence attention weights
        att_sent = F.softmax(score_sent, dim=1)  # [batch_size, sent_num]

        # Weighted summation for document representation
        att_sent = att_sent.unsqueeze(2)  # [batch_size, sent_num, 1]
        weighted_sent_out = sent_out * att_sent  # [batch_size, sent_num, rnn_hidden*2]
        doc_vector = torch.sum(weighted_sent_out, dim=1)  # [batch_size, rnn_hidden*2]

        return doc_vector, att_sent.squeeze(2)


class Model(nn.Module):
    def __init__(self, config):
        super(Model, self).__init__()
        self.bert = BertModel.from_pretrained(config.bert_path)
        self.dropout = nn.Dropout(config.dropout)

        # Word-level attention module
        self.word_attention = WordLevelAttention(config)

        # Sentence-level attention module
        self.sentence_attention = SentenceLevelAttention(config)

        # Classification projection layer
        self.fc = nn.Linear(config.rnn_hidden * 2, config.num_classes)

        self.config = config
        self.sent_pad_size = config.sent_pad_size
        self.word_pad_size = config.word_pad_size

        # Token IDs of punctuation symbols
        self.punctuation_ids = self.get_punctuation_ids()

        # Training mode flag
        self.training_mode = True

    def get_punctuation_ids(self):
        """Retrieve token IDs corresponding to punctuation marks"""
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
        """Switch running mode: True for training, False for attention visualization"""
        self.training_mode = mode

    def segment_sentences(self, input_ids, bert_output, attention_mask):
        """
        Split raw document into sentence units by punctuation, record post-question sentence indices
        Inputs:
            input_ids: [batch_size, seq_len]
            bert_output: [batch_size, seq_len, hidden_size]
            attention_mask: [batch_size, seq_len]
        Outputs:
            sentence_embeddings: [batch_size, sent_pad_size, word_pad_size, hidden_size]
            word_masks: [batch_size, sent_pad_size, word_pad_size]
            sentence_masks: [batch_size, sent_pad_size]
            after_question_indices: nested list storing indices of sentences after question marks per sample
        """
        batch_size, seq_len, hidden_size = bert_output.shape
        device = bert_output.device

        # Initialize output tensors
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

        # Fetch token id of question mark
        question_token_id = self.config.tokenizer.convert_tokens_to_ids('?')
        if question_token_id is None:
            question_token_id = self.config.tokenizer.convert_tokens_to_ids('？')

        for batch_idx in range(batch_size):
            valid_indices = torch.where(attention_mask[batch_idx] == 1)[0]
            if len(valid_indices) == 0:
                after_question_indices.append([])
                continue

            # Locate punctuation boundaries
            boundary_positions = []

            for pos in valid_indices:
                token_id = input_ids[batch_idx, pos].item()
                if token_id in self.punctuation_ids:
                    boundary_positions.append(pos.item())

            # Treat full text as single sentence without punctuation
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

            # Collect indices of sentences ending with question marks
            question_sentences = []
            for sent_idx, (start, end) in enumerate(zip(sentence_starts, sentence_ends)):
                if sent_idx >= self.sent_pad_size:
                    break

                sentence_end_pos = end - 1
                if sentence_end_pos < seq_len:
                    end_token_id = input_ids[batch_idx, sentence_end_pos].item()
                    if end_token_id == question_token_id:
                        question_sentences.append(sent_idx)

            # Mark subsequent sentences after question marks
            for question_idx in question_sentences:
                next_idx = question_idx + 1
                if next_idx < min(len(sentence_starts), self.sent_pad_size):
                    start_idx = sentence_starts[next_idx]
                    end_idx = sentence_ends[next_idx]
                    if start_idx < end_idx:
                        batch_after_question_indices.append(next_idx)

            batch_after_question_indices = sorted(list(set(batch_after_question_indices)))

            # Pad & truncate sentence embeddings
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
        """
        Forward propagation
        Args:
            x: input tuple containing 4 tensors
                - input_ids: [batch_size, seq_len]
                - attention_mask: [batch_size, seq_len]
                - token_type_ids: [batch_size, seq_len]
                - seq_lens: [batch_size] valid token length per sample
        """
        input_ids = x[0]
        attention_mask = x[1]

        # Extract contextual embeddings via BioBERT
        all_encoder_outputs, pooled_output = self.bert(
            input_ids=input_ids,
            attention_mask=attention_mask,
            output_all_encoded_layers=False
        )  # all_encoder_outputs: [batch_size, seq_len, hidden_size]

        # Hierarchical sentence splitting
        sentence_embeddings, word_masks, sentence_masks, after_question_indices = self.segment_sentences(
            input_ids, all_encoder_outputs, attention_mask
        )

        batch_size, sent_num, word_num, hidden_size = sentence_embeddings.shape

        # Reshape for parallel word-level encoding
        sentence_embeddings_reshaped = sentence_embeddings.view(-1, word_num, hidden_size)
        word_masks_reshaped = word_masks.view(-1, word_num)

        # Word attention forward pass
        sentence_vectors_reshaped, word_attentions_reshaped = self.word_attention(
            sentence_embeddings_reshaped,
            word_masks_reshaped
        )

        # Recover original batch-sentence dimension
        sentence_vectors = sentence_vectors_reshaped.view(
            batch_size, sent_num, -1
        )  # [batch_size, sent_num, rnn_hidden*2]

        word_attentions = word_attentions_reshaped.view(
            batch_size, sent_num, word_num
        )  # [batch_size, sent_num, word_num]

        # Sentence attention forward pass
        doc_vector, sent_attention = self.sentence_attention(
            sentence_vectors,
            sentence_masks,
            after_question_indices
        )

        # Classification head
        out = self.dropout(doc_vector)
        out = self.fc(out)

        if self.training_mode:
            return out
        else:
            # Return full attention outputs for visualization
            return out, word_attentions, sent_attention, sentence_masks