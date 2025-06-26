# -*- coding: utf-8 -*-#

import torch
import torch.nn as nn
import torch.nn.functional as F
from torchcrf import CRF

from models.Encoder import Encoder
from models.GAT import InteractionGATModule
from models.IntentDecoder import IntentDecoder
from models.LSTM import LSTMLayer
from models.RotrayPositionalEmbedding import RotaryEmbedding
from models.SlotDecoder import SlotDecoder

from transformers import AutoModel, AutoTokenizer


class ModelManager(nn.Module):

    def __init__(self, args, num_word, num_slot, num_intent):
        super(ModelManager, self).__init__()

        # 0. 公共参数
        self.__num_word = num_word
        self.__num_slot = num_slot
        self.__num_intent = num_intent
        self.__args = args  # 存储args

        self.padding_idx = self.__args.padding_idx

        # 1. 初始编码层（词嵌入编码|预训练模型）
        # self.__embedding = nn.Embedding(num_word, self.__args.embedding_dim, padding_idx=self.padding_idx)

        self.tokenizer = AutoTokenizer.from_pretrained("roberta-base")
        self.__pretrained_encoder = AutoModel.from_pretrained("roberta-base")

        pretrained_output_dim = self.__pretrained_encoder.config.hidden_size

        # self.__projection_layer = nn.Linear(pretrained_output_dim, self.__args.d_model)
        # self.__projection_layer = nn.Identity()
        self.__lstm_layer = LSTMLayer(pretrained_output_dim, self.__args.d_model, self.__args.dropout_rate)


        d_ff = int(self.__args.d_model * self.__args.d_ff_multiplier)
        self.__encoder = Encoder(
            d_model=self.__args.d_model,
            n_heads=self.__args.n_heads_encoder,
            n_layers=self.__args.n_layers_encoder,
            d_ff=d_ff,
            dropout=self.__args.dropout_rate,
            ro_pe=RotaryEmbedding(self.__args.d_model // self.__args.n_heads_encoder, self.__args.max_seq_len, 10000.0)
        )

        # 特征投影层：从共享特征映射到意图和槽位的特定空间
        # self.intent_proj = nn.Linear(self.__args.d_model, self.__args.d_model)
        # self.slot_proj = nn.Linear(self.__args.d_model, self.__args.d_model)
        self.__intent_lstm_layer = LSTMLayer(self.__args.d_model, self.__args.d_model, self.__args.dropout_rate)
        self.__slot_lstm_layer = LSTMLayer(self.__args.d_model, self.__args.d_model, self.__args.dropout_rate)

        self.__interaction_module = InteractionGATModule(
            hidden_dim=self.__args.d_model,
            num_layers=self.__args.n_layers_gat,
            n_heads=self.__args.n_heads_gat,
            dropout=self.__args.dropout_rate,
            ro_pe=RotaryEmbedding(self.__args.d_model // self.__args.n_heads_gat, self.__args.max_seq_len, 10000.0)
        )

        self.__intent_decoder = IntentDecoder(
            hidden_dim=self.__args.d_model,
            num_intents=self.__num_intent,
            dropout_rate=self.__args.dropout_rate
        )

        self.__slot_decoder = SlotDecoder(
            hidden_dim=self.__args.d_model,
            num_slot_labels=self.__num_slot,
            dropout_rate=self.__args.dropout_rate,
        )

        self.crf = CRF(num_tags=self.__num_slot, batch_first=True)

    def show_summary(self):
        """
        打印当前模型定义的摘要。
        这个函数现在准确地反映了 __init__ 中的模块。
        """
        d_ff = self.__args.d_model * self.__args.d_ff_multiplier
        print('=' * 40)
        print('Model Configuration Summary')
        print('=' * 40)

        print('\n--- General & Embedding ---')
        print(f'\tVocabulary Size:                           {self.__num_word}')
        print(f'\tSlot Labels:                               {self.__num_slot}')
        print(f'\tIntent Labels:                             {self.__num_intent}')
        print(f'\tPadding Index:                             {self.__args.padding_idx}')
        print(f'\tModel Dimension (d_model):                 {self.__args.d_model}')
        print(f'\tFeed-Forward Dimension (d_ff):             {d_ff}')
        print(f'\tGeneral Dropout Rate:                      {self.__args.dropout_rate}')
        print(f'\tMax Sequence Length:                       {self.__args.max_seq_len}')

        print('\n--- Encoder (Transformer) ---')
        print(f'\tEncoder Layers:                            {self.__args.n_layers_encoder}')
        print(f'\tEncoder Heads:                             {self.__args.n_heads_encoder}')

        print('\n--- Interaction Module (GAT) ---')
        print(f'\tGAT Layers:                                {self.__args.n_layers_gat}')
        print(f'\tGAT Heads:                                 {self.__args.n_heads_gat}')

        print('\n--- Decoders ---')
        print(f'\tIntent Decoder Hidden Dim:                 {self.__args.d_model}')
        print(f'\tSlot Decoder Hidden Dim:                   {self.__args.d_model}')
        print(f'\tUsing CRF:                                 {self.crf is not None}')

        print('\n' + '=' * 40)
        print('End of summary. Now training can begin.')
        print('=' * 40 + '\n')

    def forward(self, text_token_ids):
        # 0.1 为与训练模型生成注意力掩码，(batch_size, seq_len), True for non-pad
        attention_mask = (text_token_ids != self.padding_idx).long()

        # 1 使用预训练模型进行编码
        outputs = self.__pretrained_encoder(
            input_ids=text_token_ids,
            attention_mask=attention_mask
        )
        roberta_output = outputs.last_hidden_state

        # 1->2.1 为其它模块生成 padding_mask，(batch_size, seq_len), True for pad
        padding_mask = (text_token_ids == self.padding_idx)
        # 1->2.2 特征维度转换，从 d_roberta -> d_model
        # embeddings = self.__embedding(text_token_ids)
        # embeddings = self.projection_layer(roberta_output)
        hiddens = self.__lstm_layer(roberta_output, padding_mask)

        # 2. Encoder
        shared_hiddens, affinity_scores, _ = self.__encoder(hiddens, padding_mask)

        # 2->3. 特征投影
        h_intent = self.__intent_lstm_layer(shared_hiddens, padding_mask)
        h_slot = self.__slot_lstm_layer(shared_hiddens, padding_mask)

        # 3. InteractionModule
        intent_hiddens, slot_hiddens = self.__interaction_module(h_intent, h_slot, padding_mask, affinity_scores)

        # 4.1 Intent Decoder
        intent_scores, intent_probs, intent_probs_per_token = self.__intent_decoder(intent_hiddens, padding_mask)

        # 4.2 Slot Decoder
        slot_emissions = self.__slot_decoder(slot_hiddens)

        # 5. crf解码
        crf_mask = (text_token_ids != self.padding_idx).to(torch.uint8)
        slot_predicts = self.crf.decode(slot_emissions, mask=crf_mask)
        # 5.1 Tensor解码
        slot_probs_per_token = F.softmax(slot_emissions, dim=-1)

        return intent_scores, intent_probs, intent_probs_per_token, slot_emissions, slot_predicts, slot_probs_per_token