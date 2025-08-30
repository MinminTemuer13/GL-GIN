# -*- coding: utf-8 -*-#

import os, json, random

from torch.utils.data import DataLoader
from transformers import AutoTokenizer

os.environ["CUDA_VISIBLE_DEVICES"] = '0'

import numpy as np
import torch
from models.module import ModelManager
from utils.loader import DatasetManager
from utils.process import Processor
from utils.config import *
import fitlog

if __name__ == "__main__":
    torch.autograd.set_detect_anomaly(True)

    fitlog.set_log_dir("logs/")
    fitlog.add_hyper(args)
    fitlog.add_hyper_in_file(__file__)
    # Save training and model parameters.
    if not os.path.exists(args.save_dir):
        os.system("mkdir -p " + args.save_dir)

    log_path = os.path.join(args.save_dir, "param.json")
    with open(log_path, "w", encoding="utf8") as fw:
        fw.write(json.dumps(args.__dict__, indent=True))

    # Fix the random seed of package random.
    random.seed(args.random_state)
    np.random.seed(args.random_state)

    # Fix the random seed of Pytorch when using GPU.
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.random_state)
        torch.cuda.manual_seed(args.random_state)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False

    # Fix the random seed of Pytorch when using CPU.
    torch.manual_seed(args.random_state)
    torch.random.manual_seed(args.random_state)

    # tokenizer = AutoTokenizer.from_pretrained(
    #     "/cowed/zhihai.wang/remote/GL-GIN/roberta-base-offline",
    #     add_prefix_space=True
    # )
    tokenizer = AutoTokenizer.from_pretrained(
        "/cowed/zhihai.wang/remote/GL-GIN/deberta-v3-base-offline"
    )

    # Instantiate a dataset object.
    dataset = DatasetManager(args, tokenizer)
    dataset.quick_build()
    dataset.show_summary()

    train_examples = dataset.get_processed_data('train', is_digital=True)
    dev_examples = dataset.get_processed_data('dev', is_digital=False)  # 评估时用文本标签
    test_examples = dataset.get_processed_data('test', is_digital=False)  # 评估时用文本标签

    # Instantiate a network model object.
    model = ModelManager(
        args, 0,
        len(dataset.slot_alphabet),
        len(dataset.intent_alphabet)
    )
    model.show_summary()

    def collate_fn(batch_examples):
        # batch_examples 是一个列表，每个元素是 {'words':..., 'slots':..., 'intents':...}
        words = [e['words'] for e in batch_examples]
        slot_labels = [e['slots'] for e in batch_examples]
        intent_labels = [e['intents'] for e in batch_examples]

        # 使用tokenizer处理文本
        tokenized_inputs = tokenizer(
            words,
            is_split_into_words=True,
            padding='longest',
            truncation=True,
            return_tensors='pt',
            max_length=120
        )

        # --- 槽位标签对齐的代码在这里 ---
        aligned_slot_labels = []
        for i, labels in enumerate(slot_labels):
            word_ids = tokenized_inputs.word_ids(batch_index=i)
            previous_word_idx = None
            label_ids = []
            for word_idx in word_ids:
                if word_idx is None:  # 是 [CLS] 或 [SEP]
                    label_ids.append(-100)  # -100是PyTorch交叉熵损失默认忽略的索引
                elif word_idx != previous_word_idx:  # 是一个新词的开始
                    label_ids.append(labels[word_idx])
                else:  # 是同一个词的后续子词
                    label_ids.append(-100)  # 也忽略
                previous_word_idx = word_idx
            aligned_slot_labels.append(label_ids)

        tokenized_inputs['slot_labels'] = torch.tensor(aligned_slot_labels, dtype=torch.long)

        # --- 你的意图one-hot编码逻辑 ---
        num_intents = len(dataset.intent_alphabet)
        multi_hot_intents = []
        for intents in intent_labels:
            res = [0.] * num_intents
            # 这里的intents是数字id列表
            if len(intents) > 0 and isinstance(intents[0], list):
                intents = intents[0]
            for label_idx in intents:
                res[label_idx] = 1.
            multi_hot_intents.append(res)

        tokenized_inputs['intent_labels'] = torch.tensor(multi_hot_intents, dtype=torch.float)

        return tokenized_inputs


    train_dataloader = DataLoader(train_examples, batch_size=args.batch_size, shuffle=True, collate_fn=collate_fn)
    dev_dataloader = DataLoader(dev_examples, batch_size=args.batch_size, shuffle=False, collate_fn=collate_fn)
    test_dataloader = DataLoader(test_examples, batch_size=args.batch_size, shuffle=False, collate_fn=collate_fn)


    # To train and evaluate the models.
    process = Processor(dataset, model, args, train_dataloader, dev_dataloader, test_dataloader, tokenizer)
    best_epoch = process.train()
    result = Processor.validate(
        os.path.join(args.save_dir, "model/model.pkl"),
        dataset,
        args.batch_size, len(dataset.intent_alphabet), args=args)
    print('\nAccepted performance: ' + str(result) + " at test dataset;\n")

    fitlog.finish()
