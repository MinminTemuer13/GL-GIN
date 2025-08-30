# -*- coding: utf-8 -*-#

import torch
import torch.nn as nn
import torch.optim as optim
import torch.nn.functional as F
from torch.optim.lr_scheduler import ReduceLROnPlateau
from sklearn.metrics import f1_score

import os
import time
import numpy as np
from torch.utils.data import DataLoader
from tqdm import tqdm
from collections import Counter

from transformers import get_linear_schedule_with_warmup

# Utils functions copied from Slot-gated model, origin url:
# 	https://github.com/MiuLab/SlotGated-SLU/blob/master/utils.py
from utils import miulab
import fitlog

from utils.loader import TorchDataset


def multilabel2one_hot(labels, nums):
    res = [0.] * nums
    if len(labels) == 0:
        return res
    if isinstance(labels[0], list):
        for label in labels[0]:
            res[label] = 1.
        return res
    for label in labels:
        res[label] = 1.
    return res


def instance2onehot(func, num_intent, data):
    res = []
    for intents in func(data):
        res.append(multilabel2one_hot(intents, num_intent))
    return np.array(res)


def normalize_adj(mx):
    """
    Row-normalize matrix  D^{-1}A
    torch.diag_embed: https://github.com/pytorch/pytorch/pull/12447
    """
    mx = mx.float()
    rowsum = mx.sum(2)
    r_inv = torch.pow(rowsum, -1)
    r_inv[torch.isinf(r_inv)] = 0.
    r_mat_inv = torch.diag_embed(r_inv, 0)
    mx = r_mat_inv.matmul(mx)
    return mx


class Processor(object):

    def __init__(self, dataset, model, args, train_dl, dev_dl, test_dl, tokenizer):
        self.__dataset = dataset
        self.__model = model
        self.args = args

        self.train_dataloader = train_dl
        self.dev_dataloader = dev_dl
        self.test_dataloader = test_dl

        self.tokenizer = tokenizer

        self.__batch_size = args.batch_size
        self.__load_dir = args.load_dir

        if args.gpu:
            time_start = time.time()
            self.__model = self.__model.cuda()

            time_con = time.time() - time_start
            print("The model has been loaded into GPU and cost {:.6f} seconds.\n".format(time_con))

        self.o_slot_idx = self.__dataset.slot_alphabet.get_index('O')

        self.__criterion_intent = nn.BCEWithLogitsLoss(reduction='sum')
        self.__criterion_slot = self.__model.crf

        self.__criterion_aux = torch.nn.CrossEntropyLoss(reduction='none')

        self.__P_cond_SI = dataset.P_cond_SI.cuda()
        self.__P_trans_SS = dataset.P_trans_SS.cuda()

        pretrained_lr = self.__dataset.pretrained_learning_rate  # 给预训练模型用的小学习率
        custom_lr = self.__dataset.learning_rate  # 给自己的模块用的大一点的学习率

        custom_params = []
        for name, param in self.__model.named_parameters():
            if "__pretrained_encoder" not in name:
                custom_params.append(param)

        optimizer_grouped_parameters = [
            # 第一组：RoBERTa的参数，使用小学习率
            {'params': self.__model._ModelManager__pretrained_encoder.parameters(), 'lr': pretrained_lr},
            # 第二组：你自定义模块的参数，使用大学习率
            {'params': custom_params, 'lr': custom_lr}
        ]

        self.__optimizer = optim.AdamW(
            optimizer_grouped_parameters,
            weight_decay=self.__dataset.l2_penalty
        )

        # num_epochs = args.num_epoch
        # num_training_steps = len(self.train_dataloader) * num_epochs
        #
        # warmup_ratio = 0.01
        # num_warmup_steps = int(num_training_steps * warmup_ratio)
        #
        # print(f"\n--- Setting up Linear Scheduler with Warmup ---")
        # print(f"  Total training steps: {num_training_steps}")
        # print(f"  Warmup steps: {num_warmup_steps}")
        # print("------------------------------------------\n")
        #
        # self.__scheduler = get_linear_schedule_with_warmup(
        #     optimizer=self.__optimizer,
        #     num_warmup_steps=num_warmup_steps,
        #     num_training_steps=num_training_steps
        # )

        if self.__load_dir:
            if self.args.gpu:
                print("MODEL {} LOADED".format(str(self.__load_dir)))
                self.__model = torch.load(os.path.join(self.__load_dir, 'model/model.pkl'))
            else:
                print("MODEL {} LOADED".format(str(self.__load_dir)))
                self.__model = torch.load(os.path.join(self.__load_dir, 'model/model.pkl'),
                                          map_location=torch.device('cpu'))

    def train(self):
        best_dev_sent = 0.0
        best_dev_slot = 0.0
        best_dev_intent = 0.0
        best_epoch = 0
        no_improve = 0
        # dataloader = self.__dataset.batch_delivery('train')
        for epoch in range(0, self.__dataset.num_epoch):
            total_slot_loss, total_intent_loss = 0.0, 0.0
            total_aux_loss = 0.0
            time_start = time.time()
            self.__model.train()

            for batch in tqdm(self.train_dataloader, ncols=80):
                # 将batch中所有tensor移动到GPU
                batch = {k: v.cuda() for k, v in batch.items() if isinstance(v, torch.Tensor)}

                # 解包
                input_ids = batch['input_ids']
                slot_labels = batch['slot_labels']
                intent_labels = batch['intent_labels']

                intent_logits, _, intent_logits_per_token, slot_emissions, _, slot_probs_per_token = self.__model(input_ids)

                # 2. 计算主损失
                mask = batch['attention_mask'].bool() # True for non-padding

                intent_loss = self.__criterion_intent(intent_logits, intent_labels)

                slot_labels_for_crf = slot_labels.clone()
                slot_labels_for_crf[slot_labels_for_crf == -100] = self.o_slot_idx  # 替换为pad_idx
                slot_loss = -self.__criterion_slot(slot_emissions, slot_labels_for_crf, mask, reduction='sum')


                # 3. 计算辅助训练任务损失：确定槽位位置token的意图表达损失计算
                if self.args.aux_loss_alpha > 0:
                    b, s, n_intents = intent_logits_per_token.shape
                    # 3.1 生成动态教师信号
                    teacher_probs_static = self.__P_cond_SI[slot_labels_for_crf]
                    intent_mask = intent_labels.unsqueeze(1)
                    masked_probs = teacher_probs_static * intent_mask
                    epsilon = 1e-10
                    P_final_teacher = masked_probs / (masked_probs.sum(dim=-1, keepdim=True) + epsilon)

                    # 3.2 计算辅助损失
                    # 创建掩码，只在非'O'槽位计算损失
                    non_o_mask = (slot_labels_for_crf != self.o_slot_idx)  # pad_idx

                    if non_o_mask.any():  # 只有在batch中存在非'O'槽位时才计算
                        # 重塑张量以适配损失函数
                        logits_flat = intent_logits_per_token.view(-1, n_intents)
                        teacher_flat = P_final_teacher.view(-1, n_intents)

                        # 计算每个token位置的损失
                        loss_per_token_flat = self.__criterion_aux(logits_flat, teacher_flat)
                        loss_per_token = loss_per_token_flat.view(b, s)

                        # 应用掩码并计算最终的平均损失
                        masked_loss = loss_per_token * non_o_mask
                        aux_loss = masked_loss.sum()  # / non_o_mask.sum()
                    else:
                        # 如果整个batch都没有非'O'槽位，则损失为0
                        aux_loss = torch.tensor(0.0, device=intent_labels.device)
                else:
                    aux_loss = torch.tensor(0.0, device=intent_labels.device)

                # 4. 计算总损失
                # 将主损失和正则化损失加权求和
                intent_loss_alpha = self.args.intent_loss_alpha
                slot_loss_alpha = self.args.slot_loss_alpha
                aux_loss_alpha = self.args.aux_loss_alpha

                batch_loss = (slot_loss_alpha * slot_loss +
                              intent_loss_alpha * intent_loss +
                              aux_loss_alpha * aux_loss)

                # 梯度反向传播
                batch_loss.backward()
                torch.nn.utils.clip_grad_norm_(self.__model.parameters(), max_norm=5.0)

                self.__optimizer.step()  # 先用当前的梯度更新参数
                # self.__scheduler.step()  # 然后更新下一次step要用的学习率
                self.__optimizer.zero_grad()  # 清空梯度，为下一次迭代做准备

                try:
                    total_slot_loss += slot_loss_alpha * slot_loss.cpu().item()
                    total_intent_loss += intent_loss_alpha * intent_loss.cpu().item()
                    total_aux_loss += aux_loss_alpha * aux_loss.cpu().item()
                except AttributeError:
                    total_slot_loss += slot_loss_alpha * slot_loss.cpu().data.numpy()[0]
                    total_intent_loss += intent_loss_alpha * intent_loss.cpu().data.numpy()[0]

            fflag = True
            cntt = 0
            while fflag:
                cntt += 1
                if cntt >= 100:
                    raise FileExistsError("gg")
                try:
                    time.sleep(1)
                    fitlog.add_loss(total_slot_loss, name='slot loss', step=epoch)
                    fflag = False
                except FileExistsError as e:
                    pass

            fitlog.add_loss(total_intent_loss, name='intent loss', step=epoch)
            fitlog.add_loss(total_intent_loss + total_slot_loss, name='total loss', step=epoch)
            time_con = time.time() - time_start


            print(
                '[Epoch {:2d}]: The total slot loss is {:2.6f}, intent data is {:2.6f}, aux data is {:2.6f},' \
                'cost about {:2.6} seconds.'.format(epoch, total_slot_loss, total_intent_loss, total_aux_loss, time_con)
            )


            change, time_start = False, time.time()
            dev_slot_f1_score, dev_intent_f1_score, dev_slot_acc_score, dev_intent_acc_score, dev_sent_acc_score = self.estimate(
                if_dev=True,
                test_batch=self.__batch_size,
                args=self.args
            )

            fitlog.add_metric({
                "dev": {
                    "slot f1": dev_slot_f1_score,
                    "intent f1": dev_intent_f1_score,
                    "slot acc": dev_slot_acc_score,
                    "intent acc": dev_intent_acc_score,
                    "exact acc": dev_sent_acc_score
                }
            },step=epoch)


            if dev_sent_acc_score >= best_dev_sent or dev_slot_f1_score >= best_dev_slot or dev_intent_acc_score >= best_dev_intent:
                no_improve = 0
                best_epoch = epoch
                best_dev_sent = dev_sent_acc_score

                test_slot_f1, test_intent_f1, test_slot_acc, test_intent_acc, test_sent_acc = self.estimate(
                    if_dev=False, test_batch=self.__batch_size, args=self.args
                )
                fitlog.add_metric({
                    "test": {
                        "slot f1": test_slot_f1,
                        "intent f1": test_intent_f1,
                        "slot acc": test_slot_acc,
                        "intent acc": test_intent_acc,
                        "exact acc": test_sent_acc
                    }
                }, step=epoch)

                model_save_dir = os.path.join(self.__dataset.save_dir, "model")
                if not os.path.exists(model_save_dir):
                    try:
                        os.mkdir(model_save_dir)
                    except:
                        pass

                fitlog.add_best_metric(
                    {"dev": {"slot f1": dev_slot_f1_score,
                             "intent f1": dev_intent_f1_score,
                             "slot acc": dev_slot_acc_score,
                             "intent acc": dev_intent_acc_score,
                             "exact acc": dev_sent_acc_score
                             }
                     }
                )
                fitlog.add_best_metric(
                    {"test": {"slot f1": test_slot_f1,
                              "intent f1": test_intent_f1,
                              "slot acc": test_slot_acc,
                              "intent acc": test_intent_acc,
                              "exact acc": test_sent_acc
                              }
                     }
                )
                torch.save(self.__model, os.path.join(model_save_dir, "model.pkl"))
                torch.save(self.__dataset, os.path.join(model_save_dir, 'dataset.pkl'))

                time_con = time.time() - time_start
                print('[Epoch {:2d}]: In vali process, the slot f1 score is {:2.6f}, the intent f1 score is {:2.6f}, '
                      'the slot acc score is {:2.6f}, the intent acc score is {:2.6f}, the semantic acc is {:2.6f}.'.format(
                    epoch, dev_slot_f1_score, dev_intent_f1_score, dev_slot_acc_score, dev_intent_acc_score, dev_sent_acc_score))

                print('[Epoch {:2d}]: In test process, the slot f1 score is {:2.6f}, the intent f1 score is {:.6f}, '
                      'the slot acc score is {:.6f}, the intent acc score is {:.6f}, the semantic acc is {:.6f}.\n'.
                      format(epoch, test_slot_f1, test_intent_f1, test_slot_acc, test_intent_acc, test_sent_acc))
            else:
                no_improve += 1
                # self.__lr_scheduler.step()

            if self.args.early_stop == True:
                if no_improve > self.args.patience:
                    print('early stop at epoch {}'.format(epoch))
                    break
        print('Best epoch is {}'.format(best_epoch))
        return best_epoch

    def estimate(self, if_dev, args, test_batch=100):
        """
        Estimate the performance of model on dev or test dataset.
        """

        if if_dev:
            ss, pred_slot, real_slot, pred_intent, real_intent = self.prediction("dev", test_batch, args)
        else:
            ss, pred_slot, real_slot, pred_intent, real_intent = self.prediction("test", test_batch, args)

        num_intent = len(self.__dataset.intent_alphabet)

        slot_f1_score = miulab.computeF1Score(ss, real_slot, pred_slot, args)[0]
        intent_f1_score = f1_score(
            instance2onehot(self.__dataset.intent_alphabet.get_index, num_intent, real_intent),
            instance2onehot(self.__dataset.intent_alphabet.get_index, num_intent, pred_intent),
            average='macro', zero_division=True)

        slot_acc_score = Evaluator.slot_acc(pred_slot, real_slot)
        intent_acc_score = Evaluator.intent_acc(pred_intent, real_intent)
        sent_acc = Evaluator.semantic_acc(pred_slot, real_slot, pred_intent, real_intent)

        print("slot f1: {:2.8f}, intent f1: {:2.8f}, slot acc: {:2.8f}, intent acc: {:2.8f}, exact acc: {:2.8f}".format(
            slot_f1_score, intent_f1_score, slot_acc_score, intent_acc_score, sent_acc))

        if not if_dev:
            print("")

        # Write those sample both have intent and slot errors.
        with open(os.path.join(args.save_dir, 'error.txt'), 'w', encoding="utf8") as fw:
            for p_slot_list, r_slot_list, p_intent_list, r_intent in \
                    zip(pred_slot, real_slot, pred_intent, real_intent):
                fw.write(','.join(p_intent_list) + '\t' + ','.join(r_intent) + '\n')
                for w, r_slot, in zip(p_slot_list, r_slot_list):
                    fw.write(w + '\t' + r_slot + '\t''\n')
                fw.write('\n\n')

        return slot_f1_score, intent_f1_score, slot_acc_score, intent_acc_score, sent_acc


    @staticmethod
    def validate(model_path, dataset, batch_size, num_intent, args):
        """
        validation will write mistaken samples to files and make scores.
        """

        if args.gpu:
            model = torch.load(model_path)
        else:
            model = torch.load(model_path, map_location=torch.device('cpu'))

        ss, pred_slot, real_slot, pred_intent, real_intent = Processor.prediction("test", batch_size, args)

        # To make sure the directory for save error prediction.
        mistake_dir = os.path.join(dataset.save_dir, "error")
        if not os.path.exists(mistake_dir):
            os.mkdir(mistake_dir)

        slot_f1_score = miulab.computeF1Score(ss, real_slot, pred_slot, args)[0]
        intent_f1_score = f1_score(instance2onehot(dataset.intent_alphabet.get_index, num_intent, real_intent),
                                   instance2onehot(dataset.intent_alphabet.get_index, num_intent, pred_intent),
                                   average='macro', zero_division=True)

        slot_acc_score = Evaluator.slot_acc(pred_slot, real_slot)
        intent_acc_score = Evaluator.intent_acc(pred_intent, real_intent)
        sent_acc = Evaluator.semantic_acc(pred_slot, real_slot, pred_intent, real_intent)

        print("slot f1: {}, intent f1: {}, slot acc: {}, intent acc: {}, exact acc: {}".format(
            slot_f1_score, intent_f1_score, slot_acc_score, intent_acc_score, sent_acc))
        # Write those sample both have intent and slot errors.

        with open(os.path.join(args.save_dir, 'error.txt'), 'w', encoding="utf8") as fw:
            for p_slot_list, r_slot_list, p_intent_list, r_intent in \
                    zip(pred_slot, real_slot, pred_intent, real_intent):
                fw.write(','.join(p_intent_list) + '\t' + ','.join(r_intent) + '\n')
                for w, r_slot, in zip(p_slot_list, r_slot_list):
                    fw.write(w + '\t' + r_slot + '\t''\n')
                fw.write('\n\n')

        return slot_f1_score, intent_f1_score, intent_acc_score, sent_acc

    def prediction(self, mode, batch_size, args):
        self.__model.eval()

        if mode == "dev":
            dataloader = self.__dataset.batch_delivery('dev', batch_size=batch_size, shuffle=False, is_digital=False)
        elif mode == "test":
            dataloader = self.__dataset.batch_delivery('test', batch_size=batch_size, shuffle=False, is_digital=False)
        else:
            raise Exception("Argument error! mode belongs to {\"dev\", \"test\"}.")

        pred_slot, real_slot = [], []
        pred_intent, real_intent = [], []
        all_token = []

        for text_batch, slot_batch, intent_batch in tqdm(dataloader, ncols=80):
            real_slot.extend(slot_batch)
            real_intent.extend(intent_batch)
            all_token.extend(text_batch)

            # 1. 使用模型的tokenizer进行编码
            #    注意：model对象里应该保存了tokenizer
            tokenized_inputs = self.tokenizer(
                text_batch,
                is_split_into_words=True,
                padding='longest',
                truncation=True,
                return_tensors='pt',
                max_length=120
            )

            input_ids  = tokenized_inputs['input_ids']
            if args.gpu:
                input_ids = input_ids.cuda()

            # 模型调用预测函数
            _, intent_probs, _, _, slot_predicts, _ = self.__model(input_ids)

            predicted_intent_labels_bool = (intent_probs > args.intent_threshold)
            predicted_slot_labels = slot_predicts # (B, S)

            for i in range(len(text_batch)):
                original_len = len(text_batch[i]) # 原始单词数量

                # 处理意图
                true_intent_indices = predicted_intent_labels_bool[i].nonzero(as_tuple=True)[0].tolist()
                pred_intent.append(self.__dataset.intent_alphabet.get_instance(true_intent_indices))

                # 处理槽位
                word_ids = tokenized_inputs.word_ids(batch_index=i)

                previous_word_idx = None
                predicted_slots_for_words = []  # 存放对齐后的标签ID

                for token_idx, word_idx in enumerate(word_ids):
                    # 跳过特殊标记 [CLS], [SEP]
                    if word_idx is None:
                        continue
                    # 如果这是一个新单词的第一个 Token
                    if word_idx != previous_word_idx:
                        # 就采纳这个 Token 的预测作为该单词的预测
                        predicted_slots_for_words.append(predicted_slot_labels[i][token_idx])
                    # 更新上一个单词的索引
                    previous_word_idx = word_idx

                pred_slot.append(self.__dataset.slot_alphabet.get_instance(predicted_slots_for_words))


        if 'MixSNIPS' in args.data_dir or 'MixATIS' in args.data_dir or 'DSTC' in args.data_dir:
            [p_intent.sort() for p_intent in pred_intent]
        with open(os.path.join(args.save_dir, 'token.txt'), "w", encoding="utf8") as writer:
            idx = 0
            for line, slots, rss in zip(all_token, pred_slot, real_slot):
                for c, sl, rsl in zip(line, slots, rss):
                    writer.writelines(
                        str(sl == rsl) + " " + c + " " + sl + " " + rsl + "\n")
                idx = idx + len(line)
                writer.writelines("\n")

        self.__model.train()
        return all_token, pred_slot, real_slot, pred_intent, real_intent


class Evaluator(object):

    @staticmethod
    def slot_acc(pred_slot, real_slot):
        total_count, correct_count = 0.0, 0.0
        for p_slot, r_slot in zip(pred_slot, real_slot):

            if p_slot == r_slot:
                correct_count += 1.0
            total_count += 1.0

        return 1.0 * correct_count / total_count

    @staticmethod
    def intent_acc(pred_intent, real_intent):
        total_count, correct_count = 0.0, 0.0
        for p_intent, r_intent in zip(pred_intent, real_intent):

            if p_intent == r_intent:
                correct_count += 1.0
            total_count += 1.0

        return 1.0 * correct_count / total_count

    @staticmethod
    def semantic_acc(pred_slot, real_slot, pred_intent, real_intent):
        """
        Compute the accuracy based on the whole predictions of
        given sentence, including slot and intent.
        """
        total_count, correct_count = 0.0, 0.0
        for p_slot, r_slot, p_intent, r_intent in zip(pred_slot, real_slot, pred_intent, real_intent):
            if p_slot == r_slot and p_intent == r_intent:
                correct_count += 1.0
            # else:
            #     print(p_slot[:5])
            #     print(r_slot[:5])
            #     print(p_intent[:5])
            #     print(r_intent[:5])
            total_count += 1.0

        return 1.0 * correct_count / total_count

    @staticmethod
    def accuracy(pred_list, real_list):
        """
        Get accuracy measured by predictions and ground-trues.
        """

        pred_array = np.array(list(Evaluator.expand_list(pred_list)))
        real_array = np.array(list(Evaluator.expand_list(real_list)))
        return (pred_array == real_array).sum() * 1.0 / len(pred_array)

    @staticmethod
    def f1_score_intents(pred_array, real_array):
        pred_array = pred_array.transpose()
        real_array = real_array.transpose()
        P, R, F1 = 0, 0, 0
        for i in range(pred_array.shape[0]):
            TP, FP, FN = 0, 0, 0
            for j in range(pred_array.shape[1]):
                if (pred_array[i][j] + real_array[i][j]) == 2:
                    TP += 1
                elif real_array[i][j] == 1 and pred_array[i][j] == 0:
                    FN += 1
                elif pred_array[i][j] == 1 and real_array[i][j] == 0:
                    FP += 1
            precision = TP / float(TP + FP) if (TP + FP) != 0 else 0
            recall = TP / float(TP + FN) if (TP + FN) != 0 else 0
            F1 += 2 * precision * recall / float(precision + recall) if (precision + recall) != 0 else 0
            P += precision
            R += recall
        P /= pred_array.shape[0]
        R /= pred_array.shape[0]
        F1 /= pred_array.shape[0]
        return F1

    @staticmethod
    def f1_score(pred_list, real_list):
        """
        Get F1 score measured by predictions and ground-trues.
        """

        tp, fp, fn = 0.0, 0.0, 0.0
        for i in range(len(pred_list)):
            seg = set()
            result = [elem.strip() for elem in pred_list[i]]
            target = [elem.strip() for elem in real_list[i]]

            j = 0
            while j < len(target):
                cur = target[j]
                if cur[0] == 'B':
                    k = j + 1
                    while k < len(target):
                        str_ = target[k]
                        if not (str_[0] == 'I' and cur[1:] == str_[1:]):
                            break
                        k = k + 1
                    seg.add((cur, j, k - 1))
                    j = k - 1
                j = j + 1

            tp_ = 0
            j = 0
            while j < len(result):
                cur = result[j]
                if cur[0] == 'B':
                    k = j + 1
                    while k < len(result):
                        str_ = result[k]
                        if not (str_[0] == 'I' and cur[1:] == str_[1:]):
                            break
                        k = k + 1
                    if (cur, j, k - 1) in seg:
                        tp_ += 1
                    else:
                        fp += 1
                    j = k - 1
                j = j + 1

            fn += len(seg) - tp_
            tp += tp_

        p = tp / (tp + fp) if tp + fp != 0 else 0
        r = tp / (tp + fn) if tp + fn != 0 else 0
        return 2 * p * r / (p + r) if p + r != 0 else 0

    """
    Max frequency prediction. 
    """

    @staticmethod
    def max_freq_predict(sample):
        predict = []
        for items in sample:
            predict.append(Counter(items).most_common(1)[0][0])
        return predict

    @staticmethod
    def exp_decay_predict(sample, decay_rate=0.8):
        predict = []
        for items in sample:
            item_dict = {}
            curr_weight = 1.0
            for item in items[::-1]:
                item_dict[item] = item_dict.get(item, 0) + curr_weight
                curr_weight *= decay_rate
            predict.append(sorted(item_dict.items(), key=lambda x_: x_[1])[-1][0])
        return predict

    @staticmethod
    def expand_list(nested_list):
        for item in nested_list:
            if isinstance(item, (list, tuple)):
                for sub_item in Evaluator.expand_list(item):
                    yield sub_item
            else:
                yield item

    @staticmethod
    def nested_list(items, seq_lens):
        num_items = len(items)
        trans_items = [[] for _ in range(0, num_items)]

        count = 0
        for jdx in range(0, len(seq_lens)):
            for idx in range(0, num_items):
                trans_items[idx].append(items[idx][count:count + seq_lens[jdx]])
            count += seq_lens[jdx]

        return trans_items
