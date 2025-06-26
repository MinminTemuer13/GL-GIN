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
from tqdm import tqdm
from collections import Counter

# Utils functions copied from Slot-gated model, origin url:
# 	https://github.com/MiuLab/SlotGated-SLU/blob/master/utils.py
from utils import miulab
import fitlog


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

    def __init__(self, dataset, model, args):
        self.__dataset = dataset
        self.__model = model
        self.args = args
        self.__batch_size = args.batch_size
        self.__load_dir = args.load_dir

        if args.gpu:
            time_start = time.time()
            self.__model = self.__model.cuda()

            time_con = time.time() - time_start
            print("The model has been loaded into GPU and cost {:.6f} seconds.\n".format(time_con))

        self.__criterion_intent = nn.BCEWithLogitsLoss(reduction='sum')
        self.__criterion_slot = self.__model.crf

        self.__P_cond_SI = dataset.P_cond_SI.cuda()
        self.__P_trans_SS = dataset.P_trans_SS.cuda()

        self.__optimizer = optim.AdamW(
            self.__model.parameters(),
            lr=self.__dataset.learning_rate,  # 假设超参数在 self.__args
            weight_decay=self.__dataset.l2_penalty  # 假设超参数在 self.__args
        )

        self.__scheduler = ReduceLROnPlateau(
            self.__optimizer,
            mode='max',  # 'max'表示监控的指标越大越好, 'min'表示越小越好
            factor=0.5,  # 当指标不再提升时，学习率乘以该因子 (e.g., 0.0005 -> 0.00025)
            patience=50,  # 指标连续n个epoch没有提升，就降低学习率
            min_lr=5e-6  # 学习率最小不低于这个值
        )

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
        dataloader = self.__dataset.batch_delivery('train')
        for epoch in range(0, self.__dataset.num_epoch):
            total_slot_loss, total_intent_loss = 0.0, 0.0
            total_reg_si_loss, total_reg_ss_loss = 0.0, 0.0
            time_start = time.time()
            self.__model.train()

            for text_batch, slot_batch, intent_batch in tqdm(dataloader, ncols=80):
                padded_text, [sorted_slot, sorted_intent], seq_lens = self.__dataset.add_padding(
                    text_batch, [(slot_batch, True), (intent_batch, False)])

                sorted_intent_multi_hot = []
                for intents in sorted_intent:
                    res = [0.] * len(self.__dataset.intent_alphabet)
                    if len(intents) == 0:
                        continue
                    if isinstance(intents[0], list):
                        for label in intents[0]:
                            res[label] = 1.
                    else:
                        for label in intents:
                            res[label] = 1.
                    sorted_intent_multi_hot.append(res)

                text_var = torch.LongTensor(padded_text)
                intent_var = torch.Tensor(sorted_intent_multi_hot)
                slot_var = torch.LongTensor(sorted_slot)
                # slot_target_one_hot = F.one_hot(slot_var, num_classes=len(self.__dataset.slot_alphabet)).float()

                if self.args.gpu:
                    text_var = text_var.cuda()
                    slot_var = slot_var.cuda()
                    intent_var = intent_var.cuda()

                # 1. 调用模型，并获取所有需要的输出
                intent_logits, _, intent_probs_per_token, slot_emissions, _, slot_probs_per_token = self.__model(text_var)

                # 2. 计算主损失
                mask = (text_var != self.__model.padding_idx).to(torch.uint8)
                intent_loss = self.__criterion_intent(intent_logits, intent_var.float())
                slot_loss = -self.__criterion_slot(slot_emissions, slot_var, mask, reduction='sum')

                # 3. 计算正则化损失
                reg_loss_si = self.calculate_reg_loss_si(
                    intent_probs_per_token,
                    slot_probs_per_token,
                    mask
                )
                reg_loss_ss = self.calculate_reg_loss_ss(
                    slot_probs_per_token,
                    mask
                )

                # 4. 计算总损失
                # 将主损失和正则化损失加权求和
                intent_loss_alpha = self.args.intent_loss_alpha
                slot_loss_alpha = self.args.slot_loss_alpha

                batch_loss = slot_loss_alpha * slot_loss + intent_loss_alpha * intent_loss

                # 正则化权重
                reg_si_alpha = self.args.reg_si_alpha
                reg_ss_alpha = self.args.reg_ss_alpha

                if batch_loss < 50000:
                    batch_loss += reg_si_alpha * reg_loss_si + reg_ss_alpha * reg_loss_ss

                self.__optimizer.zero_grad()
                batch_loss.backward()
                torch.nn.utils.clip_grad_norm_(self.__model.parameters(), max_norm=5.0)
                self.__optimizer.step()

                try:
                    total_slot_loss += slot_loss_alpha * slot_loss.cpu().item()
                    total_intent_loss += intent_loss_alpha * intent_loss.cpu().item()
                    total_reg_si_loss += reg_si_alpha * reg_loss_si.cpu().item()
                    total_reg_ss_loss += reg_ss_alpha * reg_loss_ss.cpu().item()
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
                '[Epoch {:2d}]: The total slot loss on train data is {:2.6f}, intent data is {:2.6f}, ' \
                's2i reg is {:2.6f}, s2s reg is {:2.6f}, cost about {:2.6} seconds.' \
                ''.format(epoch, total_slot_loss, total_intent_loss, total_reg_si_loss, total_reg_ss_loss, time_con)
            )


            change, time_start = False, time.time()
            dev_slot_f1_score, dev_intent_f1_score, dev_slot_acc_score, dev_intent_acc_score, dev_sent_acc_score = self.estimate(
                if_dev=True,
                test_batch=self.__batch_size,
                args=self.args
            )

            # 动态更新学习率
            old_lr = self.__optimizer.param_groups[0]['lr']
            self.__scheduler.step(dev_sent_acc_score)
            new_lr = self.__optimizer.param_groups[0]['lr']
            if new_lr < old_lr:
                print(f"【Learning rate reduced from {old_lr} to {new_lr}】")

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
            ss, pred_slot, real_slot, pred_intent, real_intent = self.prediction(
                self.__model, self.__dataset, "dev", test_batch, args
            )
        else:
            ss, pred_slot, real_slot, pred_intent, real_intent = self.prediction(
                self.__model, self.__dataset, "test", test_batch, args
            )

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

    def calculate_reg_loss_si(self, probs_per_token_intent, probs_per_token_slot, padding_mask, epsilon=1e-10):
        """
        计算 Intent-Slot 正则化损失。
        对每个 token，计算由其意图预测引导的“期望槽位分布”，并用其指导真实的槽位预测。
        期望槽位分布的计算基于“锐化”后的先验知识。

        Args:
            probs_per_token_intent (Tensor): 模型的词元级意图预测概率, shape: [B, L, K]
            probs_per_token_slot (Tensor): 模型的词元级槽位预测概率, shape: [B, L, M]
            padding_mask (Tensor): padding 掩码, True 代表是 padding 位置, shape: [B, L]
        """
        # --- Step 1: 计算每个 token 上的期望意图分布 ---
        # 使用的是 P(Intent|Slot) 的先验知识 self.P_cond_SI
        # 逻辑: q_S_t · P(I|S)
        # 矩阵维度: [B, L, M] @ [M, K] -> [B, L, K]
        # M = num_slots, K = num_intents
        p_intent_expected = probs_per_token_slot @ self.__P_cond_SI

        # --- Step 2: 计算 token-wise 的交叉熵损失 ---
        # 我们希望模型的意图预测分布 q(I) (probs_per_token_intent)
        # 逼近我们基于槽位预测推导出的期望意图分布 p(I) (p_intent_expected)。
        # 交叉熵 H(p, q) = -Σ p(x) * log(q(x))
        # [B, L, K]
        token_wise_loss = -torch.sum(p_intent_expected * torch.log(probs_per_token_intent + epsilon), dim=-1)

        # --- Step 3: 对损失进行聚合 ---
        # 使用掩码，只对真实 token 的损失进行求和，True for no padding
        loss = torch.sum(token_wise_loss * padding_mask.float())

        return loss

    def calculate_reg_loss_ss(self, probs_per_token_slot, padding_mask, epsilon=1e-10):
        """
        计算 Slot-Slot 转移概率一致性的 KL 散度损失。
        使用锐化后的先验知识 P_sharpened_SS。

        Args:
            probs_per_token_slot (Tensor): 模型的词元级槽位预测概率, shape: [B, L, M]
            padding_mask (Tensor): padding 掩码, True 代表是 padding 位置, shape: [B, L]
        """
        # 获取 'O' 的索引
        o_index = self.__dataset.slot_alphabet.get_index('O')

        # 创建一个 mask 来排除 'O' 作为前置槽位
        # M 是槽位总数
        M = probs_per_token_slot.size(-1)
        # 创建一个全1的向量，只把 'O' 的位置设为 0
        not_o_mask = torch.ones(M).cuda()
        not_o_mask[o_index] = 0

        # 计算模型内生的经验转移概率矩阵 Q_trans_SS (这部分逻辑不变)
        p_prev = probs_per_token_slot[:, :-1, :]
        p_curr = probs_per_token_slot[:, 1:, :]
        Q_joint_trans_per_step = p_prev.unsqueeze(-1) * p_curr.unsqueeze(-2)

        # padding_mask: True for real token
        valid_transitions_mask = (padding_mask[:, :-1] & padding_mask[:, 1:]).float()
        Q_joint_trans_per_step *= valid_transitions_mask.unsqueeze(-1).unsqueeze(-1)

        Q_joint_trans_sum = torch.sum(Q_joint_trans_per_step, dim=(0, 1))

        # 在计算前，将与 'O' 相关的联合信念清零 ---
        # not_o_mask.unsqueeze(-1) -> [M, 1]
        # 这样乘法会广播，将 Q_joint_trans_sum 的第 o_index 行全部置为 0
        Q_joint_trans_sum_masked = Q_joint_trans_sum * not_o_mask.unsqueeze(-1)

        Q_prev_sum = torch.sum(Q_joint_trans_sum_masked, dim=1)
        Q_trans_SS = torch.div(Q_joint_trans_sum_masked, Q_prev_sum.unsqueeze(-1) + epsilon)

        # 比较模型内生的转移矩阵 Q_trans_SS 和锐化后的先验转移矩阵 P_sharpened_SS
        loss = F.kl_div((Q_trans_SS + epsilon).log(), self.__P_trans_SS, reduction='sum')
        return loss


    @staticmethod
    def validate(model_path, dataset, batch_size, num_intent, args):
        """
        validation will write mistaken samples to files and make scores.
        """

        if args.gpu:
            model = torch.load(model_path)
        else:
            model = torch.load(model_path, map_location=torch.device('cpu'))

        ss, pred_slot, real_slot, pred_intent, real_intent = Processor.prediction(
            model, dataset, "test", batch_size, args
        )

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

    @staticmethod
    def prediction(model, dataset, mode, batch_size, args):
        model.eval()

        if mode == "dev":
            dataloader = dataset.batch_delivery('dev', batch_size=batch_size, shuffle=False, is_digital=False)
        elif mode == "test":
            dataloader = dataset.batch_delivery('test', batch_size=batch_size, shuffle=False, is_digital=False)
        else:
            raise Exception("Argument error! mode belongs to {\"dev\", \"test\"}.")

        pred_slot, real_slot = [], []
        pred_intent, real_intent = [], []
        all_token = []
        for text_batch, slot_batch, intent_batch in tqdm(dataloader, ncols=80):
            padded_text, [sorted_slot, sorted_intent], seq_lens = dataset.add_padding(
                text_batch, [(slot_batch, False), (intent_batch, False)],
                digital=False
            )
            real_slot.extend(sorted_slot)
            all_token.extend([pt[:seq_lens[idx]] for idx, pt in enumerate(padded_text)])
            for intents in list(Evaluator.expand_list(sorted_intent)):
                if '#' in intents:
                    real_intent.append(intents.split('#'))
                else:
                    real_intent.append([intents])

            digit_text = dataset.word_alphabet.get_index(padded_text)
            var_text = torch.LongTensor(digit_text)
            if args.gpu:
                var_text = var_text.cuda()

            # todo 第二个
            _, intent_probs, _, _, slot_predicts, _ = model(var_text)

            predicted_intent_labels_bool = (intent_probs > args.intent_threshold)
            predicted_slot_labels = slot_predicts # (B, S)

            actual_current_batch_size = predicted_intent_labels_bool.size(0)
            for i in range(actual_current_batch_size):
                current_seq_len = seq_lens[i]  # 获取当前序列的实际长度
                # 处理意图
                true_intent_indices = predicted_intent_labels_bool[i].nonzero(as_tuple=True)[0].tolist()
                pred_intent.append(dataset.intent_alphabet.get_instance(true_intent_indices))
                # 处理槽位
                current_predicted_slot_indices = predicted_slot_labels[i]  # 形状是 (max_seq_len,)
                pred_slot.append(dataset.slot_alphabet.get_instance(current_predicted_slot_indices[:current_seq_len]))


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

        model.train()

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
            #     print(p_slot)
            #     print(r_slot)
            #     print(p_intent)
            #     print(r_intent)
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
