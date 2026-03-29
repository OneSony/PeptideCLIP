# Copyright (c) DP Technology.
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.
from IPython import embed as debug_embedded
import logging
import os
from collections.abc import Iterable
from sklearn.metrics import roc_auc_score
from xmlrpc.client import Boolean
import numpy as np
import torch
import pickle
from tqdm import tqdm
from unicore import checkpoint_utils
import unicore
from unicore.data import (AppendTokenDataset, Dictionary, EpochShuffleDataset,
                          FromNumpyDataset, NestedDictionaryDataset,
                          PrependTokenDataset, RawArrayDataset,LMDBDataset, RawLabelDataset,
                          RightPadDataset, RightPadDataset2D, TokenizeDataset,SortDataset,data_utils)
from unicore.tasks import UnicoreTask, register_task
from unimol.data import (PeptideAffinityDataset, CroppingPocketDataset,
                         CrossDistanceDataset, DistanceDataset,
                         EdgeTypeDataset, KeyDataset, LengthDataset,
                         NormalizeDataset, NormalizeDockingPoseDataset,
                         PrependAndAppend2DDataset, RemoveHydrogenDataset,
                         RemoveHydrogenPocketDataset, RightPadDatasetCoord,
                         RightPadDatasetCross2D, TTADockingPoseDataset, AffinityPocketDataset, ResamplingDataset)
from rdkit.ML.Scoring.Scoring import CalcBEDROC, CalcAUC
from sklearn.metrics import roc_curve
logger = logging.getLogger(__name__)


def re_new(y_true, y_score, ratio):
    fp = 0
    tp = 0
    p = sum(y_true)
    n = len(y_true) - p
    num = ratio*n
    sort_index = np.argsort(y_score)[::-1]
    for i in range(len(sort_index)):
        index = sort_index[i]
        if y_true[index] == 1:
            tp += 1
        else:
            fp += 1
            if fp>= num:
                break
    return (tp*n)/(p*fp)


def calc_re(y_true, y_score, ratio_list):
    fpr, tpr, thresholds = roc_curve(y_true, y_score, pos_label=1)
    res2 = {}
    total_active_compounds = sum(y_true)
    total_compounds = len(y_true)
    
    for ratio in ratio_list:
        res2[str(ratio)] = re_new(y_true, y_score, ratio)

    return res2

def cal_metrics(y_true, y_score, alpha):
    """
    Calculate BEDROC score and other metrics for pocket similarity evaluation.
    """
    scores = np.expand_dims(y_score, axis=1)
    y_true_array = np.array(y_true)
    y_true_expanded = np.expand_dims(y_true_array, axis=1)
    scores = np.concatenate((scores, y_true_expanded), axis=1)
    scores = scores[scores[:,0].argsort()[::-1]]
    bedroc = CalcBEDROC(scores, 1, 80.5)
    
    # 计算各个比例下的positive样本统计
    total_samples = len(y_true)
    total_positives = int(np.sum(y_true_array))
    
    index = np.argsort(y_score)[::-1]
    auc = CalcAUC(scores, 1)
    
    ratios = [0.005, 0.01, 0.02, 0.05, 0.1, 0.2, 0.5]
    ef = {}
    positive_counts = {}
    
    for i, ratio in enumerate(ratios):
        # 计算在这个比例下选择的样本数和其中positive的数量
        num_selected = int(total_samples * ratio)
        if num_selected == 0:
            num_selected = 1  # 至少选择1个样本
        
        selected_indices = index[:num_selected]
        positives_found = np.sum(y_true_array[selected_indices])
        
        # 手动计算EF值以确保一致性
        expected_positives = total_positives * ratio
        if expected_positives > 0:
            ef_calculated = positives_found / expected_positives
        else:
            ef_calculated = 0.0
        
        # 使用我们自己计算的EF值
        ef[str(ratio)] = ef_calculated
        positive_counts[str(ratio)] = int(positives_found)
        positive_counts[f"{ratio}_total"] = num_selected
    
    # 添加总体统计信息
    positive_counts["total_positives"] = total_positives
    positive_counts["total_samples"] = total_samples
    
    re_list = calc_re(y_true, y_score, [0.005, 0.01, 0.02, 0.05, 0.1, 0.2, 0.5])
    return auc, bedroc, ef, re_list, positive_counts


@register_task("peptideclip")
class PeptideCLIP(UnicoreTask):
    """Task for training pocket-pocket contrastive learning models."""

    @staticmethod
    def add_args(parser):
        """Add task-specific arguments to the parser."""
        parser.add_argument(
            "data",
            help="downstream data path",
        )
        parser.add_argument(
            "--finetune-pocket1-model",
            default=None,
            type=str,
            help="pretrained pocket model path for encoder 1",
        )
        parser.add_argument(
            "--finetune-pocket2-model",
            default=None,
            type=str,
            help="pretrained pocket model path for encoder 2",
        )
        parser.add_argument(
            "--dist-threshold",
            type=float,
            default=6.0,
            help="threshold for the distance between pockets",
        )
        parser.add_argument(
            "--max-pocket-atoms",
            type=int,
            default=256,
            help="selected maximum number of atoms in a pocket",
        )
        parser.add_argument(
            "--test-model",
            default=False,
            type=Boolean,
            help="whether test model",
        )
        parser.add_argument("--reg", action="store_true", help="regression task")

    def __init__(self, args, pocket_dictionary):
        super().__init__(args)
        self.pocket_dictionary = pocket_dictionary
        self.seed = args.seed
        # add mask token
        self.pocket_mask_idx = pocket_dictionary.add_symbol("[MASK]", is_special=True)
        self.batch_log_dir = getattr(args, 'batch_log_dir', None)
        self.batch_analysis_dir = getattr(args, 'batch_analysis_dir', None)

    @classmethod
    def setup_task(cls, args, **kwargs):
        pocket_dictionary = Dictionary.load(os.path.join(args.data, "dict_pkt.txt"))
        logger.info("pocket dictionary: {} types".format(len(pocket_dictionary)))
        return cls(args, pocket_dictionary)

    def load_dataset(self, split, **kwargs):
        """Load pocket-pocket paired dataset.
        Expected data format:
        'pocket1', 'pocket1_atoms', 'pocket1_coordinates', 
        'pocket2', 'pocket2_atoms', 'pocket2_coordinates', 'label'
        """
        data_path = os.path.join(self.args.data, split + ".lmdb")
        dataset = LMDBDataset(data_path)
        
        if split.startswith("train"):
            dataset = PeptideAffinityDataset(
                dataset,
                self.args.seed,
                "pocket1_atoms",
                "pocket1_coordinates",
                "pocket2_atoms",
                "pocket2_coordinates",
                "label",
                True,
            )
            tgt_dataset = KeyDataset(dataset, "affinity")
            # 是对的, 在PeptideAffinityDataset中把label改成了affinity
            pocket1_dataset_id = KeyDataset(dataset, "pocket1")
            pocket2_dataset_id = KeyDataset(dataset, "pocket2")
            
        else:
            dataset = PeptideAffinityDataset(
                dataset,
                self.args.seed,
                "pocket1_atoms",
                "pocket1_coordinates",
                "pocket2_atoms",
                "pocket2_coordinates",
                "label",
            )
            tgt_dataset = KeyDataset(dataset, "affinity")
            pocket1_dataset_id = KeyDataset(dataset, "pocket1")
            pocket2_dataset_id = KeyDataset(dataset, "pocket2")

        def PrependAndAppend(dataset, pre_token, app_token):
            dataset = PrependTokenDataset(dataset, pre_token)
            return AppendTokenDataset(dataset, app_token)

        # 处理第一个口袋
        dataset = RemoveHydrogenPocketDataset(
            dataset,
            "pocket1_atoms",
            "pocket1_coordinates",
            True,
            True,
        )
        dataset = CroppingPocketDataset(
            dataset,
            self.seed,
            "pocket1_atoms",
            "pocket1_coordinates",
            self.args.max_pocket_atoms,
        )

        # 处理第二个口袋
        dataset = RemoveHydrogenPocketDataset(
            dataset,
            "pocket2_atoms",
            "pocket2_coordinates",
            True,
            True,
        )
        dataset = CroppingPocketDataset(
            dataset,
            self.seed,
            "pocket2_atoms",
            "pocket2_coordinates",
            self.args.max_pocket_atoms,
        )

        # 归一化坐标
        apo_dataset = NormalizeDataset(dataset, "pocket1_coordinates")
        apo_dataset = NormalizeDataset(apo_dataset, "pocket2_coordinates")

        # 处理第一个口袋的特征
        src_pocket1_dataset = KeyDataset(apo_dataset, "pocket1_atoms")
        pocket1_len_dataset = LengthDataset(src_pocket1_dataset)
        src_pocket1_dataset = TokenizeDataset(
            src_pocket1_dataset,
            self.pocket_dictionary,
            max_seq_len=self.args.max_seq_len,
        )
        coord_pocket1_dataset = KeyDataset(apo_dataset, "pocket1_coordinates")
        src_pocket1_dataset = PrependAndAppend(
            src_pocket1_dataset,
            self.pocket_dictionary.bos(),
            self.pocket_dictionary.eos(),
        )
        pocket1_edge_type = EdgeTypeDataset(
            src_pocket1_dataset, len(self.pocket_dictionary)
        )
        coord_pocket1_dataset = FromNumpyDataset(coord_pocket1_dataset)
        distance_pocket1_dataset = DistanceDataset(coord_pocket1_dataset)
        coord_pocket1_dataset = PrependAndAppend(coord_pocket1_dataset, 0.0, 0.0)
        distance_pocket1_dataset = PrependAndAppend2DDataset(
            distance_pocket1_dataset, 0.0
        )

        # 处理第二个口袋的特征
        src_pocket2_dataset = KeyDataset(apo_dataset, "pocket2_atoms")
        pocket2_len_dataset = LengthDataset(src_pocket2_dataset)
        src_pocket2_dataset = TokenizeDataset(
            src_pocket2_dataset,
            self.pocket_dictionary,
            max_seq_len=self.args.max_seq_len,
        )
        coord_pocket2_dataset = KeyDataset(apo_dataset, "pocket2_coordinates")
        src_pocket2_dataset = PrependAndAppend(
            src_pocket2_dataset,
            self.pocket_dictionary.bos(),
            self.pocket_dictionary.eos(),
        )
        pocket2_edge_type = EdgeTypeDataset(
            src_pocket2_dataset, len(self.pocket_dictionary)
        )
        coord_pocket2_dataset = FromNumpyDataset(coord_pocket2_dataset)
        distance_pocket2_dataset = DistanceDataset(coord_pocket2_dataset)
        coord_pocket2_dataset = PrependAndAppend(coord_pocket2_dataset, 0.0, 0.0)
        distance_pocket2_dataset = PrependAndAppend2DDataset(
            distance_pocket2_dataset, 0.0
        )

        nest_dataset = NestedDictionaryDataset(
            {
                "net_input": {
                    # 第一个口袋的输入
                    "pocket1_src_tokens": RightPadDataset(
                        src_pocket1_dataset,
                        pad_idx=self.pocket_dictionary.pad(),
                    ),
                    "pocket1_src_distance": RightPadDataset2D(
                        distance_pocket1_dataset,
                        pad_idx=0,
                    ),
                    "pocket1_src_edge_type": RightPadDataset2D(
                        pocket1_edge_type,
                        pad_idx=0,
                    ),
                    "pocket1_src_coord": RightPadDatasetCoord(
                        coord_pocket1_dataset,
                        pad_idx=0,
                    ),
                    "pocket1_len": RawArrayDataset(pocket1_len_dataset),
                    
                    # 第二个口袋的输入
                    "pocket2_src_tokens": RightPadDataset(
                        src_pocket2_dataset,
                        pad_idx=self.pocket_dictionary.pad(),
                    ),
                    "pocket2_src_distance": RightPadDataset2D(
                        distance_pocket2_dataset,
                        pad_idx=0,
                    ),
                    "pocket2_src_edge_type": RightPadDataset2D(
                        pocket2_edge_type,
                        pad_idx=0,
                    ),
                    "pocket2_src_coord": RightPadDatasetCoord(
                        coord_pocket2_dataset,
                        pad_idx=0,
                    ),
                    "pocket2_len": RawArrayDataset(pocket2_len_dataset)
                },
                "target": {
                    "finetune_target": RawLabelDataset(tgt_dataset),
                },
                "pocket1_name": RawArrayDataset(pocket1_dataset_id),
                "pocket2_name": RawArrayDataset(pocket2_dataset_id),
            },
        )
        
        # 创建最终的数据集
        if split == "train":
                with data_utils.numpy_seed(self.args.seed):
                    shuffle = np.random.permutation(len(nest_dataset))
                self.datasets[split] = SortDataset(
                    nest_dataset,
                    sort_order=[shuffle],
                )
                # 应用重采样
                self.datasets[split] = ResamplingDataset(
                    self.datasets[split]
                )
        else:
            self.datasets[split] = nest_dataset

    def build_model(self, args):
        from unicore import models

        model = models.build_model(args, self)
        
        if args.finetune_pocket1_model is not None:
            print("load pretrain pocket1 model weight from...", args.finetune_pocket1_model)
            state = checkpoint_utils.load_checkpoint_to_cpu(
                args.finetune_pocket1_model,
            )
            model.pocket1_model.load_state_dict(state["model"], strict=False)
            
        if args.finetune_pocket2_model is not None:
            print("load pretrain pocket2 model weight from...", args.finetune_pocket2_model)
            state = checkpoint_utils.load_checkpoint_to_cpu(
                args.finetune_pocket2_model,
            )
            model.pocket2_model.load_state_dict(state["model"], strict=False)

        return model

    def train_step(
        self, sample, model, loss, optimizer, update_num, ignore_grad=False
    ): # 这里的sample是取完batch后的
        """训练步骤"""
        model.train()
        model.set_num_updates(update_num)
        
        with torch.autograd.profiler.record_function("forward"):
            loss, sample_size, logging_output = loss(model, sample)
        if ignore_grad:
            loss *= 0
        with torch.autograd.profiler.record_function("backward"):
            optimizer.backward(loss)
        return loss, sample_size, logging_output
    
    def valid_step(self, sample, model, loss, test=False):
        model.eval()
        with torch.no_grad():
            loss, sample_size, logging_output = loss(model, sample)
        return loss, sample_size, logging_output
