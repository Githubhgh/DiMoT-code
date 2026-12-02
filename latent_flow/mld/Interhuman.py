import numpy as np
import torch
import random
import os
from torch.utils import data
from tqdm import tqdm
from os.path import join as pjoin


from mld.data.base import BASEDataModule
import codecs as cs
from torch.utils import data
import random
from rich.progress import track
from os.path import join as pjoin


from mld.data.utils import load_motion,process_motion_np, rigid_transform, MotionNormalizerTorch, MotionNormalizer
from mld.utils.quaternion import qmul_np, qinv_np, qrot_np

#from body_parts import *

from yacs.config import CfgNode as CN
_C = CN(new_allowed=True)

def default_config() -> CN:
    """
    Get a yacs CfgNode object with the default config values.
    """
    # Return a clone so that the defaults will not be altered
    # This is for the "local variable" use pattern
    return _C.clone()


def read_data_list(file_path):
    try:
        with open(file_path, "r") as file:
            return file.readlines()
    except Exception as e:
        print(e, file_path)
        return []


def get_config(config_file: str, merge: bool = True) -> CN:
    """
    Read a config file and optionally merge it with the default config file.
    Args:
      config_file (str): Path to config file.
      merge (bool): Whether to merge with the default config or not.
    Returns:
      CfgNode: Config as a yacs CfgNode object.
    """
    if merge:
      cfg = default_config()
    else:
      cfg = CN(new_allowed=True)
    cfg.merge_from_file(config_file)
    cfg.freeze()
    return cfg


class IH_HumanML3DDataModule(BASEDataModule):

    def __init__(self,
                 cfg,
                 batch_size,
                 num_workers,
                 collate_fn=None,
                 phase="train",
                 **kwargs):
        super().__init__(batch_size=batch_size,
                         num_workers=num_workers,
                         collate_fn=collate_fn)
        self.save_hyperparameters(logger=False)
        self.name = "interhuman"
        self.njoints = 22

        self.Dataset = InterHumanDataset
        self.cfg = cfg
        sample_overrides = {
            "split": "val",
            "tiny": True,
            "progress_bar": False
        }
        self.MN = MotionNormalizerTorch() # mean.shape [262]
        self.nfeats = 524

    def feats2joints(self, features): # [32,300,262]

        if features.shape[-1] != 524:
            features_motion = self.MN.backward(features.clone())
            joints = features_motion[..., :22*3].reshape(features.shape[0:2]+(22,3)) # [32,300,22,3]
            return joints

        
        elif features.shape[-1] == 524:
            features_motion1 = self.MN.backward(features[...,:262].clone())
            features_motion2 = self.MN.backward(features[...,262:].clone())
            joints1 = features_motion1[..., :22*3].reshape(features.shape[0:2]+(22,3)) # [32,300,22,3]
            joints2 = features_motion2[..., :22*3].reshape(features.shape[0:2]+(22,3)) ## [32,300,22,3]
        return torch.concat([joints1, joints2], -2) # [32,300,44,3]




    def joints2feats(self, features):
        raise Exception

        features = process_file(features, self.njoints)[0]
        # mean = torch.tensor(self.hparams.mean).to(features)
        # std = torch.tensor(self.hparams.std).to(features)
        # features = (features - mean) / std
        return features

    def renorm4t2m(self, features):
        raise Exception

        # renorm to t2m norms for using t2m evaluators
        ori_mean = torch.tensor(self.hparams.mean).to(features)
        ori_std = torch.tensor(self.hparams.std).to(features)
        eval_mean = torch.tensor(self.hparams.mean_eval).to(features)
        eval_std = torch.tensor(self.hparams.std_eval).to(features)
        features = features * ori_std + ori_mean
        features = (features - eval_mean) / eval_std

        return features

    def mm_mode(self, mm_on=True):
    
        # random select samples for mm
        if mm_on:
            self.is_mm = True
            self.data_list = self.test_dataset.data_list
            self.mm_list = np.random.choice(self.data_list,
                                            self.cfg.TEST.MM_NUM_SAMPLES,
                                            replace=False)
            self.test_dataset.data_list = self.mm_list
        else:
            self.is_mm = False
            self.test_dataset.data_list = self.data_list




class InterHumanDataset(data.Dataset):
    def __init__(self, mode, role_graph = False):

        if mode=='train':
            opt = get_config("configs/base_config.yaml").DATASET.interhuman
        elif mode == 'test':
            opt = get_config("configs/base_config.yaml").DATASET.interhuman_test
        elif mode == 'val':
            opt = get_config("configs/base_config.yaml").DATASET.interhuman_test
        self.role_graph = role_graph
        self.opt = opt
        self.max_cond_length = 1
        self.min_cond_length = 1
        self.max_gt_length = 300
        self.min_gt_length = 15

        self.max_length = self.max_cond_length + self.max_gt_length -1
        self.min_length = self.min_cond_length + self.min_gt_length -1

        self.motion_rep = opt.MOTION_REP
        self.data_list = []
        self.motion_dict = {}

        self.cache = opt.CACHE

        #ignore_list = []
        # try:
        #     ignore_list = open(os.path.join(opt.DATA_ROOT, "ignore_list.txt"), "r").readlines()
        # except Exception as e:
        #     print(e)
        data_list = []

        if self.opt.MODE == "train":
            data_list = read_data_list(os.path.join(opt.DATA_ROOT, "train.txt"))
            if 'debug' in os.environ.get('MLD'):
                data_list = open(os.path.join(opt.DATA_ROOT, "train_debug.txt"), "r").readlines()
        elif self.opt.MODE == "val":
            data_list = read_data_list(os.path.join(opt.DATA_ROOT, "val.txt"))
        elif self.opt.MODE == "test":
            data_list = read_data_list(os.path.join(opt.DATA_ROOT, "test.txt"))
            # if 'debug' in os.environ.get('MLD'):
            #     data_list = read_data_list(os.path.join(opt.DATA_ROOT, "test_debug.txt"))



        random.shuffle(data_list)
        # data_list = data_list[:70]

        index = 0
        for root, dirs, files in os.walk(pjoin(opt.DATA_ROOT)):
            for file in tqdm(files):
                if file.endswith(".npy") and "person1" in root:
                    motion_name = file.split(".")[0]
                    # if file.split(".")[0]+"\n" in ignore_list: # or int(motion_name)>1000
                    #     print("ignore: ", file)
                    #     continue
                    if file.split(".")[0]+"\n" not in data_list:
                        continue
                    file_path_person1 = pjoin(root, file)
                    file_path_person2 = pjoin(root.replace("person1", "person2"), file)
                    text_path = file_path_person1.replace("motions_processed", "annots").replace("person1", "").replace("npy", "txt")

                    #try:
                    texts = [item.replace("\n", "") for item in open(text_path, "r", encoding='utf-8').readlines()]
                    #except:
                        #texts = []
                        #print('Erros in ', text_path)
                    texts_swap = [item.replace("\n", "").replace("left", "tmp").replace("right", "left").replace("tmp", "right")
                                  .replace("clockwise", "tmp").replace("counterclockwise","clockwise").replace("tmp","counterclockwise") for item in texts]


                    motion1, motion1_swap = load_motion(file_path_person1, self.min_length, swap=True)
                    motion2, motion2_swap = load_motion(file_path_person2, self.min_length, swap=True)
                    if motion1 is None:
                        continue

                    if self.cache:
                        self.motion_dict[index] = [motion1, motion2]
                        self.motion_dict[index+1] = [motion1_swap, motion2_swap]
                    else:
                        self.motion_dict[index] = [file_path_person1, file_path_person2]
                        self.motion_dict[index + 1] = [file_path_person1, file_path_person2]




                    if True:
                        self.data_list.append({
                            "name": motion_name,
                            "motion_id": index,
                            "swap":False,
                            "texts":texts
                        })

                        if opt.MODE == "train":
                            self.data_list.append({
                                "name": motion_name+"_swap",
                                "motion_id": index+1,
                                "swap": True,
                                "texts": texts_swap,
                            })
                    index += 2


        
        # if self.role_graph:
        #     self.data_list = return_role_graph(self.opt.MODE, self.data_list)
        
        self.normalizer_ih = MotionNormalizer()
        self.mean_ih = self.normalizer_ih.motion_mean
        self.std_ih = self.normalizer_ih.motion_std
        print("total in Interhuman dataset: ", len(self.data_list))

    def real_len(self):
        return len(self.data_list)

    def __len__(self):
        return self.real_len()*1

    def __getitem__(self, item):
        idx = item % self.real_len()
        data = self.data_list[idx]

        name = data["name"]
        motion_id = data["motion_id"]
        swap = data["swap"]


        if 'indi_text' in os.environ.get('MLD'):
            text_individual1 = random.choice(data["texts_individual1"]).strip()
            text_individual2 = random.choice(data["texts_individual2"]).strip()



        ### Deal with the motion
        if self.cache:
            full_motion1, full_motion2 = self.motion_dict[motion_id]
        else:
            file_path1, file_path2 = self.motion_dict[motion_id]
            motion1, motion1_swap = load_motion(file_path1, self.min_length, swap=swap)
            motion2, motion2_swap = load_motion(file_path2, self.min_length, swap=swap)
            if swap:
                full_motion1 = motion1_swap
                full_motion2 = motion2_swap
            else:
                full_motion1 = motion1
                full_motion2 = motion2

        # 2026-11-18 (user + Astra #1): length augmentation - with prob AUG_CROP_P take a synchronised two-person window of
        # fraction U[AUG_CROP_MIN, 1] of the clip (before the usual 300-frame crop); text unchanged; train split only
        _p = float(os.environ.get('AUG_CROP_P', '0'))
        if _p > 0 and self.opt.MODE == 'train' and random.random() < _p:
            _n0 = full_motion1.shape[0]; _n = max(self.min_length + 1, int(round(_n0 * random.uniform(float(os.environ.get('AUG_CROP_MIN', '0.7')), 1.0))))
            _n = min(_n, _n0); _s = random.randint(0, _n0 - _n)
            full_motion1 = full_motion1[_s:_s + _n]; full_motion2 = full_motion2[_s:_s + _n]
        length = full_motion1.shape[0]
        if length > self.max_length:
            idx = random.choice(list(range(0, length - self.max_gt_length, 1)))
            gt_length = self.max_gt_length
            motion1 = full_motion1[idx:idx + gt_length]
            motion2 = full_motion2[idx:idx + gt_length]

        else:
            idx = 0
            gt_length = min(length - idx, self.max_gt_length )
            motion1 = full_motion1[idx:idx + gt_length]
            motion2 = full_motion2[idx:idx + gt_length]

        if np.random.rand() > 0.5:
            motion1, motion2 = motion2, motion1
        motion1, root_quat_init1, root_pos_init1 = process_motion_np(motion1, 0.001, 0, n_joints=22)
        motion2, root_quat_init2, root_pos_init2 = process_motion_np(motion2, 0.001, 0, n_joints=22)
        r_relative = qmul_np(root_quat_init2, qinv_np(root_quat_init1))
        angle = np.arctan2(r_relative[:, 2:3], r_relative[:, 0:1])

        xz = qrot_np(root_quat_init1, root_pos_init2 - root_pos_init1)[:, [0, 2]]
        relative = np.concatenate([angle, xz], axis=-1)[0]
        motion2 = rigid_transform(relative, motion2)

        gt_motion1 = motion1
        gt_motion2 = motion2

        gt_length = len(gt_motion1)


        
        if gt_length < self.max_gt_length:
            padding_len = self.max_gt_length - gt_length
            D = gt_motion1.shape[1]
            padding_zeros = np.zeros((padding_len, D))
            gt_motion1 = np.concatenate((gt_motion1, padding_zeros), axis=0)
            gt_motion2 = np.concatenate((gt_motion2, padding_zeros), axis=0)


        assert len(gt_motion1) == self.max_gt_length
        assert len(gt_motion2) == self.max_gt_length

        #if np.random.rand() > 0.5:
            #gt_motion1, gt_motion2 = gt_motion2, gt_motion1

        
        
        motion = np.concatenate([gt_motion1, gt_motion2], 1)
        #motion = gt_motion1
        m_length = length
        


        text = random.choice(data["texts"]).strip()
        if 'indi_text' in os.environ.get('MLD'): 
            return None, None, text, None, motion, len(motion1), None, text_individual1, text_individual2 
        if 'relative_cond' in os.environ.get('MLD'): 
            return None, None, text, None, motion, len(motion1), None, name, relative
        else:
            return None, None, text, None, motion, len(motion1), None, name
    
        
        #return name, text, gt_motion1, gt_motion2, gt_length
        # t2m only need index 2,4,5,6 -> caption, motion, m_length, 
        
        #caption -> [0:3]
        #text: 'two people are standing shoulder to shoulder. one person points to the distance with their left hand, and then leads the other person forward by pulling them gently.'


from mld.data.utils import collate_tensors
def ih_collate(batch):
    notnone_batches = [b for b in batch if b is not None]
    #notnone_batches.sort(key=lambda x: x[3], reverse=True)
    # batch.sort(key=lambda x: x[3], reverse=True)


    adapted_batch = {
            "motion":
            collate_tensors([torch.tensor(b[4]).float() for b in notnone_batches]),
            "text": [b[2] for b in notnone_batches],
            "length": [b[5] for b in notnone_batches],
            "word_embs":
            torch.tensor([0 for b in notnone_batches]),
            "pos_ohot":
            torch.tensor([0 for b in notnone_batches]),
            "text_len":
            torch.tensor([0 for b in notnone_batches]),
            "tokens": torch.tensor([0 for b in notnone_batches]),
            "name": [b[7] for b in notnone_batches],
            #"pair_motion": 
            #collate_tensors([torch.tensor(b[7]).float() for b in notnone_batches]),
            #"V": [b[7] for b in notnone_batches],
            #"entities": [b[8] for b in notnone_batches],
            #"relations": [b[9] for b in notnone_batches],
        }



    return adapted_batch
