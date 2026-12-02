import os
from pathlib import Path
import numpy as np
import torch
from pytorch_lightning import LightningModule
from mld.models.metrics import MotionMetrics
from os.path import join as pjoin
from collections import OrderedDict


class BaseModel(LightningModule):

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.times = []

    def __post_init__(self):
        trainable, nontrainable = 0, 0
        for p in self.parameters():
            if p.requires_grad:
                trainable += np.prod(p.size())
            else:
                nontrainable += np.prod(p.size())

        self.hparams.n_params_trainable = trainable
        self.hparams.n_params_nontrainable = nontrainable

    def training_step(self, batch, batch_idx):
        return self.allsplit_step("train", batch, batch_idx)

    def validation_step(self, batch, batch_idx):
        return self.allsplit_step("val", batch, batch_idx)

    def test_step(self, batch, batch_idx):
        # if len(self.times) *self.cfg.TEST.BATCH_SIZE % (100) > 0 and len(self.times) > 0:
        #     print(f"Average time per sample ({self.cfg.TEST.BATCH_SIZE*len(self.times)}): ", np.mean(self.times)/self.cfg.TEST.BATCH_SIZE)
        return self.allsplit_step("test", batch, batch_idx)

    def predict_step(self, batch, batch_idx):
        return self.forward(batch)

    def allsplit_epoch_end(self, split: str, outputs):
        dico = {}
        os.environ['mld_current_epoch'] = str(self.trainer.current_epoch+1)
        if split in ["train", "val"]:
            losses = self.losses[split]
            loss_dict = losses.compute(split)
            losses.reset()
            dico.update({
                losses.loss2logname(loss, split): value.item()
                for loss, value in loss_dict.items() if not torch.isnan(value)
            })
            print('Epoch: ', self.trainer.current_epoch, {k: v for k, v in dico.items() if v != 0})

        if split in ["val", "test"]:
            if self.trainer.datamodule.is_mm and "TM2TMetrics" in self.active_metrics:
                metrics_dicts = ['MMMetrics']
            else:
                metrics_dicts = self.active_metrics
            
            # Compute metrics from the single unified instance
            metrics_dict = self.metrics.compute(sanity_flag=self.trainer.sanity_checking)
            
            # Reset metrics after computation
            self.metrics.reset()
            
            # Filter and log only the activated metrics
            for metric_name, value in metrics_dict.items():
                # Only log metrics that belong to activated metric types
                dico[f"Metrics/{metric_name}"] = value.item() if hasattr(value, 'item') else value
        if split != "test":
            dico.update({
                "epoch": float(self.trainer.current_epoch),
                "step": float(self.trainer.current_epoch),
            })
        # don't write sanity check into log
        if not self.trainer.sanity_checking:
            self.log_dict(dico, sync_dist=True, rank_zero_only=True)

    def on_train_epoch_end(self, outputs=None):
        return self.allsplit_epoch_end("train", outputs)

    def on_validation_epoch_end(self, outputs=None):
        # # ToDo
        # # re-write vislization checkpoint?
        # # visualize validation
        # parameters = {"xx",xx}
        # vis_path = viz_epoch(self, dataset, epoch, parameters, module=None,
        #                         folder=parameters["folder"], writer=None, exps=f"_{dataset_val.dataset_name}_"+val_set)
        return self.allsplit_epoch_end("val", outputs)

    def on_test_epoch_end(self, outputs=None):
        #self.save_npy(outputs)
        self.cfg.TEST.REP_I = self.cfg.TEST.REP_I + 1

        return self.allsplit_epoch_end("test", outputs)

    # def on_save_checkpoint(self, checkpoint):
    #     # don't save clip to checkpoint
    #     state_dict = checkpoint['state_dict']
    #     clip_k = []
    #     for k, v in state_dict.items():
    #         if 'text_encoder' in k:
    #             clip_k.append(k)
    #     for k in clip_k:
    #         del checkpoint['state_dict'][k]

    # def on_load_checkpoint(self, checkpoint):
    #     # restore clip state_dict to checkpoint
    #     clip_state_dict = self.text_encoder.state_dict()
    #     new_state_dict = OrderedDict()
    #     for k, v in clip_state_dict.items():
    #         new_state_dict['text_encoder.' + k] = v
    #     for k, v in checkpoint['state_dict'].items():
    #         if 'text_encoder' not in k:
    #             new_state_dict[k] = v
    #     checkpoint['state_dict'] = new_state_dict

    # def load_state_dict(self, state_dict, strict=True):
    #     # # load clip state_dict to checkpoint
    #     # clip_state_dict = self.text_encoder.state_dict()
    #     new_state_dict = OrderedDict()
    #     # for k, v in clip_state_dict.items():
    #     #     new_state_dict['text_encoder.' + k] = v
    #     for k, v in state_dict.items():
    #         if 'text_encoder' not in k:
    #             new_state_dict[k] = v

    #     super().load_state_dict(new_state_dict, False)

    def configure_optimizers(self):
        return {"optimizer": self.optimizer}

    def configure_metrics(self):
        """Configure metrics for evaluation.
        
        Creates a single unified MotionMetrics instance that handles all metric types.
        The metrics_dict specifies which metrics to activate/compute.
        """
        # Create a single MotionMetrics instance for all metrics
        self.metrics = MotionMetrics(
            njoints=self.njoints,
            jointstype=self.cfg.DATASET.JOINT_TYPE,
            force_in_meter=True,
            align_root=True,
            top_k=3,
            R_size=getattr(self.cfg.TEST, 'R_SIZE', 96),
            diversity_times= getattr(self.cfg.TEST, 'DIVERSITY_TIMES', 300), #30 if self.debug else getattr(self.cfg.TEST, 'DIVERSITY_TIMES', 300),
            mm_num_times=getattr(self.cfg.TEST, 'MM_NUM_TIMES', 10),
            dist_sync_on_step=self.cfg.METRIC.DIST_SYNC_ON_STEP,
        )
        
        # Activate the metric types specified in metrics_dict
        self.metrics.activate_metrics(self.metrics_dict)
        
        # Store which metric types are activated
        self.active_metrics = set(self.metrics_dict)


    def save_npy(self, outputs):
        cfg = self.cfg
        output_dir = Path(
            os.path.join(
                cfg.FOLDER,
                str(cfg.model.model_type),
                str(cfg.NAME),
                "samples_" + cfg.TIME,
            ))
        if cfg.TEST.SAVE_PREDICTIONS:
            lengths = [i[1] for i in outputs]
            outputs = [i[0] for i in outputs]
            if cfg.TEST.DATASETS[0].lower() in ["humanml3d", "kit"]:
                keyids = self.trainer.datamodule.test_dataset.name_list
                for i in range(len(outputs)):
                    for bid in range(
                            min(cfg.TEST.BATCH_SIZE, outputs[i].shape[0])):
                        keyid = keyids[i * cfg.TEST.BATCH_SIZE + bid]
                        gen_joints = outputs[i][bid].cpu().numpy()
                        if cfg.TEST.REPLICATION_TIMES > 1:
                            name = f"{keyid}_{cfg.TEST.REP_I}"
                        else:
                            name = f"{keyid}.npy"
                        # save predictions results
                        npypath = output_dir / name
                        np.save(npypath, gen_joints)
            elif cfg.TEST.DATASETS[0].lower() in ["humanact12", "uestc"]:
                keyids = range(len(self.trainer.datamodule.test_dataset))
                for i in range(len(outputs)):
                    for bid in range(
                            min(cfg.TEST.BATCH_SIZE, outputs[i].shape[0])):
                        keyid = keyids[i * cfg.TEST.BATCH_SIZE + bid]
                        gen_joints = outputs[i][bid].cpu()
                        gen_joints = gen_joints.permute(2, 0,
                                                        1)[:lengths[i][bid],
                                                           ...].numpy()
                        if cfg.TEST.REPLICATION_TIMES > 1:
                            name = f"{keyid}_{cfg.TEST.REP_I}"
                        else:
                            name = f"{keyid}.npy"
                        # save predictions results
                        npypath = output_dir / name
                        np.save(npypath, gen_joints)
