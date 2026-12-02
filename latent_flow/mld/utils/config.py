import importlib
from argparse import ArgumentParser
from omegaconf import OmegaConf
import os
import inspect


def get_obj_from_str(string, reload=False):
    module, cls = string.rsplit(".", 1)
    if reload:
        module_imp = importlib.import_module(module)
        importlib.reload(module_imp)
    return getattr(importlib.import_module(module, package=None), cls)


def instantiate_from_config(config):
    if not "target" in config:
        if config == '__is_first_stage__':
            return None
        elif config == "__is_unconditional__":
            return None
        raise KeyError("Expected key `target` to instantiate.")
    source_file = inspect.getfile(get_obj_from_str(config["target"]))
    print(f"目标对象定义在: {source_file}")
    return get_obj_from_str(config["target"])(**config.get("params", dict()))


def parse_args(phase="train"):
    parser = ArgumentParser()

    group = parser.add_argument_group("Training options")
    if phase in ["train", "test", "demo"]:
        group.add_argument(
            "--debug_ILD",
            type=str,
            required=False,
            default='',
            help="debug mode for ILD, options: 'debug' or None"
        )
        group.add_argument(
            "--cfg",
            type=str,
            required=False,
            default="./configs/train_vae.yaml",
            help="config file (train_vae.yaml or train_diffusion.yaml)",
        )
        group.add_argument("--batch_size",
                           type=int,
                           required=False,
                           help="training batch size")
        group.add_argument("--device",
                           type=int,
                           nargs="+",
                           required=False,
                           help="training device")
        group.add_argument("--nodebug",
                           action="store_true",
                           required=False,
                           help="debug or not")
        group.add_argument("--dir",
                           type=str,
                           required=False,
                           help="evaluate existing npys")
        group.add_argument(
            "--align_preset",
            type=str,
            required=False,
            default=None,
            help="VAE alignment loss preset: original, mmd_only, contrastive_only, energy_only, mmd_contrastive, triple_full, aggressive, gentle, mmd_focused, contrastive_focused"
        )

    if phase == "demo":
        # group.add_argument("--motion_transfer", action='store_true', help="Motion Distribution Transfer")
        group.add_argument("--render",
                           action="store_true",
                           help="Render visulizaed figures")
        group.add_argument("--render_mode", type=str, help="video or sequence")
        group.add_argument(
            "--frame_rate",
            type=float,
            default=12.5,
            help="the frame rate for the input/output motion",
        )
        group.add_argument(
            "--replication",
            type=int,
            default=1,
            help="the frame rate for the input/output motion",
        )
        group.add_argument(
            "--example",
            type=str,
            required=False,
            help="input text and lengths with txt format",
        )
        group.add_argument(
            "--task",
            type=str,
            required=False,
            help="random_sampling, reconstrucion or text_motion",
        )
        group.add_argument(
            "--out_dir",
            type=str,
            required=False,
            help="output dir",
        )
        group.add_argument(
            "--allinone",
            action="store_true",
            required=False,
            help="output seperate or combined npy file",
        )

    if phase == "render":
        group.add_argument(
            "--cfg",
            type=str,
            required=False,
            default="./configs/base_config.yaml",
            help="config file",
        )
        # group.add_argument("--motion_transfer", action='store_true', help="Motion Distribution Transfer")
        group.add_argument("--npy",
                           type=str,
                           required=False,
                           default=None,
                           help="npy motion files")
        group.add_argument("--dir",
                           type=str,
                           required=False,
                           default=None,
                           help="npy motion folder")
        group.add_argument(
            "--mode",
            type=str,
            required=False,
            default="sequence",
            help="render target: video, sequence, frame",
        )
        group.add_argument(
            "--joint_type",
            type=str,
            required=False,
            default=None,
            help="mmm or vertices for skeleton",
        )

    # remove None params, and create a dictionnary
    params = parser.parse_args()
    # params = {key: val for key, val in vars(opt).items() if val is not None}
    

    # update config from files - NEW SIMPLIFIED STRUCTURE
    cfg_base = OmegaConf.load('./configs/base_config.yaml')
    cfg_exp = OmegaConf.load(params.cfg)

    # Load PRETRAINED_VAE_CONFIG if it exists
    if cfg_exp.get("TRAIN", None) and cfg_exp.TRAIN.get("PRETRAINED_VAE_CONFIG", None):
        vae_config_path = cfg_exp.TRAIN.PRETRAINED_VAE_CONFIG
        if isinstance(vae_config_path, str) and os.path.exists(vae_config_path):
            print(f"Loading PRETRAINED_VAE_CONFIG from {vae_config_path}")
            vae_cfg = OmegaConf.load(vae_config_path)
            # We assume the structure is model.motion_vae.params
            if vae_cfg.get("model", None) and vae_cfg.model.get("motion_vae", None) and vae_cfg.model.motion_vae.get("params", None):
                # Resolve and convert to dict to freeze values
                vae_params = OmegaConf.to_container(vae_cfg.model.motion_vae.params, resolve=True)
                cfg_exp.TRAIN.PRETRAINED_VAE_CONFIG = vae_params
            else:
                print(f"Warning: model.motion_vae.params not found in {vae_config_path}")

    cfg = OmegaConf.merge(cfg_base, cfg_exp)
    cfg.debug_ILD = params.debug_ILD
    
    # Apply alignment preset if specified
    if phase in ["train", "test"] and params.align_preset:
        preset_path = './configs/alignment_presets.yaml'
        if os.path.exists(preset_path):
            presets = OmegaConf.load(preset_path)
            if params.align_preset in presets:
                print(f"Applying alignment preset: {params.align_preset}")
                preset_config = presets[params.align_preset]
                # Override VAE_ALIGN config
                if not hasattr(cfg.LOSS, 'VAE_ALIGN'):
                    cfg.LOSS.VAE_ALIGN = OmegaConf.create({})
                cfg.LOSS.VAE_ALIGN = OmegaConf.merge(cfg.LOSS.VAE_ALIGN, preset_config)
            else:
                available = ', '.join(presets.keys())
                raise ValueError(f"Unknown preset '{params.align_preset}'. Available: {available}")
        else:
            raise FileNotFoundError(f"Preset file not found: {preset_path}")

    if phase in ["train", "test"]:
        cfg.TRAIN.BATCH_SIZE = (params.batch_size
                                if params.batch_size else cfg.TRAIN.BATCH_SIZE)
        cfg.DEVICE = params.device if params.device else cfg.DEVICE
        cfg.DEBUG = not params.nodebug if params.nodebug is not None else cfg.DEBUG

        # no debug in test
        cfg.DEBUG = False if phase == "test" else cfg.DEBUG
        if phase == "test":
            cfg.DEBUG = False
            cfg.DEVICE = [0]
            print("Force no debugging and one gpu when testing")
        cfg.TEST.TEST_DIR = params.dir if params.dir else cfg.TEST.TEST_DIR

    if phase == "demo":
        # cfg.DEMO.MOTION_TRANSFER = params.motion_transfer
        cfg.DEMO.RENDER = params.render
        cfg.DEMO.FRAME_RATE = params.frame_rate
        cfg.DEMO.EXAMPLE = params.example
        cfg.DEMO.TASK = params.task
        cfg.TEST.FOLDER = params.out_dir if params.dir else cfg.TEST.FOLDER
        cfg.DEMO.REPLICATION = params.replication
        cfg.DEMO.OUTALL = params.allinone

    if phase == "render":
        if params.npy:
            cfg.RENDER.NPY = params.npy
            cfg.RENDER.INPUT_MODE = "npy"
        if params.dir:
            cfg.RENDER.DIR = params.dir
            cfg.RENDER.INPUT_MODE = "dir"
        cfg.RENDER.JOINT_TYPE = params.joint_type
        cfg.RENDER.MODE = params.mode

    # debug mode
    if cfg.DEBUG:
        cfg.NAME = "debug--" + cfg.NAME
        cfg.LOGGER.WANDB.OFFLINE = True
        cfg.LOGGER.VAL_EVERY_STEPS = 1

    return cfg
