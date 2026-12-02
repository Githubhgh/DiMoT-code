import os
import sys
import glob
import torch
import numpy as np
from collections import defaultdict
import subprocess
import wandb
import shutil
import traceback
import threading
import concurrent.futures
import atexit
import random

# --- imageio 和 Pillow 依赖 ---
import imageio.v2 as imageio
from PIL import Image
from moviepy.editor import VideoFileClip, clips_array, vfx
from mld.utils.vis_id import sample_ids_mid as SAMPID
from mld.utils.vis_id import sample_ids_long as SAMPID_LONG
# --- 全局变量 ---
_visualizer_instance = None

# --- [重要配置] 定义需要一同快照的依赖目录 ---
# 这个列表现在只在理论上存在，因为我们不再复制依赖项，但保留它以备将来可能需要
DEPENDENCY_MODULES_TO_SNAPSHOT = ["visualize", "mld"]


def _find_indices_in_batch(id_list, batch_names):
    """在批次中根据ID列表查找索引"""
    name_to_idx = {name: i for i, name in enumerate(batch_names)}
    indices = [name_to_idx[str(id)] for id in id_list if str(id) in name_to_idx]
    return indices


class EvaluationVisualizer:
    def __init__(self, sample_ids: list, plot_dir: str):
        self.plot_dir = os.path.abspath(plot_dir)
        
        # 获取并验证 vis 模式
        self.vis_mode = os.environ.get('vis', 'skele')
        if self.vis_mode not in ['skele', 'smpl']:
            raise ValueError(f"Invalid vis mode: {self.vis_mode}. Must be 'skele' or 'smpl'")

        # 1. 强制任务串行执行 (max_workers=1)
        self.render_executor = concurrent.futures.ThreadPoolExecutor(
            max_workers=1, thread_name_prefix="RenderThread"
        )

        # 2. 状态管理
        self.original_list = sample_ids
        self.original_list_set = set(str(x) for x in sample_ids)
        
        # 新增：随机样本管理 - 静态选取机制 (修改为从SAMPID/SAMPID_LONG选取)
        self.random_samples_short = []
        self.random_samples_long = []
        self.refresh_random_samples()

        self.random_samples_finalized = True  # 标记为已完成，禁用动态收集
        
        # 保留变量定义以防其他方法引用出错
        self.random_sample_candidates_short = []
        self.random_sample_candidates_long = []
        self.candidate_collection_batch_count = 0
        self.max_candidate_batches = 0
        
        self.epoch_render_futures = {}
        self.last_epoch_eval_started = 0
        self.seen_ids_in_current_eval = set()
        self.seen_random_samples_in_current_eval = set()  # 新增：追踪随机样本
        self.future_to_job_info = {}  # 用于实时状态追踪
        self.last_flag3_render_epoch = -1
        self.last_flag4_render_epoch = -1
        
        print(f"[Visualizer] Initialized with vis_mode='{self.vis_mode}'")
        print(f"[Visualizer] Using smart, group-based rendering trigger.")
        print(f"[Visualizer] Fixed samples: {len(self.original_list)}")
        print(f"[Visualizer] Random samples selected statically: {len(self.random_samples_short)} short (from SAMPID) + {len(self.random_samples_long)} long (from SAMPID_LONG)")
        print(
            "[Visualizer] Executor configured for SERIALIZED rendering (max_workers=1)."
        )

    def refresh_random_samples(self):
        """重新随机选取样本"""
        # 1. 从 SAMPID 中选取 3 个不在固定列表中的样本 (作为 short/mid)
        available_short = [str(x) for x in SAMPID if str(x) not in self.original_list_set]
        if len(available_short) > 0:
            self.random_samples_short = random.sample(available_short, min(3, len(available_short)))
        else:
            self.random_samples_short = []

        # 2. 从 SAMPID_LONG 中选取 7 个不在固定列表中的样本 (作为 long)
        available_long = [str(x) for x in SAMPID_LONG if str(x) not in self.original_list_set]
        if len(available_long) > 0:
            self.random_samples_long = random.sample(available_long, min(7, len(available_long)))
        else:
            self.random_samples_long = []
            
        print(f"[Visualizer] Refreshed random samples: {len(self.random_samples_short)} short + {len(self.random_samples_long)} long")
        print(f"  - Short samples: {self.random_samples_short}")
        print(f"  - Long samples: {self.random_samples_long}")

    def _combine_and_log_video(self, epoch_num: int, motion_id: str, plot_dir: str, is_random_sample: bool = False, sample_type: str = None, sample_index: int = None):
        """【修改后】: 使用 sample_type 和 sample_index 来命名随机样本。"""
        epoch_plot_dir = plot_dir
        vis_mode = os.environ.get('vis', 'skele')
        
        print(f"[W&B Uploader] Checking files for motion_id {motion_id} in epoch {epoch_num} (vis_mode={vis_mode}, random={is_random_sample})...")
        
        file_map = {
            "skeleton": os.path.join(epoch_plot_dir, f"{motion_id}_skeleton.mp4"),
            "front": os.path.join(epoch_plot_dir, f"{motion_id}_front_0.mp4"),
            "side": os.path.join(epoch_plot_dir, f"{motion_id}_side_0.mp4"),
        }

        # 【skele模式】: 只处理skeleton视频
        if vis_mode == 'skele':
            if os.path.exists(file_map["skeleton"]):
                print(f"  - Found skeleton video for {motion_id}.")
                try:
                    # 根据样本类型选择不同的wandb路径
                    if is_random_sample and sample_type and sample_index is not None:
                        series_name = f"skeleton_random/length_{sample_type}_{sample_index + 1}"
                    else:
                        series_name = f"skeleton/{motion_id}"
                    
                    wandb.log({series_name: wandb.Video(file_map["skeleton"], format="mp4", fps=30)})
                    print(f"  - Successfully logged skeleton-only video to wandb (series: {series_name}).")
                except Exception as e:
                    print(f"  - ERROR during skeleton-only video handling for {motion_id}: {e}")
                    traceback.print_exc()
            else:
                print(f"  - Skeleton video for {motion_id} not found. Skipping.")
            return

        # 【smpl模式】: 处理三个视频的合并
        if not all(os.path.exists(p) for p in file_map.values()):
            print(f"  - Files for {motion_id} are not ready yet. Skipping combine.")
            return
        
        combined_video_path = os.path.join(epoch_plot_dir, f"{motion_id}_combined.mp4")
        if os.path.exists(combined_video_path):
            return

        clip1, clip2, clip3, final_clip = None, None, None, None
        try:
            print(f"  - Combining video for {motion_id} using moviepy...")
            clip1, clip2, clip3 = VideoFileClip(file_map["skeleton"]), VideoFileClip(file_map["front"]), VideoFileClip(file_map["side"])
            target_height = clip2.h
            clips_to_combine = [c.fx(vfx.resize, height=target_height) for c in [clip1, clip2, clip3]]
            final_clip = clips_array([clips_to_combine])
            final_clip.write_videofile(combined_video_path, codec="libx264", logger=None, ffmpeg_params=["-pix_fmt", "yuv420p"])
            print(f"  - Video combination complete for {motion_id}.")

            # 根据样本类型选择路径
            if is_random_sample and sample_type and sample_index is not None:
                series_name = f"visualization_random/combined/length_{sample_type}_{sample_index + 1}"
            else:
                series_name = f"visualization/combined/{motion_id}"
            
            wandb.log({series_name: wandb.Video(combined_video_path, format="mp4", fps=clip1.fps)})
            print(f"  - Successfully logged to wandb (series: {series_name}).")

            print(f"  - Cleaning up intermediate files for {motion_id}...")
            for source_video_path in file_map.values():
                try:
                    if os.path.exists(source_video_path): os.remove(source_video_path)
                except OSError as e:
                    print(f"  - Warning: Could not delete intermediate file {source_video_path}: {e}")
        except Exception as e:
            print(f"  - ERROR during moviepy combine/upload for {motion_id}: {e}")
            traceback.print_exc()
        finally:
            print("  - Cleaning up moviepy resources.")
            if clip1: clip1.close()
            if clip2: clip2.close()
            if clip3: clip3.close()
            if final_clip: final_clip.close()

    def _execute_render_job(self, npz_path: str, epoch_num_str: str, motion_id: str, final_video_dir: str,
                           is_random_sample: bool = False, sample_type: str = None, sample_index: int = None):
        """【修改后】: 传递 sample_type 和 sample_index。"""
        thread_name, job_name = threading.current_thread().name, os.path.basename(npz_path)
        print(f"[{thread_name}] Job started for: {job_name}")

        vis_mode = os.environ.get('vis', 'skele')
        worker_script_path = os.environ.get('MLD_RENDER_WORKER', '')  # release: rendering is optional
        if not worker_script_path or not os.path.isfile(worker_script_path):
            print(f"[{thread_name}] Render skipped (set MLD_RENDER_WORKER to a render script): {job_name}")
            return
        abs_npz_path = os.path.abspath(npz_path)
        worker_script_path = os.environ.get('MLD_RENDER_WORKER', worker_script_path)
        command = [os.environ.get('MLD_RENDER_PYTHON', sys.executable), worker_script_path,
                   '--input_npz', abs_npz_path]
        if os.environ.get('MLD_RENDER_WORKER'):
            command.extend(['--use-final-video-dir', '--render-mode', vis_mode])

        try:
            print(f"[{thread_name}] Executing command with vis_mode={vis_mode}: {command}")
            subprocess.run(command, check=True, text=True, encoding="utf-8")
            print(f"[{thread_name}] Subprocess finished successfully for {job_name}.")
            self._combine_and_log_video(int(epoch_num_str), motion_id, final_video_dir, 
                                       is_random_sample=is_random_sample, sample_type=sample_type, sample_index=sample_index)
        except Exception as e:
            print(f"[{thread_name}] ERROR: {e}")
            traceback.print_exc()

    def start_async_rendering_for_epoch(self, epoch_num: int):
        """提交渲染任务，为随机样本添加索引信息。"""
        if epoch_num <= 0:
            return
        print(
            f"\n[Dispatcher] All target IDs for epoch {epoch_num} found. Preparing to SERIALLY render all jobs."
        )
        epoch_plot_dir = os.path.join(self.plot_dir, f"case_study/sample_{epoch_num}")
        jobs_dir = os.path.join(epoch_plot_dir, "render_jobs")
        if not os.path.isdir(jobs_dir):
            print(
                f"  - No job directory found for epoch {epoch_num}. Nothing to start."
            )
            return
        job_files = sorted(glob.glob(os.path.join(jobs_dir, "*.npz")))
        if not job_files:
            print(f"  - No jobs found for epoch {epoch_num}. Nothing to start.")
            return

        abs_epoch_plot_dir = os.path.abspath(epoch_plot_dir)
        futures = []
        
        # 创建随机样本到索引的映射
        random_sample_info = {}
        for idx, name in enumerate(self.random_samples_short):
            random_sample_info[name] = ('short', idx)
        for idx, name in enumerate(self.random_samples_long):
            random_sample_info[name] = ('long', idx)
        
        for job_path in job_files:
            job_name = os.path.basename(job_path)
            epoch_num_str, motion_id = job_name.split("_", 1)
            motion_id = motion_id.replace(".npz", "")
            
            # 检查是否为随机样本并获取类型和索引
            is_random = motion_id in random_sample_info
            sample_type, sample_index = random_sample_info.get(motion_id, (None, None))

            future = self.render_executor.submit(
                self._execute_render_job, job_path, epoch_num_str, motion_id, abs_epoch_plot_dir,
                is_random_sample=is_random, sample_type=sample_type, sample_index=sample_index
            )
            self.future_to_job_info[future] = job_name
            futures.append(future)

        self.epoch_render_futures[epoch_num] = futures
        print(f"--- All {len(futures)} rendering jobs for epoch {epoch_num} have been submitted to the serial queue. ---")

    def wait_for_epoch_completion(self, epoch_num: int):
        """等待时提供实时进度汇报。"""
        if epoch_num <= 0:
            return
        if epoch_num in self.epoch_render_futures:
            print("\n" + "=" * 80)
            print(
                f"WAITING for epoch {epoch_num} rendering tasks to complete before proceeding..."
            )

            not_done_futures = self.epoch_render_futures[epoch_num]
            total_tasks = len(not_done_futures)

            while not_done_futures:
                done_futures, not_done_futures = concurrent.futures.wait(
                    not_done_futures, timeout=30.0
                )

                if not_done_futures:
                    tasks_in_progress = len(not_done_futures)
                    tasks_done = total_tasks - tasks_in_progress
                    print(
                        f"  [Status Update] {tasks_done}/{total_tasks} tasks complete. Still in progress ({tasks_in_progress} tasks):"
                    )
                    for i, future in enumerate(list(not_done_futures)[:5]):
                        job_name = self.future_to_job_info.get(future, "Unknown Job")
                        print(f"    - {job_name}")
                    if tasks_in_progress > 5:
                        print(f"    - ... and {tasks_in_progress - 5} more.")

            print(f"...Epoch {epoch_num} rendering is complete. Main thread continues.")

            for future in self.epoch_render_futures.get(epoch_num, []):
                self.future_to_job_info.pop(future, None)

            print("=" * 80 + "\n")

    def save_data_for_batch_and_get_ids(self, current_epoch: int, batch: dict, joints_rst: torch.Tensor, joints_ref: torch.Tensor, render_predictions: bool = False) -> tuple:
        """返回 (固定样本的saved_ids, 随机样本的saved_ids)"""
        # 动态收集随机样本候选（从前N个batch）
        
        epoch_plot_dir = os.path.join(self.plot_dir, f"case_study/sample_{current_epoch}")
        jobs_dir = os.path.join(epoch_plot_dir, "render_jobs")
        os.makedirs(jobs_dir, exist_ok=True)
        
        saved_ids_fixed, saved_ids_random = set(), set()
        all_random_samples = set(self.random_samples_short + self.random_samples_long)
        
        for idx, name in enumerate(batch["name"]):
            name_str = str(name)
            is_fixed_sample = name_str in self.original_list_set
            is_random_sample = name_str in all_random_samples
            
            if not (is_fixed_sample or is_random_sample):
                continue
            
            motion_id, title, length = name_str, batch["text"][idx], batch["length"][idx]
            joints_to_render = joints_rst if render_predictions or current_epoch > 30 else joints_ref
            joints1, joints2 = joints_to_render[idx, :, :22, :].cpu().numpy(), joints_to_render[idx, :, 22:, :].cpu().numpy()
            data_save_path = os.path.join(jobs_dir, f"{current_epoch}_{motion_id}.npz")
            
            np.savez_compressed(data_save_path, joints1=joints1, joints2=joints2, title=title, 
                              final_video_dir=os.path.abspath(epoch_plot_dir), length=length)
            
            if render_predictions:
                # Explicitly labeled GT companion; renderer consumes prediction NPZ only.
                gt_dir = os.path.join(epoch_plot_dir, "ground_truth")
                os.makedirs(gt_dir, exist_ok=True)
                np.savez_compressed(os.path.join(gt_dir, f"{motion_id}_GT.npz"),
                                    joints=joints_ref[idx].cpu().numpy(), title=title,
                                    length=length, kind="ground_truth")
            if is_fixed_sample: saved_ids_fixed.add(motion_id)
            if is_random_sample: saved_ids_random.add(motion_id)
        
        return saved_ids_fixed, saved_ids_random

    def shutdown(self):
        # 内部逻辑不变
        print("\n[Visualizer] Shutdown sequence started by atexit.")
        self.wait_for_epoch_completion(self.last_epoch_eval_started)
        print("[Visualizer] Shutting down render thread pool...")
        self.render_executor.shutdown(wait=True)
        print("[Visualizer] Thread pool shut down. Program finished.")


def run_visualization_hook(
    batch: dict, joints_rst: torch.Tensor, joints_ref: torch.Tensor, **kwargs
):
    """可视化钩子函数，在评估时被调用"""
    if os.environ.get("ALPHA_V2_BOUNDED_VIS") == "1":
        # B2b: no global W&B call, subprocess or asynchronous legacy render queue.
        from bounded_visuals import export_prediction
        return export_prediction(batch, joints_rst, joints_ref)
    global _visualizer_instance
    if _visualizer_instance is None:
        print("[HOOK CHECK] Initializing Visualizer...")
        sample_ids = SAMPID
        if "debug" in os.environ.get("MLD", ""):
            sample_ids = sample_ids[9:10]  # 限制为1个ID以便调试
        else:
            sample_ids = sample_ids[30:55]  # 修改为25个固定样本
            sample_ids += ["3425", "3377", "2504", "4999", "2064"] # tough sample from last month
        plot_dir = os.environ.get("mld_plot_dir", "./save/plots")
        _visualizer_instance = EvaluationVisualizer(
            sample_ids=sample_ids, plot_dir=plot_dir
        )
        atexit.register(_visualizer_instance.shutdown)
        print(
            "[HOOK CHECK] Visualizer shutdown function has been automatically registered."
        )

    current_epoch = int(os.environ.get("mld_current_epoch", -1))
    fid = float(os.environ.get("mld_fid", "999"))
    viz = _visualizer_instance
    if not flag_for_render(current_epoch, fid, viz):
        return

    if current_epoch > viz.last_epoch_eval_started:
        viz.wait_for_epoch_completion(viz.last_epoch_eval_started)
        viz.last_epoch_eval_started = current_epoch
        viz.seen_ids_in_current_eval.clear()
        viz.seen_random_samples_in_current_eval.clear()
        
        # 每个新的评估周期重新选取随机样本
        viz.refresh_random_samples()
        
        print(f"\n--- New Eval Phase for Epoch {current_epoch} Started ---")

    saved_ids_fixed, saved_ids_random = viz.save_data_for_batch_and_get_ids(
        current_epoch=current_epoch,
        batch=batch,
        joints_rst=joints_rst,
        joints_ref=joints_ref,
        render_predictions=kwargs.get("render_predictions", False),
    )
    
    # 更新固定样本统计
    if saved_ids_fixed:
        newly_seen_count = len(saved_ids_fixed - viz.seen_ids_in_current_eval)
        viz.seen_ids_in_current_eval.update(saved_ids_fixed)
        if newly_seen_count > 0:
            print(
                f"  [Visualizer] Found {newly_seen_count} new FIXED ID(s). Total: {len(viz.seen_ids_in_current_eval)}/{len(viz.original_list_set)}"
            )
    
    # 更新随机样本统计
    if saved_ids_random:
        newly_seen_random = len(saved_ids_random - viz.seen_random_samples_in_current_eval)
        viz.seen_random_samples_in_current_eval.update(saved_ids_random)
        if newly_seen_random > 0:
            total_random_expected = len(viz.random_samples_short) + len(viz.random_samples_long)
            print(
                f"  [Visualizer] Found {newly_seen_random} new RANDOM ID(s). Total: {len(viz.seen_random_samples_in_current_eval)}/{total_random_expected}"
            )

    rendering_not_started = current_epoch not in viz.epoch_render_futures
    all_fixed_found = viz.original_list_set.issubset(viz.seen_ids_in_current_eval)
    
    # 检查所有随机样本是否都找到了
    all_random_samples = set(viz.random_samples_short + viz.random_samples_long)
    all_random_found = all_random_samples.issubset(viz.seen_random_samples_in_current_eval)

    if rendering_not_started and all_fixed_found and all_random_found:
        print(f"  [Visualizer] All samples found (25 fixed + 10 random). Starting rendering...")
        viz.start_async_rendering_for_epoch(current_epoch)


def flag_for_render(epoch, fid, visualizer):
    """
    根据 epoch 和 fid 决定是否渲染。
    - flag2: 无状态，根据训练阶段动态调整。
    - flag3: 有状态，每200-epoch窗口内触发一次。
    - flag_debug: debug 模式下始终触发。
    """
    # 1. 首先处理无状态的 flag2 和 debug
    threshold_fid = 5 if 'diffusion' in os.environ.get('stage','') else 0 # Adjust threshold based on stage, vae never triggers, diffusion triggers when fid<5
    flag2 = fid < threshold_fid 
    flag_debug = "debug" in os.environ.get("MLD", "")
    if flag2 or flag_debug:
        return True

    if visualizer.last_flag3_render_epoch == epoch:
        return True

    # 2. 处理有状态的 flag3 (200-epoch 窗口)
    is_flag3_case = True
    if is_flag3_case:
        current_window = epoch // 200
        last_window = visualizer.last_flag3_render_epoch // 200
        if current_window > last_window:
            print(
                f"[Visualizer] Triggering render for flag3 (fid={fid}) in epoch {epoch}. New 200-epoch window."
            )
            visualizer.last_flag3_render_epoch = epoch
            return True
    
    return False
