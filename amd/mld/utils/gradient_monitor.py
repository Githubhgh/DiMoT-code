"""
Gradient monitoring callback for PyTorch Lightning 2.0+
Replaces deprecated track_grad_norm functionality with explicit monitoring.
"""
from pytorch_lightning.callbacks import Callback
from pytorch_lightning.utilities import grad_norm
import torch
import numpy as np


class GradientMonitor(Callback):
    """
    Monitor gradient norms during training with optional statistics tracking.
    
    Features:
    - Global gradient norm logging to wandb/tensorboard
    - Per-layer gradient monitoring for debugging
    - Statistical analysis (mean, std, percentiles)
    - Gradient explosion warnings
    - Automatic clip_val suggestions based on statistics
    """
    
    def __init__(
        self,
        monitor_frequency: int = 50,
        norm_type: float = 2.0,
        explosion_threshold: float = 50.0,
        log_per_layer: bool = False,
        critical_layers: list = None,
        log_statistics: bool = False,
    ):
        """
        Args:
            monitor_frequency: Log gradient norms every N steps
            norm_type: Norm type (2 for L2 norm)
            explosion_threshold: Threshold for explosion warnings
            log_per_layer: Whether to log individual layer gradients
            critical_layers: List of layer name patterns to monitor (e.g., ['encoder', 'decoder'])
            log_statistics: Whether to compute and log gradient statistics
        """
        super().__init__()
        self.monitor_frequency = monitor_frequency
        self.norm_type = norm_type
        self.explosion_threshold = explosion_threshold
        self.log_per_layer = log_per_layer
        self.critical_layers = critical_layers or []
        self.log_statistics = log_statistics
        self.gradient_history = []
        
        # Debug: confirm callback initialization
        print(f"✓ GradientMonitor initialized with monitor_frequency={monitor_frequency}")
        
    def on_before_optimizer_step(self, trainer, pl_module, optimizer, opt_idx=0):
        """
        Hook called after backward() but before optimizer.step().
        This is the optimal time for gradient monitoring.
        """
        # Debug: verify hook is being called
        if trainer.global_step == 0:
            print(f"✓ GradientMonitor hook activated at step {trainer.global_step}")
        
        if trainer.global_step % self.monitor_frequency != 0:
            return
            
        # Compute global gradient norm
        norms = grad_norm(pl_module, norm_type=self.norm_type)
        total_norm_key = f"grad_{self.norm_type}_norm_total"
        total_norm = norms.get(total_norm_key, 0.0)
        
        # Handle inf/nan cases (common in mixed precision training)
        if torch.isfinite(torch.tensor(total_norm)):
            # Log to wandb/tensorboard
            pl_module.log("grad_norm/total", total_norm, 
                         on_step=True, on_epoch=False, prog_bar=True)
            
            # Gradient explosion detection
            if total_norm > self.explosion_threshold:
                print(f"\n⚠️  Gradient explosion detected at step {trainer.global_step}!")
                print(f"   Total norm: {total_norm:.2f} (threshold: {self.explosion_threshold})")
                print(f"   Current clip_val: {trainer.gradient_clip_val}\n")
                
            # Statistics tracking
            if self.log_statistics:
                self._update_statistics(pl_module, total_norm)
                
            # Per-layer monitoring for debugging
            if self.log_per_layer:
                self._log_critical_layers(pl_module)
        else:
            print(f"\n⚠️  Invalid gradient norm detected at step {trainer.global_step}: {total_norm}")
            print(f"   This may indicate numerical instability or NaN in loss.\n")
    
    def _update_statistics(self, pl_module, total_norm):
        """Compute and log gradient statistics over a sliding window."""
        self.gradient_history.append(total_norm)
        
        # Compute statistics every 100 samples
        if len(self.gradient_history) >= 100:
            stats = {
                'mean': np.mean(self.gradient_history),
                'std': np.std(self.gradient_history),
                'min': np.min(self.gradient_history),
                'max': np.max(self.gradient_history),
                'p95': np.percentile(self.gradient_history, 95),
                'p99': np.percentile(self.gradient_history, 99),
            }
            
            # Log statistics to wandb
            for key, val in stats.items():
                pl_module.log(f"grad_stats/{key}", val, 
                             on_step=True, on_epoch=False)
            
            # Suggest clip_val based on 3-sigma rule (mean + 3*std)
            suggested_clip = stats['mean'] + 3 * stats['std']
            pl_module.log("grad_stats/suggested_clip_val", suggested_clip, 
                         on_step=True, on_epoch=False)
            
            # Reset history for next window
            self.gradient_history = []
    
    def _log_critical_layers(self, pl_module):
        """Monitor gradient norms of critical layers for debugging."""
        for name, param in pl_module.named_parameters():
            if param.grad is not None:
                # Check if layer matches any critical pattern
                if any(pattern in name for pattern in self.critical_layers):
                    grad_norm_val = param.grad.norm().item()
                    
                    if torch.isfinite(torch.tensor(grad_norm_val)):
                        # Simplify layer name for cleaner logging
                        clean_name = name.replace('.weight', '').replace('.bias', '')
                        # Limit depth for readability
                        clean_name = '.'.join(clean_name.split('.')[:4])
                        
                        pl_module.log(f"grad_norm/layer/{clean_name}", 
                                     grad_norm_val, on_step=True, on_epoch=False)
