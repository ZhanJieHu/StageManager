"""
Training Stage Manager for PyTorch.

Manages multi-stage training with different modalities, loss functions,
loss coefficients, and behaviors (print/save) per stage.
"""
from typing import List, Dict, Union
import torch


class TestManager:
    """Manages test-stage configuration."""

    def __init__(self, test_config):
        self.test_config = test_config

    def get_enable_print(self):
        return self.test_config.get('enable_print', False)

    def get_save_dir(self):
        return self.test_config.get('save_dir', '')

    def get_v_weight(self):
        return self.test_config.get('v_weight', 1.0)

    def get_f_weight(self):
        return self.test_config.get('f_weight', 1.0)


class StageManager:
    """
    Stage-based training manager.

    Each training stage can have:
    - A different set of active modalities and loss functions
    - Different loss coefficients (weights)
    - Different print/save behavior

    Usage:
        stage_manager.initialize_loss_collection(epoch)
        # ... forward pass submits losses via accept_loss() ...
        total_loss = stage_manager.compute_total_loss(epoch)
        total_loss.backward()
        stage_manager.update_meters(meters, epoch)
    """

    ALLOWED_MODALS = {
        'e': ['video_queries_loss', 'frame_queries_loss'],
        'v': ['iou_bce', 'ContrastiveLoss'],
        'f': ['iou_bce', 'ContrastiveLoss'],
        'vf': ['clip_align', 'Lclip_align'],
        'Lv': ['iou_bce', 'ContrastiveLoss'],
        'Lf': ['iou_bce', 'ContrastiveLoss'],
    }

    def __init__(self, training_stages, test_stage):
        training_stages = self._convert_epochs_to_range(training_stages)

        self.stages_meta = training_stages
        self.testManager = TestManager(test_stage)
        self.stages = []

        # Loss collection state
        self.current_epoch = None
        self.collected_losses = {}
        self.expected_losses = {}
        self.all_losses_collected = False

        for stage_idx, stage in enumerate(training_stages):
            epoch_range = stage['epoch_range']
            enabled_modals = stage.get('enabled_modals', [])

            self._validate_modals(enabled_modals, stage_idx)
            loss_coefficients = self._extract_loss_coefficients(enabled_modals)

            self.stages.append({
                'start_epoch': epoch_range['start_epoch'],
                'end_epoch': epoch_range['end_epoch'],
                'enable_print': stage.get('enable_print', False),
                'enable_save': stage.get('enable_save', True),
                'save_dir': stage.get('save_dir', ''),
                'enabled_modals': enabled_modals,
                'loss_coefficients': loss_coefficients,
            })

    # ----- Stage lifecycle -----

    def _convert_epochs_to_range(self, training_stages):
        cumulative_epochs = 0
        filtered_stages = []

        for stage_idx, stage in enumerate(training_stages):
            if 'NumberOfEpochs' not in stage:
                raise KeyError(
                    f"Stage {stage_idx} ('{stage.get('stage_name', 'unnamed')}') "
                    f"is missing required field 'NumberOfEpochs'"
                )
            num_epochs = stage['NumberOfEpochs']
            if num_epochs == 0:
                continue

            start_epoch = cumulative_epochs + 1
            end_epoch = cumulative_epochs + num_epochs
            cumulative_epochs = end_epoch

            stage['epoch_range'] = {
                'start_epoch': start_epoch,
                'end_epoch': end_epoch,
            }
            filtered_stages.append(stage)

        return filtered_stages

    def _validate_modals(self, enabled_modals, stage_idx):
        for modal_dict in enabled_modals:
            for modal_name, loss_config in modal_dict.items():
                if modal_name not in self.ALLOWED_MODALS:
                    raise ValueError(
                        f"Stage {stage_idx}: Invalid modal '{modal_name}'. "
                        f"Allowed: {list(self.ALLOWED_MODALS.keys())}"
                    )
                if isinstance(loss_config, list):
                    loss_list = loss_config
                elif isinstance(loss_config, dict):
                    loss_list = list(loss_config.keys())
                else:
                    raise ValueError(f"Stage {stage_idx}: Invalid loss_config type for '{modal_name}'")

                allowed = self.ALLOWED_MODALS[modal_name]
                for loss_name in loss_list:
                    if loss_name not in allowed:
                        raise ValueError(
                            f"Stage {stage_idx}: Invalid loss '{loss_name}' for '{modal_name}'. "
                            f"Allowed: {allowed}"
                        )

    def _extract_loss_coefficients(self, enabled_modals):
        coefficients = {}
        for modal_dict in enabled_modals:
            for modal_name, loss_config in modal_dict.items():
                coefficients[modal_name] = {}
                if isinstance(loss_config, list):
                    for loss_name in loss_config:
                        coefficients[modal_name][loss_name] = 1.0
                elif isinstance(loss_config, dict):
                    for loss_name, coef in loss_config.items():
                        coefficients[modal_name][loss_name] = float(coef)
        return coefficients

    # ----- Query methods -----

    def epoch2StageIdx(self, epoch):
        for idx, stage in enumerate(self.stages):
            if stage['start_epoch'] <= epoch <= stage['end_epoch']:
                return idx
        return -1

    def is_stage_start(self, epoch):
        for stage in self.stages:
            if epoch == stage['start_epoch']:
                return True
        return False

    def should_print(self, epoch):
        stage_idx = self.epoch2StageIdx(epoch)
        if stage_idx == -1:
            return False
        return self.stages[stage_idx]['enable_print']

    def should_save(self, epoch):
        stage_idx = self.epoch2StageIdx(epoch)
        if stage_idx == -1:
            return False
        return self.stages[stage_idx]['enable_save']

    def get_save_dir(self, epoch=-1):
        if epoch == -1:
            return self.testManager.get_save_dir()
        stage_idx = self.epoch2StageIdx(epoch)
        if stage_idx == -1:
            return ''
        return self.stages[stage_idx]['save_dir']

    def is_modal_enabled(self, epoch, modal_name):
        stage_idx = self.epoch2StageIdx(epoch)
        if stage_idx == -1:
            return False
        for modal_dict in self.stages[stage_idx]['enabled_modals']:
            if modal_name in modal_dict:
                return True
        return False

    def get_modal_losses(self, epoch, modal_name):
        stage_idx = self.epoch2StageIdx(epoch)
        if stage_idx == -1:
            return []
        for modal_dict in self.stages[stage_idx]['enabled_modals']:
            if modal_name in modal_dict:
                loss_config = modal_dict[modal_name]
                if isinstance(loss_config, list):
                    return loss_config
                elif isinstance(loss_config, dict):
                    return list(loss_config.keys())
        return []

    def get_loss_coefficient(self, epoch, modal_name, loss_name):
        stage_idx = self.epoch2StageIdx(epoch)
        if stage_idx == -1:
            if modal_name == 'v':
                return self.testManager.get_v_weight()
            elif modal_name == 'f':
                return self.testManager.get_f_weight()
            return 1.0

        coefficients = self.stages[stage_idx]['loss_coefficients']
        if modal_name in coefficients and loss_name in coefficients[modal_name]:
            return coefficients[modal_name][loss_name]
        return 1.0

    def get_test_manager(self):
        return self.testManager

    # ----- Loss collection -----

    def initialize_loss_collection(self, epoch):
        self.current_epoch = epoch
        self.collected_losses = {}
        self.all_losses_collected = False

        stage_idx = self.epoch2StageIdx(epoch)
        if stage_idx != -1:
            self.expected_losses = {}
            for modal_dict in self.stages[stage_idx]['enabled_modals']:
                for modal_name, loss_config in modal_dict.items():
                    if isinstance(loss_config, list):
                        self.expected_losses[modal_name] = loss_config
                    elif isinstance(loss_config, dict):
                        self.expected_losses[modal_name] = list(loss_config.keys())

    def accept_loss(self, modal_name, loss_name, loss_value, epoch):
        if self.current_epoch is None:
            return False, "Loss collection not started. Call initialize_loss_collection() first."

        if epoch != self.current_epoch:
            return False, f"Epoch mismatch: collecting for epoch {self.current_epoch}, got {epoch}"

        assert modal_name in self.ALLOWED_MODALS, f"Invalid modal '{modal_name}'"
        assert loss_name in self.ALLOWED_MODALS[modal_name], f"Invalid loss '{loss_name}' for '{modal_name}'"

        if not self.is_modal_enabled(epoch, modal_name):
            return False, f"Modal '{modal_name}' not enabled in current stage (epoch {epoch})"

        if modal_name not in self.expected_losses or loss_name not in self.expected_losses[modal_name]:
            return False, f"Loss '{loss_name}' for '{modal_name}' not expected in current stage"

        if modal_name in self.collected_losses and loss_name in self.collected_losses[modal_name]:
            raise ValueError(f"Loss '{loss_name}' for '{modal_name}' already recorded in epoch {epoch}")

        if modal_name not in self.collected_losses:
            self.collected_losses[modal_name] = {}
        self.collected_losses[modal_name][loss_name] = loss_value

        self._check_all_losses_collected()
        return True, f"Accepted loss '{loss_name}' for '{modal_name}'"

    def _check_all_losses_collected(self):
        for modal_name, expected_list in self.expected_losses.items():
            if modal_name not in self.collected_losses:
                self.all_losses_collected = False
                return
            for loss_name in expected_list:
                if loss_name not in self.collected_losses[modal_name]:
                    self.all_losses_collected = False
                    return
        self.all_losses_collected = True

    def is_all_losses_collected(self):
        return self.all_losses_collected

    def get_collected_losses(self):
        return self.collected_losses.copy()

    def get_missing_losses(self):
        missing = {}
        for modal_name, expected_list in self.expected_losses.items():
            missing_losses = []
            for loss_name in expected_list:
                if modal_name not in self.collected_losses or \
                   loss_name not in self.collected_losses[modal_name]:
                    missing_losses.append(loss_name)
            if missing_losses:
                missing[modal_name] = missing_losses
        return missing

    def reset_loss_collection(self):
        self.current_epoch = None
        self.collected_losses = {}
        self.expected_losses = {}
        self.all_losses_collected = False

    def compute_total_loss(self, epoch: int) -> torch.Tensor:
        if not self.all_losses_collected:
            missing = self.get_missing_losses()
            raise ValueError(f"Not all losses collected. Missing: {missing}")

        total_loss_list = []
        for modal_name, loss_dict in self.collected_losses.items():
            for loss_name, loss_value in loss_dict.items():
                coef = self.get_loss_coefficient(epoch, modal_name, loss_name)
                if not isinstance(loss_value, torch.Tensor):
                    raise TypeError(f"Loss '{loss_name}' for '{modal_name}' is not a Tensor")
                total_loss_list.append(coef * loss_value)

        if not total_loss_list:
            raise ValueError("No losses to compute")
        return torch.stack(total_loss_list).sum()

    def update_meters(self, meters, epoch: int):
        if not self.all_losses_collected:
            raise ValueError(f"Not all losses collected. Missing: {self.get_missing_losses()}")

        meter_updates = {}
        for modal_name, loss_dict in self.collected_losses.items():
            for loss_name, loss_value in loss_dict.items():
                coef = self.get_loss_coefficient(epoch, modal_name, loss_name)
                key = f"{modal_name}/{loss_name}"
                meter_updates[key] = loss_value.item()
                if coef != 1.0:
                    meter_updates[f"{modal_name}/{loss_name}_weighted"] = (coef * loss_value).item()

        meter_updates['total_loss'] = self.compute_total_loss(epoch).item()
        meters.update(**meter_updates)


if __name__ == "__main__":
    cfg_training_stages = [
        {
            'stage_name': 'object queries training',
            'NumberOfEpochs': 50,
            'enabled_modals': [
                {'e': {'video_queries_loss': 1.0, 'frame_queries_loss': 0.5}}
            ],
            'enable_save': False,
        },
        {
            'stage_name': 'warmup_iou_only',
            'NumberOfEpochs': 200,
            'enabled_modals': [
                {'v': {'iou_bce': 2.0, 'ContrastiveLoss': 1.5}},
                {'f': ['iou_bce', 'ContrastiveLoss']},
            ],
            'enable_print': False,
            'save_dir': "/path/to/stage2",
            'enable_save': True,
        },
    ]

    test_stage = {'enable_print': True, 'save_dir': "/path/to/test"}
    sm = StageManager(cfg_training_stages, test_stage)

    # Test loss collection
    sm.initialize_loss_collection(1)
    sm.accept_loss('e', 'video_queries_loss', torch.tensor(0.5), 1)
    sm.accept_loss('e', 'frame_queries_loss', torch.tensor(0.3), 1)
    total = sm.compute_total_loss(1)
    expected = 0.5 * 1.0 + 0.3 * 0.5
    print(f"Epoch 1 total loss: {total.item():.4f} (expected {expected:.4f})")
    assert abs(total.item() - expected) < 1e-6, "Loss mismatch!"
    print("All tests passed.")
