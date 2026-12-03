# Written by Claude Code.
# Until 2026-12-03 the training script assigned asr_model.spec_augment, which nothing reads,
# so the config's SpecAugment block never applied. These tests pin the attribute the model
# really uses and check that the config block reaches it.
import importlib.util
import inspect
import types
from pathlib import Path

from omegaconf import OmegaConf

from nemo.collections.asr.models import EncDecRNNTModel
from nemo.collections.asr.modules import SpectrogramAugmentation

ROOT = Path(__file__).resolve().parents[2]
_SPEC = importlib.util.spec_from_file_location("finetune_cached", ROOT / "perso" / "speech_to_text_finetune_cached.py")
finetune_cached = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(finetune_cached)


def _training_spec_augment():
    return OmegaConf.load(ROOT / "perso" / "training_config.yaml").model.spec_augment


def test_rnnt_forward_reads_spec_augmentation():
    src = inspect.getsource(EncDecRNNTModel.forward)
    assert "self.spec_augmentation(" in src


def test_apply_spec_augment_sets_the_attribute_forward_reads():
    sa_cfg = _training_spec_augment()
    model = types.SimpleNamespace(cfg=OmegaConf.create({"spec_augment": {"freq_masks": 0}}), spec_augmentation=None)
    finetune_cached.apply_spec_augment(model, OmegaConf.create({"model": {"spec_augment": sa_cfg}}))
    assert isinstance(model.spec_augmentation, SpectrogramAugmentation)
    inner = model.spec_augmentation.spec_augment
    assert (inner.freq_masks, inner.freq_width, inner.time_masks, inner.time_width) == (
        sa_cfg.freq_masks, sa_cfg.freq_width, sa_cfg.time_masks, sa_cfg.time_width)
    assert model.cfg.spec_augment.freq_width == sa_cfg.freq_width
    assert not hasattr(model, "spec_augment")


def test_apply_spec_augment_without_block_keeps_pretrained():
    pretrained = object()
    model = types.SimpleNamespace(cfg=OmegaConf.create({}), spec_augmentation=pretrained)
    finetune_cached.apply_spec_augment(model, OmegaConf.create({"model": {}}))
    assert model.spec_augmentation is pretrained


def test_config_matches_the_masks_every_run_so_far_used():
    # The pretrained parakeet SpecAugment that v1, v2, 3.4.0 and 3.5.0 actually trained with.
    sa_cfg = _training_spec_augment()
    assert (sa_cfg.freq_masks, sa_cfg.freq_width, sa_cfg.time_masks, sa_cfg.time_width) == (2, 27, 10, 0.05)
