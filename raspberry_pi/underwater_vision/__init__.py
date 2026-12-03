"""Underwater Testudo detection. See docs/underwater-cv-redesign.md."""

from .reflections import PairConfig, TankModel, VehiclePose, classify_pairs
from .statue import Blob, StatueConfig, blobs_from_masks, detect_statues
from .tracker import StatueTracker, TrackerConfig

__all__ = ['Blob', 'PairConfig', 'StatueConfig', 'StatueTracker', 'TankModel', 'TrackerConfig',
           'VehiclePose', 'blobs_from_masks', 'classify_pairs', 'detect_statues']
