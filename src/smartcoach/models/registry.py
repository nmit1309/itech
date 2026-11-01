"""Registry model: tên -> builder từ config."""

from typing import Any, Callable, Dict, List, Optional

import torch

from smartcoach.features.sequence import load_feature_config
from smartcoach.models.baselines import LogRegModel, MajorityModel
from smartcoach.models.cnn_lstm import CNNLSTMClassifier
from smartcoach.models.dummy import DummyMLP
from smartcoach.models.lstm import LSTMClassifier
from smartcoach.schema import TACTIC_CLASSES

MAX_TORCH_PARAMETERS = 300_000
NUM_CLASSES = len(TACTIC_CLASSES)


def _build_dummy(config: Dict[str, Any], features: Dict[str, Any], normalize_mode: str, seed: int) -> DummyMLP:
    return DummyMLP(hidden_size=config["hidden_size"], num_classes=NUM_CLASSES)


def _build_lstm(config: Dict[str, Any], features: Dict[str, Any], normalize_mode: str, seed: int) -> LSTMClassifier:
    return LSTMClassifier(
        features,
        normalize_mode,
        hidden_size=config["hidden_size"],
        num_layers=config["num_layers"],
        dropout=config["dropout"],
        bidirectional=config["bidirectional"],
        num_classes=NUM_CLASSES,
    )


def _build_cnnlstm(
    config: Dict[str, Any], features: Dict[str, Any], normalize_mode: str, seed: int
) -> CNNLSTMClassifier:
    return CNNLSTMClassifier(
        features,
        normalize_mode,
        conv_channels=config["conv_channels"],
        kernel_size=config["kernel_size"],
        hidden_size=config["hidden_size"],
        num_layers=config["num_layers"],
        dropout=config["dropout"],
        num_classes=NUM_CLASSES,
    )


def _build_majority(config: Dict[str, Any], features: Dict[str, Any], normalize_mode: str, seed: int) -> MajorityModel:
    return MajorityModel()


def _build_logreg(config: Dict[str, Any], features: Dict[str, Any], normalize_mode: str, seed: int) -> LogRegModel:
    return LogRegModel(C=config["C"], max_iter=config["max_iter"])


def _build_xgboost(config: Dict[str, Any], features: Dict[str, Any], normalize_mode: str, seed: int) -> Any:
    from smartcoach.models.baseline_xgb import XGBoostModel  # xgboost is slow to import

    return XGBoostModel(
        n_estimators=config["n_estimators"],
        early_stopping_rounds=config["early_stopping_rounds"],
        learning_rate=config["learning_rate"],
        max_depth=config["max_depth"],
        subsample=config["subsample"],
        colsample_bytree=config["colsample_bytree"],
        reg_lambda=config["reg_lambda"],
        n_jobs=config["n_jobs"],
        seed=seed,
    )


_TORCH_BUILDERS: Dict[str, Callable[..., Any]] = {
    "dummy": _build_dummy,
    "lstm": _build_lstm,
    "cnnlstm": _build_cnnlstm,
}
_TABULAR_BUILDERS: Dict[str, Callable[..., Any]] = {
    "majority": _build_majority,
    "logreg": _build_logreg,
    "xgboost": _build_xgboost,
}


def list_models() -> List[str]:
    """Tên mọi model có thể huấn luyện."""
    return [*_TORCH_BUILDERS, *_TABULAR_BUILDERS]


def is_tabular(name: str) -> bool:
    """True nếu model đi đường huấn luyện dạng bảng thay vì Trainer của torch."""
    get_builder(name)
    return name in _TABULAR_BUILDERS


def get_builder(name: str) -> Callable[..., Any]:
    """Trả về builder theo tên; tên lạ báo ValueError kèm danh sách tên hợp lệ."""
    builders = {**_TORCH_BUILDERS, **_TABULAR_BUILDERS}
    if name not in builders:
        raise ValueError(f"Unknown model: {name}. Available: {list_models()}")
    return builders[name]


def build_model(
    name: str,
    model_config: Dict[str, Any],
    features_config: Optional[Dict[str, Any]] = None,
    normalize_mode: str = "-1_1",
    seed: int = 42,
) -> Any:
    """
    Tạo model theo tên.

    Args:
        name: tên trong registry.
        model_config: nội dung configs/model_<name>.yaml.
        features_config: nội dung configs/features.yaml; None thì đọc file mặc định.
        normalize_mode: chế độ chuẩn hóa tọa độ của dữ liệu đầu vào.
        seed: seed huấn luyện, cho model tự quản lý ngẫu nhiên (xgboost).
    """
    builder = get_builder(name)
    features = load_feature_config() if features_config is None else features_config
    return builder(model_config, features, normalize_mode, seed)


def count_parameters(model: Any) -> Optional[int]:
    """Số tham số học được; None nếu khái niệm này không áp dụng (xgboost)."""
    if isinstance(model, torch.nn.Module):
        return sum(p.numel() for p in model.parameters())
    return model.num_parameters()
