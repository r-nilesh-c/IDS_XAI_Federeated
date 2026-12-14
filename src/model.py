import os
import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from typing import Union, List, Optional


class ResBlock1D(nn.Module):
    """
    Residual Block for 1D CNN with two 1D Conv layers and skip connection.
    """
    def __init__(self, channels: int):
        super(ResBlock1D, self).__init__()
        self.conv1 = nn.Conv1d(channels, channels, kernel_size=3, padding=1)
        self.bn1 = nn.BatchNorm1d(channels)
        self.conv2 = nn.Conv1d(channels, channels, kernel_size=3, padding=1)
        self.bn2 = nn.BatchNorm1d(channels)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        residual = x
        out = F.relu(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        out = F.relu(out + residual)
        return out


class IDS_ResNet1D(nn.Module):
    """
    1D Deep Residual Convolutional Neural Network (ResNet-1D) for Intrusion Detection.
    Matches the saved checkpoint architecture in data/global_ids_model.pt.

    Features:
    - Input BatchNorm1d to normalize tabular features dynamically.
    - Stem Conv1d block + 2 Residual Blocks with Strided Transition.
    - Fully connected classification head with Dropout regularization.
    - Supports dynamic input_dim calculation and auto-reconfiguration on checkpoint load.
    """
    def __init__(self, input_dim: int = 39, num_classes: int = 15):
        super(IDS_ResNet1D, self).__init__()
        self._build(input_dim, num_classes)

    def _build(self, input_dim: int, num_classes: int):
        self.input_dim = input_dim
        self.num_classes = num_classes

        # 1. Feature normalization
        self.input_bn = nn.BatchNorm1d(input_dim)

        # 2. Stem Convolutional block
        self.stem_conv = nn.Conv1d(1, 64, kernel_size=3, padding=1)
        self.stem_bn = nn.BatchNorm1d(64)

        # 3. Residual stage 1
        self.res_block1 = ResBlock1D(64)

        # 4. Downsample transition
        self.downsample = nn.Conv1d(64, 128, kernel_size=3, stride=2, padding=0)
        self.down_bn = nn.BatchNorm1d(128)

        # 5. Residual stage 2
        self.res_block2 = ResBlock1D(128)

        # Compute flatten size dynamically based on input_dim
        with torch.no_grad():
            dummy = torch.zeros(1, 1, input_dim)
            dummy_out = self.downsample(self.stem_conv(dummy))
            flat_features = 128 * dummy_out.shape[-1]

        # 6. Classification Head
        self.fc_head = nn.Sequential(
            nn.Flatten(),
            nn.Linear(flat_features, 256),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(256, 128),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(128, num_classes),
        )

    def _prepare_input(self, x: torch.Tensor) -> torch.Tensor:
        """
        Normalizes and shapes input tensor into [batch_size, 1, input_dim] format.
        Handles 1D [input_dim], 2D [batch, input_dim], and 3D shapes safely.
        Ensures BatchNorm runs during eval mode even when batch_size == 1.
        """
        if x.dim() == 1:
            x = x.unsqueeze(0)

        if x.dim() == 3:
            # If shape is [B, input_dim, 1], transpose to [B, 1, input_dim]
            if x.size(1) == self.input_dim and x.size(2) == 1:
                x = x.permute(0, 2, 1)
            if x.size(1) == 1 and x.size(2) == self.input_dim:
                if x.size(0) > 1 or not self.training:
                    x = self.input_bn(x.squeeze(1)).unsqueeze(1)
                return x

        if x.dim() == 2:
            if x.size(0) > 1 or not self.training:
                x = self.input_bn(x)
            x = x.unsqueeze(1)  # [batch_size, 1, input_dim]

        return x

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self._prepare_input(x)
        x = F.relu(self.stem_bn(self.stem_conv(x)))
        x = self.res_block1(x)
        x = F.relu(self.down_bn(self.downsample(x)))
        x = self.res_block2(x)
        logits = self.fc_head(x)
        return logits

    def load_state_dict(self, state_dict, strict: bool = True, assign: bool = False):
        """
        Custom load_state_dict with dynamic input_dim adaptation while preserving
        target num_classes for the active dataset.
        """
        if 'input_bn.weight' in state_dict:
            chk_input_dim = state_dict['input_bn.weight'].shape[0]
            if chk_input_dim != self.input_dim:
                self._build(chk_input_dim, self.num_classes)
        if not strict:
            model_sd = self.state_dict()
            state_dict = {
                k: v for k, v in state_dict.items()
                if k in model_sd and model_sd[k].shape == v.shape
            }
        return super().load_state_dict(state_dict, strict=strict, assign=assign)


class IDS_IoT_CNN(nn.Module):
    """
    Ultra-lightweight 1D CNN designed for resource-constrained IoT federated clients.
    Uses AdaptiveAvgPool1d to shrink features and decouple input_dim from classification head.
    Cuts parameter count and FLOPs by >90% compared to IDS_ResNet1D.
    """
    def __init__(self, input_dim: int = 39, num_classes: int = 7):
        super(IDS_IoT_CNN, self).__init__()
        self._build(input_dim, num_classes)

    def _build(self, input_dim: int, num_classes: int):
        self.input_dim = input_dim
        self.num_classes = num_classes

        # 1. Input Feature Scaling
        self.input_bn = nn.BatchNorm1d(input_dim)

        # 2. Lightweight Depthwise-Separable style 1D Conv Block
        self.features = nn.Sequential(
            nn.Conv1d(in_channels=1, out_channels=32, kernel_size=3, padding=1),
            nn.BatchNorm1d(32),
            nn.ReLU(),
            nn.MaxPool1d(kernel_size=2),

            nn.Conv1d(in_channels=32, out_channels=64, kernel_size=3, padding=1),
            nn.BatchNorm1d(64),
            nn.ReLU(),

            # Global Average Pooling shrinks any input_dim down to [batch, 64, 1]
            nn.AdaptiveAvgPool1d(1),
        )

        # 3. Compact Classification Head
        self.fc_head = nn.Sequential(
            nn.Flatten(),
            nn.Linear(64, 64),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(64, num_classes),
        )

    def _prepare_input(self, x: torch.Tensor) -> torch.Tensor:
        if x.dim() == 1:
            x = x.unsqueeze(0)

        if x.dim() == 3:
            if x.size(1) == self.input_dim and x.size(2) == 1:
                x = x.permute(0, 2, 1)
            if x.size(1) == 1 and x.size(2) == self.input_dim:
                if x.size(0) > 1 or not self.training:
                    x = self.input_bn(x.squeeze(1)).unsqueeze(1)
                return x

        if x.dim() == 2:
            if x.size(0) > 1 or not self.training:
                x = self.input_bn(x)
            x = x.unsqueeze(1)

        return x

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self._prepare_input(x)
        x = self.features(x)
        logits = self.fc_head(x)
        return logits

    def load_state_dict(self, state_dict, strict: bool = True, assign: bool = False):
        if 'input_bn.weight' in state_dict:
            chk_input_dim = state_dict['input_bn.weight'].shape[0]
            if chk_input_dim != self.input_dim:
                self._build(chk_input_dim, self.num_classes)
        if not strict:
            model_sd = self.state_dict()
            state_dict = {
                k: v for k, v in state_dict.items()
                if k in model_sd and model_sd[k].shape == v.shape
            }
        return super().load_state_dict(state_dict, strict=strict, assign=assign)


class IDS_MLP(nn.Module):
    """
    Deep Neural Network (MLP) baseline for Intrusion Detection in FedXAI-IDS.
    Lightweight 3-layer architecture for fast local client training.
    """
    def __init__(self, input_dim: int = 39, num_classes: int = 7):
        super(IDS_MLP, self).__init__()
        self._build(input_dim, num_classes)

    def _build(self, input_dim: int, num_classes: int):
        self.input_dim = input_dim
        self.num_classes = num_classes

        self.input_bn = nn.BatchNorm1d(input_dim)
        self.net = nn.Sequential(
            nn.Linear(input_dim, 128),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(128, 64),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(64, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.dim() == 1:
            x = x.unsqueeze(0)
        elif x.dim() == 3 and x.size(1) == 1:
            x = x.squeeze(1)
        elif x.dim() == 3 and x.size(2) == 1:
            x = x.squeeze(2)

        if x.dim() == 2:
            if x.size(0) > 1 or not self.training:
                x = self.input_bn(x)

        logits = self.net(x)
        return logits

    def load_state_dict(self, state_dict, strict: bool = True, assign: bool = False):
        if 'input_bn.weight' in state_dict:
            chk_input_dim = state_dict['input_bn.weight'].shape[0]
            if chk_input_dim != self.input_dim:
                self._build(chk_input_dim, self.num_classes)
        if not strict:
            model_sd = self.state_dict()
            state_dict = {
                k: v for k, v in state_dict.items()
                if k in model_sd and model_sd[k].shape == v.shape
            }
        return super().load_state_dict(state_dict, strict=strict, assign=assign)


# Backwards compatibility & FL framework aliases
# Default IDS_1DCNN maps to IDS_ResNet1D (matching saved global weights in data/global_ids_model.pt)
IDS_1DCNN = IDS_IoT_CNN


def get_model_parameters(model: nn.Module) -> List[np.ndarray]:
    """
    Extracts PyTorch model state_dict parameter values as a list of NumPy arrays.
    """
    return [val.detach().cpu().numpy() for _, val in model.state_dict().items()]


def set_model_parameters(model: nn.Module, parameters: List[np.ndarray], device: Optional[torch.device] = None):
    """
    Loads parameter NumPy arrays into a PyTorch model state_dict.
    """
    import collections
    params_dict = zip(model.state_dict().keys(), parameters)
    target_device = device or next(model.parameters()).device
    state_dict = collections.OrderedDict({k: torch.tensor(v).to(target_device) for k, v in params_dict})
    model.load_state_dict(state_dict, strict=True)


def load_ids_model(model_path: str, map_location: str = "cpu") -> nn.Module:
    """
    Intelligently inspects a checkpoint file (.pt), identifies whether it was trained
    as IDS_ResNet1D, IDS_IoT_CNN, or IDS_MLP, configures the matching input_dim and
    num_classes, loads the state_dict, and returns the initialized model in eval mode.
    """
    if not os.path.exists(model_path):
        raise FileNotFoundError(f"Model checkpoint not found at: {model_path}")

    state = torch.load(model_path, map_location=map_location)
    if isinstance(state, dict) and "state_dict" in state:
        state = state["state_dict"]

    input_dim = state["input_bn.weight"].shape[0] if "input_bn.weight" in state else 39

    if "stem_conv.weight" in state:
        num_classes = state["fc_head.7.weight"].shape[0] if "fc_head.7.weight" in state else 15
        model = IDS_ResNet1D(input_dim=input_dim, num_classes=num_classes)
    elif "features.0.weight" in state:
        num_classes = state["fc_head.4.weight"].shape[0] if "fc_head.4.weight" in state else 7
        model = IDS_IoT_CNN(input_dim=input_dim, num_classes=num_classes)
    elif "net.0.weight" in state:
        num_classes = state["net.6.weight"].shape[0] if "net.6.weight" in state else 7
        model = IDS_MLP(input_dim=input_dim, num_classes=num_classes)
    else:
        # Fallback to IDS_ResNet1D
        model = IDS_ResNet1D(input_dim=input_dim, num_classes=15)

    model.load_state_dict(state, strict=True)
    model.eval()
    return model


class LogitAdjustedLoss(nn.Module):
    """
    Mini-Batch Logit Adjustment Loss for Non-IID Label Skew in Federated Learning.

    Adjusts raw model output logits by adding class prior offsets:
    Adjusted Logits = f(x) + tau * log(pi)

    Prevents local client models from over-predicting dominant classes under
    Dirichlet Non-IID label skew (alpha = 0.5), enforcing balanced relative margins.
    """
    def __init__(self, cls_priors: Union[np.ndarray, List[float], torch.Tensor], tau: float = 0.5):
        super(LogitAdjustedLoss, self).__init__()
        priors_tensor = torch.as_tensor(cls_priors, dtype=torch.float32)
        priors_tensor = priors_tensor / torch.sum(priors_tensor)
        self.register_buffer("cls_priors", priors_tensor)
        self.tau = tau
        self.cross_entropy = nn.CrossEntropyLoss()

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        if logits.size(-1) != self.cls_priors.size(0):
            raise ValueError(
                f"Dimension mismatch in LogitAdjustedLoss: model logits have {logits.size(-1)} classes, "
                f"but cls_priors has {self.cls_priors.size(0)} classes."
            )
        log_priors = torch.log(self.cls_priors.to(logits.device) + 1e-12)
        adjusted_logits = logits + self.tau * log_priors
        return self.cross_entropy(adjusted_logits, targets.long())


if __name__ == "__main__":
    print("=" * 60)
    print("  FedXAI-IDS Model Architecture & Checkpoint Sanity Checks  ")
    print("=" * 60)

    # 1. Sanity check: IDS_ResNet1D
    model_resnet = IDS_ResNet1D(input_dim=39, num_classes=15)
    dummy_x = torch.randn(32, 39)
    out_resnet = model_resnet(dummy_x)
    print(f"[RESNET-1D CHECK] Output Logits Shape: {out_resnet.shape}")

    # 2. Sanity check: IDS_IoT_CNN
    model_iot = IDS_IoT_CNN(input_dim=39, num_classes=15)
    out_iot = model_iot(dummy_x)
    print(f"[IOT-CNN CHECK]   Output Logits Shape: {out_iot.shape}")

    # 3. Sanity check: IDS_MLP
    model_mlp = IDS_MLP(input_dim=39, num_classes=15)
    out_mlp = model_mlp(dummy_x)
    print(f"[MLP CHECK]       Output Logits Shape: {out_mlp.shape}")

    # 4. Sanity check: LogitAdjustedLoss
    priors = np.array([0.28, 0.23, 0.17, 0.11, 0.11, 0.05, 0.05])
    criterion = LogitAdjustedLoss(priors, tau=0.5)
    dummy_logits = torch.randn(32, 7)
    dummy_y = torch.randint(0, 7, (32,))
    loss = criterion(dummy_logits, dummy_y)
    print(f"[LOSS CHECK]      Computed Logit Adjustment Loss: {loss.item():.4f}")

    # 5. Checkpoint compatibility check
    ckpt_path = "data/global_ids_model.pt"
    if os.path.exists(ckpt_path):
        print(f"\n[CHECKPOINT CHECK] Testing load from {ckpt_path}...")
        loaded_model = load_ids_model(ckpt_path)
        test_out = loaded_model(torch.randn(1, 39))
        print(f"[CHECKPOINT CHECK] Successfully loaded {type(loaded_model).__name__}!")
        print(f"[CHECKPOINT CHECK] Single-sample inference logits shape: {test_out.shape}")
    else:
        print(f"\n[CHECKPOINT CHECK] Note: {ckpt_path} not found.")
