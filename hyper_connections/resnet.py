import torch
from torch import nn
from torch.nn import Module, ModuleList

from hyper_connections.mHCv2 import mHC

# classes

class ConvBlock(Module):
    """Basic convolutional block with BatchNorm and ReLU"""
    def __init__(self, in_channels, out_channels, kernel_size = 3, stride = 1, padding = 1):
        super().__init__()
        self.conv = nn.Conv2d(in_channels, out_channels, kernel_size, stride, padding, bias = False)
        self.bn = nn.BatchNorm2d(out_channels)
        self.relu = nn.ReLU(inplace = True)

    def forward(self, x):
        return self.relu(self.bn(self.conv(x)))

class ResidualBlock(Module):
    """ResNet-style residual block"""
    def __init__(self, in_channels, out_channels, stride = 1):
        super().__init__()

        self.conv1 = nn.Conv2d(in_channels, out_channels, 3, stride, 1, bias = False)
        self.bn1 = nn.BatchNorm2d(out_channels)
        self.relu = nn.ReLU(inplace = True)

        self.conv2 = nn.Conv2d(out_channels, out_channels, 3, 1, 1, bias = False)
        self.bn2 = nn.BatchNorm2d(out_channels)

    def forward(self, x):
        out = self.relu(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        return out

class Bottleneck(Module):
    """ResNet Bottleneck block (1x1 -> 3x3 -> 1x1)"""
    expansion = 4

    def __init__(self, in_channels, mid_channels, stride = 1):
        super().__init__()
        out_channels = mid_channels * self.expansion

        self.conv1 = nn.Conv2d(in_channels, mid_channels, 1, bias = False)
        self.bn1 = nn.BatchNorm2d(mid_channels)

        self.conv2 = nn.Conv2d(mid_channels, mid_channels, 3, stride, 1, bias = False)
        self.bn2 = nn.BatchNorm2d(mid_channels)

        self.conv3 = nn.Conv2d(mid_channels, out_channels, 1, bias = False)
        self.bn3 = nn.BatchNorm2d(out_channels)

        self.relu = nn.ReLU(inplace = True)

    def forward(self, x):
        out = self.relu(self.bn1(self.conv1(x)))
        out = self.relu(self.bn2(self.conv2(out)))
        out = self.bn3(self.conv3(out))
        return out

class ResNetStage(Module):
    """A stage of ResNet with multiple residual blocks"""
    def __init__(
        self,
        in_channels,
        out_channels,
        num_blocks,
        stride = 1,
        use_bottleneck = False,
        num_residual_streams = 4,
        mhc_kwargs = dict()
    ):
        super().__init__()

        self.blocks = ModuleList([])

        if use_bottleneck:
            block_class = Bottleneck
            expansion = Bottleneck.expansion
            block_out_channels = out_channels * expansion
        else:
            block_class = ResidualBlock
            expansion = 1
            block_out_channels = out_channels

        # Get hyperconnection functions
        init_hyper_conn, self.expand_streams, self.reduce_streams = mHC.get_init_and_expand_reduce_stream_functions(
            num_residual_streams,
            channel_first = True,
            **mhc_kwargs
        )

        # First block may have stride > 1 and/or channel change
        residual_transform = None
        if stride != 1 or in_channels != block_out_channels:
            residual_transform = nn.Sequential(
                nn.Conv2d(in_channels, block_out_channels, 1, stride, bias = False),
                nn.BatchNorm2d(block_out_channels)
            )

        first_block = block_class(in_channels, out_channels, stride)
        self.blocks.append(
            init_hyper_conn(
                dim = block_out_channels,
                branch = first_block,
                residual_transform = residual_transform
            )
        )

        # Remaining blocks
        for _ in range(num_blocks - 1):
            block = block_class(block_out_channels, out_channels, stride = 1)
            self.blocks.append(
                init_hyper_conn(
                    dim = block_out_channels,
                    branch = block
                )
            )

    def forward(self, x):
        x = self.expand_streams(x)

        for block in self.blocks:
            x = block(x)

        x = self.reduce_streams(x)

        # Apply ReLU after residual addition
        x = nn.ReLU(inplace = True)(x)

        return x

class ResNet(Module):
    """ResNet with Hyper-Connections

    Args:
        image_size: Input image size (height, width) or single int
        num_classes: Number of output classes
        layers: List of number of blocks per stage (e.g., [2, 2, 2, 2] for ResNet-18)
        channels: List of output channels per stage (e.g., [64, 128, 256, 512])
        use_bottleneck: Whether to use bottleneck blocks (ResNet-50/101/152 style)
        in_channels: Number of input channels (default 3 for RGB)
        num_residual_streams: Number of parallel residual streams for hyperconnections
        mhc_kwargs: Additional arguments for hyperconnections (e.g., num_dynamic_alpha_proposals, use_triton_sinkhorn)
    """
    def __init__(
        self,
        *,
        image_size = 224,
        num_classes = 1000,
        layers = [2, 2, 2, 2],  # ResNet-18 by default
        channels = [64, 128, 256, 512],
        use_bottleneck = False,
        in_channels = 3,
        num_residual_streams = 4,
        mhc_kwargs = dict(num_dynamic_alpha_proposals = 1)
    ):
        super().__init__()

        assert len(layers) == len(channels), 'layers and channels must have the same length'

        # Initial convolution
        self.conv1 = nn.Conv2d(in_channels, 64, 7, 2, 3, bias = False)
        self.bn1 = nn.BatchNorm2d(64)
        self.relu = nn.ReLU(inplace = True)
        self.maxpool = nn.MaxPool2d(3, 2, 1)

        # Build stages
        self.stages = ModuleList([])
        in_ch = 64

        for i, (num_blocks, out_ch) in enumerate(zip(layers, channels)):
            stride = 1 if i == 0 else 2  # First stage has stride 1, others have stride 2

            stage = ResNetStage(
                in_channels = in_ch,
                out_channels = out_ch,
                num_blocks = num_blocks,
                stride = stride,
                use_bottleneck = use_bottleneck,
                num_residual_streams = num_residual_streams,
                mhc_kwargs = mhc_kwargs
            )

            self.stages.append(stage)

            # Update in_channels for next stage
            if use_bottleneck:
                in_ch = out_ch * Bottleneck.expansion
            else:
                in_ch = out_ch

        # Global average pooling and classifier
        self.avgpool = nn.AdaptiveAvgPool2d((1, 1))
        self.fc = nn.Linear(in_ch, num_classes)

    def forward(self, x):
        # Initial convolution
        x = self.relu(self.bn1(self.conv1(x)))
        x = self.maxpool(x)

        # Process through stages
        for stage in self.stages:
            x = stage(x)

        # Global pooling and classification
        x = self.avgpool(x)
        x = torch.flatten(x, 1)
        x = self.fc(x)

        return x

# Factory functions for common architectures

def resnet18(**kwargs):
    """ResNet-18 with Hyper-Connections"""
    return ResNet(layers = [2, 2, 2, 2], channels = [64, 128, 256, 512], use_bottleneck = False, **kwargs)

def resnet34(**kwargs):
    """ResNet-34 with Hyper-Connections"""
    return ResNet(layers = [3, 4, 6, 3], channels = [64, 128, 256, 512], use_bottleneck = False, **kwargs)

def resnet50(**kwargs):
    """ResNet-50 with Hyper-Connections"""
    return ResNet(layers = [3, 4, 6, 3], channels = [64, 128, 256, 512], use_bottleneck = True, **kwargs)

def resnet101(**kwargs):
    """ResNet-101 with Hyper-Connections"""
    return ResNet(layers = [3, 4, 23, 3], channels = [64, 128, 256, 512], use_bottleneck = True, **kwargs)

def resnet152(**kwargs):
    """ResNet-152 with Hyper-Connections"""
    return ResNet(layers = [3, 8, 36, 3], channels = [64, 128, 256, 512], use_bottleneck = True, **kwargs)

if __name__ == '__main__':
    # Test ResNet-18 with hyperconnections
    model = resnet18(
        image_size = 224,
        num_classes = 1000,
        num_residual_streams = 4,
        mhc_kwargs = dict(
            use_triton_sinkhorn = False
        )
    )

    img = torch.randn(2, 3, 224, 224)
    preds = model(img)

    assert preds.shape == (2, 1000), f'Expected shape (2, 1000), got {preds.shape}'
    print(f'✓ ResNet-18 with Hyper-Connections: input {img.shape} -> output {preds.shape}')

    # Test ResNet-50 with hyperconnections
    model = resnet50(
        image_size = 224,
        num_classes = 1000,
        num_residual_streams = 4,
        mhc_kwargs = dict(
            use_triton_sinkhorn = False
        )
    )

    preds = model(img)
    assert preds.shape == (2, 1000), f'Expected shape (2, 1000), got {preds.shape}'
    print(f'✓ ResNet-50 with Hyper-Connections: input {img.shape} -> output {preds.shape}')
