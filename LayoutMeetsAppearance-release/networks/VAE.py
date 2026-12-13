import torch
import torch.nn as nn
from torchvision.models import convnext_base, ConvNeXt_Base_Weights
from .layers import upsample, upsample4


class ConvNeXtUNet(nn.Module):
    """The paper's architecture, with switches for the ablation study.

    With the default arguments the module set, the layer shapes and the
    construction order are exactly those of the original model, so results are
    unchanged.  The switches only allow removing a module or moving it to the
    other pair of decoder stages:

        deep    : u4 at 1/32 (512 ch) and u3 at 1/16 (256 ch)
        shallow : d3 at 1/8  (256 ch) and d2 at 1/4  (128 ch)
    """

    def __init__(self, distri, num_classes=13, use_gate=True, use_ca=True,
                 gate_at='deep', ca_at='shallow'):
        super().__init__()
        assert not use_gate or gate_at in ('deep', 'shallow')
        assert not use_ca or ca_at in ('deep', 'shallow')
        self.use_gate, self.use_ca = use_gate, use_ca
        self.gate_at, self.ca_at = gate_at, ca_at

        if use_gate:
            if gate_at == 'deep':
                self.p_g1 = torch.nn.functional.interpolate(
                    distri, size=(16, 32), mode='bilinear', align_corners=False)
                self.p_g2 = torch.nn.functional.interpolate(
                    distri, size=(32, 64), mode='bilinear', align_corners=False)
            else:
                self.p_g1 = torch.nn.functional.interpolate(
                    distri, size=(64, 128), mode='bilinear', align_corners=False)
                self.p_g2 = torch.nn.functional.interpolate(
                    distri, size=(128, 256), mode='bilinear', align_corners=False)

        # 加载预训练ConvNeXt-Base编码器
        self.encoder = convnext_base(weights=ConvNeXt_Base_Weights.IMAGENET1K_V1)
        # 分离编码器各阶段（严格按官方结构）
        self.stem = self.encoder.features[0]    # 3->128, kernel=4, stride=4 → 尺寸1/4
        self.stage1 = self.encoder.features[1]  # 3个Block，通道128→128，尺寸不变（1/4）
        self.stage2 = self.encoder.features[2]  # Downsample+3个Block → 128->256, 尺寸1/8
        self.stage3 = self.encoder.features[3]  # Downsample+27个Block → 256->512, 尺寸1/16
        self.stage4 = self.encoder.features[4]  # Downsample+3个Block → 512->1024, 尺寸1/32
        self.stage5 = self.encoder.features[5]  # Downsample+3个Block → 128->256, 尺寸1/8
        self.stage6 = self.encoder.features[6]  # Downsample+27个Block → 256->512, 尺寸1/16
        self.stage7 = self.encoder.features[7]  # Downsample+3个Block → 512->1024, 尺寸1/32
        # 编码器各阶段输出通道（关键：stage1通道不变）
        encoder_channels = [128, 128, 256, 512, 1024]  # stem, stage1, stage2, stage3, stage4

        # 解码器通道配置（匹配编码器）
        decoder_channels = [512, 256, 128, 64]

        # 解码器：转置卷积上采样 + 跳跃连接拼接
        self.upsample4 = nn.Conv2d(encoder_channels[4], decoder_channels[0], 3, padding=1)
        # 创建一个简单的门控网络
        if use_gate and gate_at == 'deep':
            self.gate_network4 = nn.Sequential(
                torch.nn.Conv2d(num_classes, decoder_channels[0], kernel_size=1),
                torch.nn.ReLU(inplace=True),
                torch.nn.Conv2d(decoder_channels[0], decoder_channels[0], kernel_size=1),
                torch.nn.Sigmoid()
            )

        self.decoder4 = nn.Sequential(
            nn.Conv2d(decoder_channels[0] + encoder_channels[3], decoder_channels[0], 3, padding=1),
            nn.GELU()
        )

        self.upsample3 = nn.Conv2d(decoder_channels[0], decoder_channels[1], 3, padding=1)
        # 创建一个简单的门控网络
        if use_gate and gate_at == 'deep':
            self.gate_network3 = nn.Sequential(
                torch.nn.Conv2d(num_classes, decoder_channels[1], kernel_size=1),
                torch.nn.ReLU(inplace=True),
                torch.nn.Conv2d(decoder_channels[1], decoder_channels[1], kernel_size=1),
                torch.nn.Sigmoid()
            )

        self.decoder3 = nn.Sequential(
            nn.Conv2d(decoder_channels[1] + encoder_channels[2], decoder_channels[1], 3, padding=1),
            nn.GELU()
        )

        if use_ca and ca_at == 'shallow':
            self.clusterAtt2 = ClusterAttention(decoder_channels[1], num_classes)
        elif use_ca and ca_at == 'deep':
            self.clusterAtt2 = ClusterAttention(decoder_channels[1], num_classes)

        self.upsample2 = nn.Conv2d(decoder_channels[1], decoder_channels[2], 3, padding=1)

        self.decoder2 = nn.Sequential(
            nn.Conv2d(decoder_channels[2] + encoder_channels[1], decoder_channels[2], 3, padding=1),
            nn.GELU()
        )

        if use_ca and ca_at == 'shallow':
            self.clusterAtt1 = ClusterAttention(decoder_channels[2], num_classes)
        elif use_ca and ca_at == 'deep':
            self.clusterAtt1 = ClusterAttention(decoder_channels[0], num_classes)

        self.decoder1 = nn.Sequential(
            nn.Conv2d(decoder_channels[2] + encoder_channels[0], decoder_channels[3], 3, padding=1),
            nn.GELU()
        )

        self.decoder0 = nn.Sequential(
            nn.ConvTranspose2d(decoder_channels[3], num_classes, 8, 2, 3),
            nn.GELU()
        )

        self.final_conv = nn.Conv2d(num_classes, num_classes, kernel_size=1)

        if use_gate and gate_at == 'shallow':
            self.gate_network4 = nn.Sequential(
                torch.nn.Conv2d(num_classes, decoder_channels[1], kernel_size=1),
                torch.nn.ReLU(inplace=True),
                torch.nn.Conv2d(decoder_channels[1], decoder_channels[1], kernel_size=1),
                torch.nn.Sigmoid()
            )
            self.gate_network3 = nn.Sequential(
                torch.nn.Conv2d(num_classes, decoder_channels[2], kernel_size=1),
                torch.nn.ReLU(inplace=True),
                torch.nn.Conv2d(decoder_channels[2], decoder_channels[2], kernel_size=1),
                torch.nn.Sigmoid()
            )

    def forward(self, x):
        # 编码器
        x_stem = self.stem(x)   # [B, 128, 64, 128] (1/4尺寸)
        x1 = self.stage1(x_stem)
        x2 = self.stage2(x1)
        x2 = self.stage3(x2)
        x3 = self.stage4(x2)
        x3 = self.stage5(x3)
        x4 = self.stage6(x3)
        x4 = self.stage7(x4)

        # 解码器（尺寸严格对齐，无需resize）
        up4 = self.upsample4(x4)  # [B, 512, 16, 32]

        if self.use_gate and self.gate_at == 'deep':
            w4 = self.gate_network4(self.p_g1.repeat(up4.size(0), 1, 1, 1))
            up4 = up4 + up4 * w4
        if self.use_ca and self.ca_at == 'deep':
            up4 = self.clusterAtt1(up4)

        up4 = upsample(up4)
        d4 = self.decoder4(torch.cat([up4, x3], dim=1))

        up3 = self.upsample3(d4)  # [B, 256, 32, 64]
        if self.use_gate and self.gate_at == 'deep':
            w3 = self.gate_network3(self.p_g2.repeat(up3.size(0), 1, 1, 1))
            up3 = up3 + up3 * w3
        if self.use_ca and self.ca_at == 'deep':
            up3 = self.clusterAtt2(up3)

        up3 = upsample(up3)
        d3 = self.decoder3(torch.cat([up3, x2], dim=1))

        if self.use_ca and self.ca_at == 'shallow':
            d3 = self.clusterAtt2(d3)
        if self.use_gate and self.gate_at == 'shallow':
            w3s = self.gate_network4(self.p_g1.repeat(d3.size(0), 1, 1, 1))
            d3 = d3 + d3 * w3s

        up2 = self.upsample2(d3)  # [B, 128, 64, 128]
        up2 = upsample(up2)
        d2 = self.decoder2(torch.cat([up2, x1], dim=1))

        if self.use_ca and self.ca_at == 'shallow':
            d2 = self.clusterAtt1(d2)
        if self.use_gate and self.gate_at == 'shallow':
            w2s = self.gate_network3(self.p_g2.repeat(d2.size(0), 1, 1, 1))
            d2 = d2 + d2 * w2s

        d1 = self.decoder1(torch.cat([d2, x_stem], dim=1))

        up1 = upsample(d1)        # [B, 64, 256, 512]
        up1 = self.decoder0(up1)

        return self.final_conv(up1)


class ClusterAttention(nn.Module):
    def __init__(self, in_channels, num_clusters=40, temperature=1.0):
        super(ClusterAttention, self).__init__()
        self.num_clusters = num_clusters
        self.temperature = temperature

        # 投影层：将特征映射到聚类空间
        self.embed = nn.Sequential(
            nn.Conv2d(in_channels, in_channels, kernel_size=1),
            nn.BatchNorm2d(in_channels),
            nn.ReLU()
        )

        # 可学习的聚类中心
        self.cluster_centers = nn.Parameter(torch.randn(num_clusters, in_channels))

        # 输出转换
        self.out_proj = nn.Conv2d(in_channels, in_channels, kernel_size=1)

    def forward(self, x):
        # x: [B, C, H, W]
        batch_size, channels, height, width = x.size()

        # 1. 特征投影
        embedded = self.embed(x)
        # 重塑为二维张量 [B, C, N]，其中 N=H*W
        reshaped = embedded.view(batch_size, channels, -1).permute(0, 2, 1)  # [B, N, C]

        # 2. 计算与聚类中心的相似度
        # 标准化聚类中心和特征
        centers_norm = torch.nn.functional.normalize(self.cluster_centers, p=2, dim=1)  # [K, C]
        feat_norm = torch.nn.functional.normalize(reshaped, p=2, dim=2)  # [B, N, C]

        # 计算余弦相似度 [B, N, K]
        similarity = torch.bmm(feat_norm, centers_norm.transpose(0, 1).repeat(feat_norm.size(0),1,1)) / self.temperature

        # 3. 软分配概率
        assignment = torch.nn.functional.softmax(similarity, dim=-1)  # [B, N, K]

        # 4. 聚类内聚合：计算每个聚类的表示
        # [B, K, C] = [B, K, N] @ [B, N, C]
        cluster_repr = torch.bmm(assignment.transpose(1, 2), reshaped)

        # 对聚类表示进行 L2 归一化
        cluster_repr = torch.nn.functional.normalize(cluster_repr, p=2, dim=2)

        # 5. 重构特征：将聚类表示与原始特征结合
        # [B, N, C] = [B, N, K] @ [B, K, C]
        refined = torch.bmm(assignment, cluster_repr)
        refined = refined.permute(0, 2, 1).view(batch_size, channels, height, width)

        # 6. 残差连接
        out = x + self.out_proj(refined)
        return out
