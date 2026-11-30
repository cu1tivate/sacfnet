
import torch
import torch.nn as nn
import torch.nn.functional as F





class ChannelAttention(nn.Module):
    def __init__(self, in_channels, reduction=16, min_hidden=4):
        super().__init__()
        hidden = max(min_hidden, in_channels // reduction)
        self.in_channels = in_channels
        self.hidden = hidden
        self.effective_r = in_channels / hidden
        self.avg_pool = nn.AdaptiveAvgPool2d(1)
        self.max_pool = nn.AdaptiveMaxPool2d(1)
        self.fc = nn.Sequential(
            nn.Conv2d(in_channels, hidden, 1, bias=False),
            nn.ReLU(inplace=True),
            nn.Conv2d(hidden, in_channels, 1, bias=False),
        )
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        avg_out = self.fc(self.avg_pool(x))
        max_out = self.fc(self.max_pool(x))
        return x * self.sigmoid(avg_out + max_out)


class SpatialAttention(nn.Module):
    def __init__(self, kernel_size=7):
        super().__init__()
        self.conv = nn.Conv2d(2, 1, kernel_size, padding=kernel_size // 2, bias=False)
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        avg_out = torch.mean(x, dim=1, keepdim=True)
        max_out, _ = torch.max(x, dim=1, keepdim=True)
        return x * self.sigmoid(self.conv(torch.cat([avg_out, max_out], dim=1)))


class SkipTemporalFusion(nn.Module):
    def __init__(self, kernel_size=3, left_pad=False):
        super().__init__()
        self.left_pad = left_pad
        self.kernel_size = kernel_size
        ident = kernel_size - 1 if left_pad else kernel_size // 2
        self.conv = nn.Conv1d(1, 1, kernel_size,
                              padding=0 if left_pad else kernel_size // 2)


        with torch.no_grad():
            self.conv.weight.zero_()
            self.conv.bias.zero_()
            self.conv.weight[0, 0, ident] = 1.0

    def forward(self, x):

        B, T, C, H, W = x.shape
        y = x.permute(0, 2, 3, 4, 1).reshape(B * C * H * W, 1, T)
        if self.left_pad:



            y = F.pad(y, (self.kernel_size - 1, 0))
        y = self.conv(y)
        y = y.reshape(B, C, H, W, T)[..., -1]
        return y


class ConvLSTMCell(nn.Module):
    def __init__(self, in_channels, hidden_channels, kernel_size=3):
        super().__init__()
        self.hidden_channels = hidden_channels
        self.conv = nn.Conv2d(in_channels + hidden_channels,
                              4 * hidden_channels, kernel_size,
                              padding=kernel_size // 2)

    def forward(self, x, h, c):
        B, _, H, W = x.shape
        if h is None:
            h = x.new_zeros(B, self.hidden_channels, H, W)
            c = x.new_zeros(B, self.hidden_channels, H, W)
        gates = self.conv(torch.cat([h, x], dim=1))
        i, f, o, g = gates.chunk(4, dim=1)
        i, f, o = torch.sigmoid(i), torch.sigmoid(f), torch.sigmoid(o)
        c = f * c + i * torch.tanh(g)
        h = o * torch.tanh(c)
        return h, c


class ConvLSTM1(nn.Module):
    def __init__(self, channels, kernel_size=3, num_layers=1):
        super().__init__()
        self.num_layers = num_layers
        self.cells = nn.ModuleList([
            ConvLSTMCell(channels, channels, kernel_size) for _ in range(num_layers)
        ])

    def forward(self, x):

        T = x.size(1)
        inp = x                                   
        hs = [(None, None) for _ in range(self.num_layers)]
        outs = []
        for t in range(T):
            cur = inp[:, t]
            for li, cell in enumerate(self.cells):
                h, c = hs[li]
                h, c = cell(cur, h, c)
                hs[li] = (h, c)
                cur = h
            outs.append(cur)
        return torch.stack(outs, dim=1)





class ConvBlock2D(nn.Module):
    def __init__(self, in_channels, out_channels, num_convs=2, kernel_size=3, padding=1, stride=1):
        super().__init__()
        layers = []
        for _ in range(num_convs):
            layers.append(nn.Conv2d(in_channels, out_channels, kernel_size, padding=padding, stride=stride))
            layers.append(nn.BatchNorm2d(out_channels))
            layers.append(nn.ReLU(inplace=True))
            in_channels = out_channels
        self.conv = nn.Sequential(*layers)

    def forward(self, x):
        return self.conv(x)


class UpConvBlock2D(nn.Module):
    def __init__(self, in_channels, middle_channels, skip_channels, out_channels, num_convs=2):
        super().__init__()
        self.up = nn.ConvTranspose2d(in_channels, middle_channels, kernel_size=2, stride=2)
        self.skip_refine = nn.Conv2d(skip_channels, middle_channels, kernel_size=1)
        self.conv_block = ConvBlock2D(middle_channels + middle_channels, out_channels, num_convs=num_convs)

    def forward(self, x, skip):
        x = self.up(x)
        if x.shape[2:] != skip.shape[2:]:
            x = F.interpolate(x, size=skip.shape[2:], mode='bilinear', align_corners=False)
        skip_refined = self.skip_refine(skip)
        x = torch.cat([x, skip_refined], dim=1)
        return self.conv_block(x)





class UNetEncoder(nn.Module):
    def __init__(self, in_channels=2, start_dim=8, cam_reduction=16, cam_min_hidden=4):
        super().__init__()

        def _cam(ch):
            return ChannelAttention(ch, reduction=cam_reduction,
                                   min_hidden=cam_min_hidden)

        self.down1 = ConvBlock2D(in_channels, start_dim, num_convs=2, stride=1)
        self.cam1 = _cam(start_dim)
        self.pool1 = nn.MaxPool2d(2, 2)

        self.down2 = ConvBlock2D(start_dim, start_dim * 2, num_convs=2, stride=1)
        self.cam2 = _cam(start_dim * 2)
        self.pool2 = nn.MaxPool2d(2, 2)

        self.down3 = ConvBlock2D(start_dim * 2, start_dim * 4, num_convs=2, stride=1)
        self.cam3 = _cam(start_dim * 4)
        self.pool3 = nn.MaxPool2d(2, 2)

        self.down4 = ConvBlock2D(start_dim * 4, start_dim * 8, num_convs=2, stride=1)
        self.cam4 = _cam(start_dim * 8)
        self.pool4 = nn.MaxPool2d(2, 2)

        self.down5 = ConvBlock2D(start_dim * 8, start_dim * 16, num_convs=2, stride=1)
        self.cam5 = _cam(start_dim * 16)
        self.sam5 = SpatialAttention()

    def forward(self, x):
        x1 = self.down1(x); x1 = self.cam1(x1); p1 = self.pool1(x1)
        x2 = self.down2(p1); x2 = self.cam2(x2); p2 = self.pool2(x2)
        x3 = self.down3(p2); x3 = self.cam3(x3); p3 = self.pool3(x3)
        x4 = self.down4(p3); x4 = self.cam4(x4); p4 = self.pool4(x4)
        x5 = self.down5(p4); x5 = self.cam5(x5); x5 = self.sam5(x5)
        return x1, x2, x3, x4, x5



class UNetDecoder(nn.Module):
    def __init__(self, start_dim=8, out_channels=2):
        super().__init__()
        self.up4 = UpConvBlock2D(start_dim * 16, start_dim * 8, start_dim * 8, start_dim * 8, num_convs=2)
        self.up3 = UpConvBlock2D(start_dim * 8, start_dim * 4, start_dim * 4, start_dim * 4, num_convs=2)
        self.up2 = UpConvBlock2D(start_dim * 4, start_dim * 2, start_dim * 2, start_dim * 2, num_convs=2)
        self.up1 = UpConvBlock2D(start_dim * 2, start_dim, start_dim, start_dim, num_convs=2)
        self.final_conv = nn.Conv2d(start_dim, out_channels, kernel_size=1)

    def forward(self, x, skip1, skip2, skip3, skip4):
        x = self.up4(x, skip4)
        x = self.up3(x, skip3)
        x = self.up2(x, skip2)
        x = self.up1(x, skip1)
        x = self.final_conv(x)
        x = F.interpolate(x, size=(100, 200), mode='bilinear', align_corners=False)
        return x


class SACFNet(nn.Module):
    def __init__(self, start_dim=8, d_hidden=128, in_channels=2, out_channels=2,
                 convlstm_layers=2, cam_reduction=16, cam_min_hidden=4,
                 skip_kernel=3, skip_left_pad=False):
        super().__init__()
        self.start_dim = start_dim
        self.d_hidden = d_hidden
        self.encoder_out_ch = start_dim * 16
        self.encoder_out_h = 6
        self.encoder_out_w = 12

        self.encoder = UNetEncoder(
            in_channels=in_channels, start_dim=start_dim,
            cam_reduction=cam_reduction, cam_min_hidden=cam_min_hidden)

        self.temporal_spatial = ConvLSTM1(self.encoder_out_ch, kernel_size=3,
                                          num_layers=convlstm_layers)

        skip_ch = [start_dim, start_dim * 2, start_dim * 4, start_dim * 8]
        self.skip_fuse = nn.ModuleList(
            [SkipTemporalFusion(skip_kernel, left_pad=skip_left_pad) for _ in skip_ch])

        self.decoder = UNetDecoder(start_dim=start_dim, out_channels=out_channels)

    def forward(self, x):
        B, T, C, H, W = x.shape
        s1b, s2b, s3b, s4b, s5b = self.encoder(x.reshape(B * T, C, H, W))
        skip1_seq = s1b.reshape(B, T, *s1b.shape[1:])
        skip2_seq = s2b.reshape(B, T, *s2b.shape[1:])
        skip3_seq = s3b.reshape(B, T, *s3b.shape[1:])
        skip4_seq = s4b.reshape(B, T, *s4b.shape[1:])
        latent5d = s5b.reshape(B, T, *s5b.shape[1:])

        skip1 = self.skip_fuse[0](skip1_seq)
        skip2 = self.skip_fuse[1](skip2_seq)
        skip3 = self.skip_fuse[2](skip3_seq)
        skip4 = self.skip_fuse[3](skip4_seq)

        y = self.temporal_spatial(latent5d)
        decoder_input = y[:, -1]

        out = self.decoder(decoder_input, skip1, skip2, skip3, skip4)
        return {'u': out[:, 0], 'v': out[:, 1]}


def build_model(**kwargs):
    return SACFNet(**kwargs)


if __name__ == '__main__':
    m = SACFNet()
    n = sum(p.numel() for p in m.parameters())
    x = torch.randn(2, 10, 2, 100, 200)
    o = m(x)
    print('params', n)
    print('u', tuple(o['u'].shape), 'v', tuple(o['v'].shape))
