import torch
import torch.nn as nn
import torch.nn.functional as F





class SSIMLoss(nn.Module):
    def __init__(self, window_size: int = 11, size_average: bool = True, channel: int = 1):
        super().__init__()
        self.window_size = window_size
        self.size_average = size_average
        self.channel = channel

        gauss = torch.tensor([torch.exp(torch.tensor(-(x - window_size // 2) ** 2 / (2.0 * 1.5 ** 2)))
                              for x in range(window_size)])
        gauss = gauss / gauss.sum()

        window = gauss.unsqueeze(1) @ gauss.unsqueeze(0)  
        self.register_buffer('window', window.unsqueeze(0).unsqueeze(0).expand(channel, 1, window_size, window_size))

    def forward(self, img1: torch.Tensor, img2: torch.Tensor) -> torch.Tensor:
        if img1.dim() == 3:
            img1 = img1.unsqueeze(1)
            img2 = img2.unsqueeze(1)
        C = img1.size(1)
        window = self.window[:C].to(img1.device)

        mu1 = F.conv2d(img1, window, padding=self.window_size // 2, groups=C)
        mu2 = F.conv2d(img2, window, padding=self.window_size // 2, groups=C)

        mu1_sq = mu1 ** 2
        mu2_sq = mu2 ** 2
        mu1_mu2 = mu1 * mu2

        sigma1_sq = F.conv2d(img1 ** 2, window, padding=self.window_size // 2, groups=C) - mu1_sq
        sigma2_sq = F.conv2d(img2 ** 2, window, padding=self.window_size // 2, groups=C) - mu2_sq
        sigma12 = F.conv2d(img1 * img2, window, padding=self.window_size // 2, groups=C) - mu1_mu2

        C1 = 0.01 ** 2
        C2 = 0.03 ** 2

        ssim_map = ((2 * mu1_mu2 + C1) * (2 * sigma12 + C2)) / \
                   ((mu1_sq + mu2_sq + C1) * (sigma1_sq + sigma2_sq + C2))

        if self.size_average:
            return (1 - ssim_map).mean()
        else:
            return (1 - ssim_map).mean(dim=(1, 2, 3))





def masked_mse(pred: torch.Tensor, target: torch.Tensor,
               mask: torch.Tensor) -> torch.Tensor:
    mask_f = mask.float()
    diff = (pred - target) ** 2 * mask_f
    n = mask_f.sum().clamp(min=1.0)
    return diff.sum() / n


def masked_ssim(ssim_loss_fn: SSIMLoss, pred: torch.Tensor, target: torch.Tensor,
                mask: torch.Tensor) -> torch.Tensor:
    mask_f = mask.float()
    n_valid = mask_f.sum(dim=(1, 2)).clamp(min=1.0)
    mean_pred = (pred * mask_f).sum(dim=(1, 2)) / n_valid
    mean_target = (target * mask_f).sum(dim=(1, 2)) / n_valid
    mean_pred = mean_pred.view(-1, 1, 1)
    mean_target = mean_target.view(-1, 1, 1)
    pred_clean = torch.where(mask_f.bool(), pred, mean_pred)
    target_clean = torch.where(mask_f.bool(), target, mean_target)
    ssim_val = ssim_loss_fn(pred_clean, target_clean)
    return ssim_val.mean()





class SACFNetLoss(nn.Module):
    def __init__(self, alpha: float = 0.85):
        super().__init__()
        self.alpha = alpha
        self.ssim_loss = SSIMLoss(window_size=11, size_average=True, channel=1)

    def forward(self,
                pred: dict,
                target: torch.Tensor,
                cylinder_mask: torch.Tensor) -> dict:
        if cylinder_mask.dim() == 3:
            mask_2d = cylinder_mask
        else:
            mask_2d = cylinder_mask.squeeze(1)

        pred_u = pred['u']
        pred_v = pred['v']
        target_u = target[:, 0]
        target_v = target[:, 1]


        u_mse = masked_mse(pred_u, target_u, mask_2d)
        u_ssim = masked_ssim(self.ssim_loss, pred_u, target_u, mask_2d)
        u_loss = self.alpha * u_mse + (1 - self.alpha) * u_ssim


        v_mse = masked_mse(pred_v, target_v, mask_2d)
        v_ssim = masked_ssim(self.ssim_loss, pred_v, target_v, mask_2d)
        v_loss = self.alpha * v_mse + (1 - self.alpha) * v_ssim

        total = u_loss + v_loss

        return {
            'u_loss': u_loss,
            'v_loss': v_loss,
            'total': total,
        }
