import torch
import torch.nn as nn
import matplotlib.pyplot as plt
from metric import thrC, post_proC, err_rate, rand_index_score, f1_score
from sklearn.metrics.cluster import normalized_mutual_info_score
from tqdm import tqdm
import numpy as np


class DeConvBlock(nn.Module):
    def __init__(self, in_channels, out_channels, output_padding, k=3, act=nn.GELU()):
        super(DeConvBlock, self).__init__()
        self.de_conv = nn.ConvTranspose2d(in_channels, out_channels, kernel_size=k, stride=2,padding=1,output_padding=output_padding)
        # self.norm
        self.act = act

    def forward(self, inputs):
        dec = self.de_conv(inputs)
        dec = self.act(dec)
        return dec


class ConvBlock(nn.Module):
    def __init__(self, in_channels, out_channels, k=3):
        super(ConvBlock, self).__init__()
        self.conv = nn.Conv2d(in_channels, out_channels, kernel_size=k, stride=2, padding=1)
        self.bn = nn.BatchNorm2d(out_channels)
        self.act = nn.GELU()

    def forward(self, inputs):
        conv = self.conv(inputs)
        conv = self.act(self.bn(conv))
        return conv


class Encoder32(nn.Module):
    def __init__(self, input_dim, output_dim):
        super(Encoder32, self).__init__()
        self.conv_block1 = ConvBlock(in_channels=input_dim, out_channels=4, k=5)
        self.conv_block2 = ConvBlock(in_channels=4, out_channels=8)
        self.conv_block3 = ConvBlock(in_channels=8, out_channels=output_dim)

    def forward(self, x):
        x = self.conv_block1(x)
        x = self.conv_block2(x)
        x = self.conv_block3(x)
        return x

class SupConLoss(nn.Module):
    """Supervised Contrastive Learning: https://arxiv.org/pdf/2004.11362.pdf.
    It also supports the unsupervised contrastive loss in SimCLR"""
    def __init__(self, temperature=0.07, contrast_mode='all',
                 base_temperature=0.07):
        super(SupConLoss, self).__init__()
        self.temperature = temperature
        self.contrast_mode = contrast_mode
        self.base_temperature = base_temperature

    def forward(self, features, labels=None, mask=None):
        """Compute loss for model. If both `labels` and `mask` are None,
        it degenerates to SimCLR unsupervised loss:
        https://arxiv.org/pdf/2002.05709.pdf

        Args:
            features: hidden vector of shape [bsz, n_views, ...].
            labels: ground truth of shape [bsz].
            mask: contrastive mask of shape [bsz, bsz], mask_{i,j}=1 if sample j
                has the same class as sample i. Can be asymmetric.
        Returns:
            A loss scalar.
        """
        device = (torch.device('cuda')
                  if features.is_cuda
                  else torch.device('cpu'))

        if len(features.shape) < 3:
            raise ValueError('`features` needs to be [bsz, n_views, ...],'
                             'at least 3 dimensions are required')
        if len(features.shape) > 3:
            features = features.view(features.shape[0], features.shape[1], -1)

        batch_size = features.shape[0]
        if labels is not None and mask is not None:
            raise ValueError('Cannot define both `labels` and `mask`')
        elif labels is None and mask is None:
            mask = torch.eye(batch_size, dtype=torch.float32).to(device)
        elif labels is not None:
            labels = labels.contiguous().view(-1, 1)
            if labels.shape[0] != batch_size:
                raise ValueError('Num of labels does not match num of features')
            mask = torch.eq(labels, labels.T).float().to(device)
        else:
            mask = mask.float().to(device)

        contrast_count = features.shape[1]
        contrast_feature = torch.cat(torch.unbind(features, dim=1), dim=0)
        if self.contrast_mode == 'one':
            anchor_feature = features[:, 0]
            anchor_count = 1
        elif self.contrast_mode == 'all':
            anchor_feature = contrast_feature
            anchor_count = contrast_count
        else:
            raise ValueError('Unknown mode: {}'.format(self.contrast_mode))

        # compute logits
        anchor_dot_contrast = torch.div(
            torch.matmul(anchor_feature, contrast_feature.T),
            self.temperature)
        # for numerical stability
        logits_max, _ = torch.max(anchor_dot_contrast, dim=1, keepdim=True)
        logits = anchor_dot_contrast - logits_max.detach()

        # tile mask
        mask = mask.repeat(anchor_count, contrast_count)
        # mask-out self-contrast cases
        logits_mask = torch.scatter(
            torch.ones_like(mask),
            1,
            torch.arange(batch_size * anchor_count).view(-1, 1).to(device),
            0
        )
        mask = mask * logits_mask

        # compute log_prob
        exp_logits = torch.exp(logits) * logits_mask
        log_prob = logits - torch.log(exp_logits.sum(1, keepdim=True))

        # compute mean of log-likelihood over positive
        # modified to handle edge cases when there is no positive pair
        # for an anchor point.
        # Edge case e.g.:-
        # features of shape: [4,1,...]
        # labels:            [0,1,1,2]
        # loss before mean:  [nan, ..., ..., nan]
        mask_pos_pairs = mask.sum(1)
        mask_pos_pairs = torch.where(mask_pos_pairs < 1e-6, 1, mask_pos_pairs)
        mean_log_prob_pos = (mask * log_prob).sum(1) / mask_pos_pairs

        # loss
        loss = - (self.temperature / self.base_temperature) * mean_log_prob_pos
        loss = loss.view(anchor_count, batch_size).mean()

        return loss

import torch.nn.functional as F
def contrastive_loss(x1, x2, f_bank, temperature=0.07):
    """
    计算 InfoNCE 对比学习损失。

    Args:
        x1: Tensor, shape [B, D]，当前 batch 的第一组视图
        x2: Tensor, shape [B, D]，当前 batch 的第二组视图
        f_bank: Tensor, shape [N, D]，memory bank 中采样的特征
        temperature: float, 温度系数

    Returns:
        loss: Tensor，对比损失标量
    """
    x1 = F.normalize(x1, dim=-1)
    x2 = F.normalize(x2, dim=-1)
    f_bank = F.normalize(f_bank, dim=-1)

    B, D = x1.shape

    # 正对：x1 与 x2
    pos_sim = torch.sum(x1 * x2, dim=-1, keepdim=True)  # [B, 1]

    # 负对：x1 与 f_bank、x2 与 f_bank
    neg_sim_x1 = torch.matmul(x1, f_bank.T)  # [B, N]
    neg_sim_x2 = torch.matmul(x2, f_bank.T)  # [B, N]

    # 拼接正负对相似度
    logits_x1 = torch.cat([pos_sim, neg_sim_x1], dim=1)  # [B, 1+N]
    logits_x2 = torch.cat([pos_sim, neg_sim_x2], dim=1)  # [B, 1+N]

    # 应用温度缩放
    logits_x1 /= temperature
    logits_x2 /= temperature

    # 对比学习的标签，正样本在第0个位置
    labels = torch.zeros(B, dtype=torch.long, device=x1.device)

    # 使用 cross entropy 计算损失
    loss_x1 = F.cross_entropy(logits_x1, labels)
    loss_x2 = F.cross_entropy(logits_x2, labels)

    # 最终损失取平均
    loss = (loss_x1 + loss_x2) * 0.5
    return loss

class Encoder128(nn.Module):
    def __init__(self, input_dim, output_dim):
        super(Encoder128, self).__init__()
        self.conv_block1 = ConvBlock(in_channels=input_dim, out_channels=4, k=5)
        self.conv_block2 = ConvBlock(in_channels=4, out_channels=8)
        self.conv_block3 = ConvBlock(in_channels=8, out_channels=16)
        self.conv_block4 = ConvBlock(in_channels=16, out_channels=32)
        self.conv_block5 = ConvBlock(in_channels=32, out_channels=64)
        self.conv_block6 = ConvBlock(in_channels=64, out_channels=128)

    def forward(self, x):
        shape = x.shape
        x = self.conv_block1(x)
        x = self.conv_block2(x)
        x = self.conv_block3(x)
        x = self.conv_block4(x)
        x = self.conv_block5(x)
        x = self.conv_block6(x)
        x = x.view(shape[0], -1)
        return x




class Decoder32(nn.Module):
    def __init__(self, input_dim, output_dim):
        super(Decoder32, self).__init__()
        self.de_conv1 = DeConvBlock(in_channels=input_dim, out_channels=8, output_padding=(1,1))
        self.de_conv2 = DeConvBlock(in_channels=8, out_channels=4, output_padding=(0,0))
        self.de_conv3 = DeConvBlock(in_channels=4, out_channels=output_dim, output_padding=(1,1), k=5, act=nn.Sigmoid())

    def forward(self, x):
        x = self.de_conv1(x)
        x = self.de_conv2(x)
        x = self.de_conv3(x)
        return x

class Decoder128(nn.Module):
    def __init__(self, input_dim, output_dim):
        super(Decoder128, self).__init__()
        self.de_conv = nn.Sequential(
            nn.ConvTranspose2d(in_channels=128, out_channels=64, kernel_size=4, stride=2, padding=1),
            nn.GELU(),

            nn.ConvTranspose2d(in_channels=64, out_channels=32, kernel_size=4, stride=2, padding=1),
            nn.GELU(),

            nn.ConvTranspose2d(in_channels=32, out_channels=16, kernel_size=4, stride=2, padding=1),
            nn.GELU(),

            nn.ConvTranspose2d(in_channels=16, out_channels=8, kernel_size=4, stride=2, padding=1),
            nn.GELU(),

            nn.ConvTranspose2d(in_channels=8, out_channels=4, kernel_size=4, stride=2, padding=1),
            nn.GELU(),

            nn.ConvTranspose2d(in_channels=4, out_channels=1, kernel_size=4, stride=2, padding=1),
            nn.Sigmoid()  # 用于将输出归一化到 [0, 1]
        )

    def forward(self, x):
        x = self.de_conv(x)
        return x



class SelfExpression(nn.Module):
    def __init__(self, n_samples):
        super(SelfExpression, self).__init__()
        self.cof = nn.Parameter(1.0e-8 * torch.ones(n_samples, n_samples, dtype=torch.float32), requires_grad=True)
        self.n_samples = n_samples

    def forward(self, z):
        # z = latent.reshape(self.n_samples, -1)
        cof = self.cof - torch.diag(torch.diag(self.cof))
        z_c = torch.matmul(cof, z)
        # latent_re = z_c.reshape(latent.shape)
        return cof, z_c

# class SelfExpression(nn.Module):
#     def __init__(self, n_samples):
#         super(SelfExpression, self).__init__()
#         self.cof = nn.Parameter(1.0e-8 * torch.ones(n_samples, n_samples, dtype=torch.float32), requires_grad=True)
#         self.n_samples = n_samples
#
#     def forward(self, f):
#         z = f.reshape(-1, self.n_samples)
#         cof = self.cof - torch.diag(torch.diag(self.cof))
#         z_c = torch.matmul(z, cof)
#         f_c = z_c.reshape(f.shape)
#         # return self.cof, f_c
#         return cof, f_c


class AutoEncoder32(nn.Module):
    def __init__(self, batch_size, n_all, ft=False, template=None, channel=1, dim=256):
        super(AutoEncoder32, self).__init__()
        self.ft = ft
        self.batch_size = batch_size
        self.n = n_all
        self.feature_list = torch.empty(0, dim)
        self.template = template

        self.encoder = Encoder32(input_dim=channel, output_dim=16)
                
        self.fc = SelfExpression(n_all)

        self.decoder = Decoder32(input_dim=16, output_dim=channel)

    def forward(self, x, index=None):
        z = self.encoder(x)     # (n, c, d, d)
        shape = z.shape
        # if self.template is not None:
        #     z_shape = z.shape
        #     differences = torch.abs(z.view(self.batch_size, 1, -1).unsqueeze(-1) - self.template)
        #     nearest_indices = torch.argmin(differences, dim=-1)
        #     z = self.template[nearest_indices].view(z_shape)
        # if self.ft is True, we reconstruct data by using after self-expressive, or use without self-expressive
        if self.ft:
            z = z.reshape(shape[0], -1)     # (n, D)
            self.feature_list[index] = z
            c, z_hat_all = self.fc(self.feature_list)
            z_hat = z_hat_all[index]
            x_hat = self.decoder(z_hat.reshape(shape))
            return x_hat, z, z_hat, c
        else:
            x_hat = self.decoder(z)
            return x_hat


class CLRN18(nn.Module):
    def __init__(self, batch_size, n_all, rn18, ft=False, dim=512, m=0):
        super(CLRN18, self).__init__()
        self.ft = ft
        self.batch_size = batch_size
        self.n = n_all
        self.m = m
        self.feature_list = torch.empty(0, dim)

        self.encoder = rn18

        self.fc = SelfExpression(n_all)

    def forward(self, x, index=None, se=False, replace=False):
        # se: whether self-expression is activated
        z = self.encoder(x)  # (n, d)
        shape = z.shape
        if se:
            if replace:
                self.feature_list[index] = self.m*self.feature_list[index] + (1-self.m)*z
                c, z_hat_all = self.fc(self.feature_list)
                z_hat = z_hat_all[index]
                return z, z_hat, c
            else:
                z_all = self.feature_list
                z_all[index] = z
                c, z_hat_all = self.fc(z_all)
                z_hat = z_hat_all[index]
                return z, z_hat, c
        else:
            f = self.encoder(x)
            return f

class CLSERN18(nn.Module):
    def __init__(self, batch_size, n_all, rn50, ft=False, dim=512, dim2=[256, 128]):
        super(CLSERN18, self).__init__()
        self.ft = ft
        self.batch_size = batch_size
        self.n = n_all
        self.feature_list = torch.empty(0, dim)
        self.hidden_list = torch.empty(0, dim2[-1])

        self.encoder = rn50

        self.mlp = nn.Sequential()
        self.make_projection(dim, dim2)

    def make_projection(self, input, dims):
        if dims is not None:
            for i in range(len(dims)):
                if i == 0:
                    self.projection.append(nn.Linear(input, dims[i]))
                    self.projection.append(nn.ReLU())
                else:
                    self.projection.append(nn.Linear(dims[i-1], dims[i]))

    def forward(self, x, index=None, se=False, replace=False):
        z = self.encoder(x)  # (n, d)
        shape = z.shape
        # if self.ft is True, we reconstruct data by using after self-expressive, or use without self-expressive
        if se:
            if replace:
                self.feature_list[index] = z
                c, z_hat_all = self.fc(self.feature_list)
                z_hat = z_hat_all[index]
                return z, z_hat, c
            else:
                z_all = self.feature_list
                z_all[index] = z
                c, z_hat_all = self.fc(z_all)
                z_hat = z_hat_all[index]
                return z, z_hat, c
        else:
            f = self.encoder(x)
            return f


class AutoEncoder128(nn.Module):
    def __init__(self, batch_size, n_all, ft=False, template=None, channel=1, dim=256):
        super(AutoEncoder128, self).__init__()
        self.ft = ft
        self.batch_size = batch_size
        self.n = n_all
        self.feature_list = torch.empty(0, dim)
        self.template = template

        self.encoder = Encoder128(input_dim=channel, output_dim=16)

        self.fc = SelfExpression(n_all)

        self.decoder = Decoder128(input_dim=16, output_dim=channel)

    def forward(self, x, index=None):
        z = self.encoder(x)  # (n, c, d, d)
        shape = z.shape
        if self.ft:
            z = z.reshape(shape[0], -1)  # (n, D)
            self.feature_list[index] = z
            c, z_hat_all = self.fc(self.feature_list)
            z_hat = z_hat_all[index]
            x_hat = self.decoder(z_hat.reshape(shape))
            return x_hat, z, z_hat, c
        else:
            x_hat = self.decoder(z)
            return x_hat

from torchvision import transforms
import torchvision

class DecoderRN18(nn.Module):
    def __init__(self):
        super(DecoderRN18, self).__init__()

        # 初始全连接层（可选，可以不用）
        self.fc = nn.Linear(512, 512 * 4 * 4)  # 将512维向量扩展为512x4x4的特征图

        # 上采样路径
        self.decoder = nn.Sequential(
            # 输入: 512x4x4
            nn.ConvTranspose2d(512, 256, kernel_size=4, stride=2, padding=1),  # 输出: 256x8x8
            nn.BatchNorm2d(256),
            nn.ReLU(),

            nn.ConvTranspose2d(256, 128, kernel_size=4, stride=2, padding=1),  # 输出: 128x16x16
            nn.BatchNorm2d(128),
            nn.ReLU(),

            nn.ConvTranspose2d(128, 64, kernel_size=4, stride=2, padding=1),  # 输出: 64x32x32
            nn.BatchNorm2d(64),
            nn.ReLU(),

            nn.ConvTranspose2d(64, 32, kernel_size=4, stride=2, padding=1),  # 输出: 32x64x64
            nn.BatchNorm2d(32),
            nn.ReLU(),

            nn.ConvTranspose2d(32, 3, kernel_size=4, stride=2, padding=1),  # 输出: 3x128x128
            nn.Tanh()  # 用Sigmoid将像素值压缩到[0,1]范围
        )

    def forward(self, x):
        # x的形状: (batch_size, 512)
        x = x.view(-1, 512)
        x = self.fc(x)  # 输出: (batch_size, 512*4*4)
        x = x.view(-1, 512, 4, 4)  # 重塑为(batch_size, 512, 4, 4)
        x = self.decoder(x)  # 输出: (batch_size, 3, 128, 128)
        return x


class AutoEncoderRN18(AutoEncoder32):
    def __init__(self, bs, n, ft=False, template=None, dim=16):
        super(AutoEncoderRN18, self).__init__(bs, n, ft=ft, template=template, dim=dim)

        resnet = torchvision.models.resnet18(pretrained=True)
        self.encoder = nn.Sequential(*list(resnet.children())[:-2],
                                     nn.AdaptiveAvgPool2d((1, 1)),
                                     )

        self.decoder = DecoderRN18()

class AutoEncodercoil20(AutoEncoder32):
    def __init__(self, bs, n, ft=False, template=None, dim=16):
        super(AutoEncodercoil20, self).__init__(bs, n, ft=ft, template=template, dim=dim)

        self.encoder = nn.Sequential(nn.Conv2d(1, 15, kernel_size=3, stride=2, padding=1),
                                     nn.ReLU()
                                     )

        self.decoder = nn.Sequential(nn.ConvTranspose2d(15, 1, kernel_size=3, stride=2, padding=1, output_padding=1),
                                     nn.ReLU()
                                     )


def sample_negatives(memory_bank, y_hat, batch_indices, M):
    negatives = []
    for i in batch_indices:
        cur_label = y_hat[i]
        mask = y_hat != cur_label
        neg_samples = memory_bank[mask]  # [N_neg, D]

        if len(neg_samples) >= M:
            idx = torch.randint(0, len(neg_samples), (M,))
            sampled = neg_samples[idx]
        else:
            repeat_times = (M + len(neg_samples) - 1) // len(neg_samples)
            sampled = neg_samples.repeat(repeat_times, 1)[:M]

        negatives.append(sampled)
    return torch.stack(negatives)  # [B, M, D]


from info_nce import InfoNCE, info_nce

class Trainer():
    def __init__(self, n_all, ae,
                 alpha, dim, ro,
                 a, b,
                 device=torch.device('cuda'),
                 weight_decay=0.00,
                 show_res=10):
        self.device = device
        self.weight_decay = weight_decay
        self.alpha = alpha
        self.dim = dim
        self.ro = ro
        self.a = a
        self.b = b
        self.n_all = n_all
        self.show_res = show_res
        self.ae = ae

    def collect_features(self, data_loader, cl=False, hidden=False):
        self.ae.feature_list = self.ae.feature_list.to(self.device)

        with torch.no_grad():
            for x, _ in tqdm(data_loader):
                if cl:
                    x = x[0].to(self.device)
                else:
                    x = x.to(self.device)
                features = self.ae.encoder(x)
                self.ae.feature_list = torch.cat([self.ae.feature_list,
                                                  features.reshape(x.shape[0], -1).detach()], dim=0)
                if hidden:
                    h = self.ae.mlp(features)
                    self.ae.hidden_list = torch.cat([self.ae.hidden_list,
                                                  h.reshape(x.shape[0], -1).detach()], dim=0)

    def train_fc(self, data_loader, epochs, lr=1e-3, reduction='mean'):
        optimizer = torch.optim.AdamW(self.ae.parameters(), lr=lr, weight_decay=self.weight_decay)
        loss_values = []
        acc_list = []
        nmi_list = []
        label = np.array([], dtype=np.int32)

        for _, y in data_loader:
            label = np.concatenate((label, np.array(y, dtype=np.int32)))

        epoch_iter = tqdm(range(epochs))
        for epoch in epoch_iter:
            z = self.ae.feature_list
            c, z_hat = self.ae.fc(z)
            if reduction=='mean':
                loss_expr = torch.mean(torch.pow(z - z_hat, 2.0))
                loss_reg = torch.mean(torch.pow(c, 2.0))
            else:
                loss_expr = torch.sum(torch.pow(z - z_hat, 2.0))
                loss_reg = torch.sum(torch.pow(c, 2.0))

            loss = self.a * loss_expr + self.b * loss_reg
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            if self.ae.ft == True:
                if (epoch + 1) % self.show_res == 0:
                    Coef = thrC(c.detach().cpu().numpy(), self.alpha)
                    y_hat, L = post_proC(Coef, label.max()+1, self.dim, self.ro)
                    missrate_x = err_rate(label, y_hat)
                    acc_x = 1 - missrate_x
                    nmi = normalized_mutual_info_score(label, y_hat)
                    acc_list.append(acc_x)
                    nmi_list.append(nmi)
                    print("epoch: %d" % epoch, "nmi: %.4f" % nmi, "accuracy: %.4f" % acc_x)

                epoch_iter.set_description(f"# Epoch {epoch}, train_loss: {loss.item():.4f}, "
                                           f"loss_expr: {loss_expr.item():.4f}, "
                                           f"loss_reg: {loss_reg.item():.4f}")

                loss_values.append(loss.item())

    def train(self, data_loader, epochs, lr=1e-3, reduction='mean', save_dir=None):
        optimizer = torch.optim.AdamW(self.ae.parameters(), lr=lr, weight_decay=self.weight_decay)
        loss_values = []
        acc_max = 0
        label = np.array([], dtype=np.int32)

        for _, y in data_loader:
            label = np.concatenate((label, np.array(y, dtype=np.int32)))

        epoch_iter = tqdm(range(epochs))
        for epoch in epoch_iter:
            for i, (x, _) in enumerate(data_loader):
                x = x.to(self.device)
                index = torch.arange(0, x.shape[0]) + self.ae.batch_size * i

                if self.ae.ft == False:
                    x_hat = self.ae(x)
                    loss = torch.mean(torch.pow(x - x_hat, 2.0))

                    epoch_iter.set_description(f"# Epoch {epoch}, train_loss: {loss.item():.4f}")

                    loss_values.append(loss.item())


                elif self.ae.ft == True:
                    x_hat, z, z_hat, c = self.ae(x, index)
                    if reduction=='mean':
                        loss_recon = torch.mean(torch.pow(x - x_hat, 2.0))
                        loss_expr = torch.mean(torch.pow(z - z_hat, 2.0))
                        loss_reg = torch.mean(torch.pow(c, 2.0))
                    else:
                        loss_recon = torch.sum(torch.pow(x - x_hat, 2.0))
                        loss_expr = torch.sum(torch.pow(z - z_hat, 2.0))
                        loss_reg = torch.sum(torch.pow(c, 2.0))
                    if self.ae.template is not None:    # without recon
                        loss = self.a * loss_expr + self.b * loss_reg
                    else:
                        loss = loss_recon + self.a * loss_expr + self.b * loss_reg
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
                self.ae.feature_list = self.ae.feature_list.detach()

            if self.ae.ft == True:
                if (epoch + 1) % self.show_res == 0:
                    Coef = thrC(c.detach().cpu().numpy(), self.alpha)
                    y_hat, L = post_proC(Coef, label.max()+1, self.dim, self.ro)
                    missrate_x = err_rate(label, y_hat)
                    acc_x = 1 - missrate_x
                    nmi = normalized_mutual_info_score(label, y_hat)
                    print("epoch: %d" % epoch, "nmi: %.4f" % nmi, "accuracy: %.4f" % acc_x)

                    if acc_x > acc_max:
                        acc_max = acc_x
                        if save_dir is not None:
                            torch.save(self.ae.state_dict(), save_dir)      # single gpu training

                epoch_iter.set_description(f"# Epoch {epoch}, train_loss: {loss.item():.4f}, "
                                           f"loss_recon: {loss_recon.item():.4f}, "
                                           f"loss_expr: {loss_expr.item():.4f}, "
                                           f"loss_reg: {loss_reg.item():.4f}")

                loss_values.append(loss.item())

    def CLtrain(self, data_loader, epochs, lr=1e-3, t=0.07, save_dir=None, M=None, optim='adam'):
        optimizer = torch.optim.AdamW(self.ae.parameters(), lr=lr, weight_decay=self.weight_decay) if optim == 'adam' \
            else torch.optim.SGD(self.ae.parameters(), lr=lr, weight_decay=self.weight_decay)
        criterion = InfoNCE(negative_mode='paired', temperature=t) if M is not None else InfoNCE(negative_mode='unpaired', temperature=t)
        loss_values = []
        acc_list = []
        acc_max = 0
        label = np.array([], dtype=np.int32)

        for _, y in data_loader:
            label = np.concatenate((label, np.array(y, dtype=np.int32)))

        if M is not None:
            c = self.ae.fc.cof - torch.diag(torch.diag(self.ae.fc.cof))
            Coef = thrC(c.detach().cpu().numpy(), self.alpha)
            y_hat, _ = post_proC(Coef, label.max() + 1, self.dim, self.ro)
            print("labels generated")

        epoch_iter = tqdm(range(epochs))
        for epoch in epoch_iter:
            batch_loss = 0
            batch_num = 0
            for i, (x, _) in enumerate(data_loader):
                x[0] = x[0].to(self.device)
                x[1] = x[1].to(self.device)
                # bsz = x.shape[0]
                index = torch.arange(0, x[0].shape[0]) + self.ae.batch_size * i

                # f2, f2_hat, _ = self.ae(x[1], index, se=True, replace=False)
                if self.ae.ft==True:
                    f1, f1_hat, c = self.ae(x[0], index, se=True, replace=True)
                    f2 = self.ae(x[1])

                    # negative pairs
                    if M is None:
                        mask = torch.ones(self.ae.n, dtype=torch.bool)
                        mask[index] = False
                        f_bank = self.ae.feature_list[mask]
                    else:
                        f_bank = sample_negatives(self.ae.feature_list, y_hat, index, M)

                    loss_recon = criterion(f1_hat, f2, f_bank)

                    loss_expr = torch.mean(torch.pow(f1 - f1_hat, 2.0))
                    loss_reg = torch.mean(torch.pow(c, 2.0))

                    loss = loss_recon + self.a * loss_expr + self.b * loss_reg

                    batch_loss += loss.item()
                    batch_num += 1

                else:
                    f1 = self.ae(x[0])
                    f2 = self.ae(x[1])

                    mask = torch.ones(self.ae.n, dtype=torch.bool)
                    mask[index] = False
                    f_bank = self.ae.feature_list[mask]

                    loss_recon = criterion(f1, f2, f_bank)

                    loss = loss_recon

                    self.ae.feature_list[index] = f1

                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
                self.ae.feature_list = self.ae.feature_list.detach()

            if self.ae.ft == True:
                if (epoch + 1) % self.show_res == 0:
                    Coef = thrC(c.detach().cpu().numpy(), self.alpha)
                    y_hat, L = post_proC(Coef, label.max()+1, self.dim, self.ro)
                    missrate_x = err_rate(label, y_hat)
                    acc_x = 1 - missrate_x
                    nmi = normalized_mutual_info_score(label, y_hat)
                    print("epoch: %d" % epoch, "nmi: %.4f" % nmi, "accuracy: %.4f" % acc_x)
                    acc_list.append(acc_x)

                    if acc_x > acc_max:
                        acc_max = acc_x
                        if save_dir is not None:
                            torch.save(self.ae.state_dict(), save_dir)      # single gpu training


                epoch_iter.set_description(f"# Epoch {epoch}, train_loss: {loss.item():.4f}, "
                                           f"loss_rl: {loss_recon.item():.4f}, "
                                           f"loss_expr: {loss_expr.item():.4f}, "
                                           f"loss_reg: {loss_reg.item():.4f}")

                loss_values.append(batch_loss/batch_num)

            else:
                epoch_iter.set_description(f"# Epoch {epoch}, train_loss: {loss.item():.4f}, "
                                           f"loss_rl: {loss_recon.item():.4f}, "
                                          )

                loss_values.append(loss.item())

        return loss_values, acc_list





