import torch
import torch.nn as nn
import matplotlib.pyplot as plt
from metric import thrC, post_proC, err_rate, rand_index_score, f1_score
from sklearn.metrics.cluster import normalized_mutual_info_score
from tqdm import tqdm
import numpy as np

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





