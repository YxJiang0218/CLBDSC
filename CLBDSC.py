from utils import *
import torch
import torchvision

dataset = 'orl'     # orl or coil100

bs=128 if dataset == 'orl' else 256
dataloader, n, alpha, dim, ro, t, M, optim = config(dataset, bs)
device = torch.device('cuda')

# initialize model
en = torchvision.models.resnet18(pretrained=True)

if dataset == 'orl':
    en.fc = nn.Linear(512, 10572)
    en.load_state_dict(torch.load('face/resnet18_face112.pth'), strict=True)
en.fc = nn.Identity()
model = CLRN18(batch_size=bs, n_all=n, ft=False, rn18=en, dim=512, m=0)
model.to(device)

# training
model.ft = True
trainer = Trainer(n_all=n, ae=model,
                   alpha=alpha, dim=dim, ro=ro,
                 a=1, b=1, device=device, weight_decay=0.00, show_res=20)
trainer.collect_features(dataloader, cl=True)   # set cl=True for CLBDSC

trainer.train_fc(dataloader, 100, lr=1e-4)  # train SE layer first
trainer.CLtrain(dataloader, 300, lr=bs/n*1e-3, t=t, \
                save_dir='./pretrain/orl/CLBDSC_bs128_M250_t02_sgd_sf_rn18.pt', M=M, optim=optim)
