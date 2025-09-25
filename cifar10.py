from uvit import UViT, build_uvit_base
import warnings
warnings.filterwarnings("ignore")
import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import transforms
from torchvision.datasets import MNIST, ImageNet, CIFAR10
from torch.utils.data import DataLoader
import pytorch_lightning as L
from pytorch_lightning.callbacks import ModelCheckpoint
from pytorch_lightning.strategies import DDPStrategy
import torch.utils.data.distributed as dist
from torch.utils.data.distributed import DistributedSampler
import os
from focal_loss import FocalLoss

torch.set_float32_matmul_precision('medium')
SEED = 42
torch.manual_seed(SEED)
torch.cuda.manual_seed_all(SEED)


def accuracy(output, target, topk=(1, 5)):
    """
    计算Top-k准确率
    
    参数:
        output: 模型输出logits (batch_size, num_classes)
        target: 真实标签 (batch_size,)
        topk: 元组，指定要计算的top-k指标，如(1,5)
    
    返回:
        top-k准确率列表，顺序与topk参数一致
    """
    maxk = max(topk)  # 计算最大的k值
    batch_size = target.size(0)

    # 获取概率最大的前maxk个预测结果
    _, pred = output.topk(maxk, 1, True, True)  # 返回(values, indices)
    pred = pred.t()  # 转置为(maxk, batch_size)形状

    # 将真实标签扩展为与预测结果相同的形状以便比较
    target_expanded = target.view(1, -1).expand_as(pred)

    # 检查真实标签是否在前k个预测中
    correct = pred.eq(target_expanded)

    res = []
    for k in topk:
        # 计算前k个预测中的正确数
        correct_k = correct[:k].reshape(-1).float().sum(0)
        acc = correct_k.mul_(100.0 / batch_size)  # 转换为百分比
        res.append(acc.item())
    
    return res




class UViT_Classifier(nn.Module):
    def __init__(self, uvit: UViT, num_classes: int):
        super(UViT_Classifier, self).__init__()
        self.uvit = uvit
        self.act = nn.PReLU(init=0.01)
        self.avgpool = nn.AdaptiveAvgPool2d((1, 1))
        
        self.num_classes = num_classes
        self.linears = nn.ModuleList(
            [nn.Linear(uvit.embed_dim , num_classes * 2),
            nn.Linear(num_classes * 2, num_classes * 4),
            nn.Linear(num_classes * 4, num_classes * 2)
            ]
        )
        self.fc = nn.Linear(num_classes * 2, num_classes)

    def forward(self, x, target=None): 
        x, _ = self.uvit(x)
        x = self.avgpool(x)
        x = torch.flatten(x, 1)

        for fc in self.linears:
            x = self.act(fc(x))
        x = self.fc(x)
        x = F.softmax(x, dim=1)
        if target is not None:
            loss = F.cross_entropy(x, target)
            return x, loss
        return x

class UViT_Classifier_CLS(nn.Module):
    def __init__(self, uvit: UViT, num_classes: int):
        super(UViT_Classifier_CLS, self).__init__()
        self.uvit = uvit
        self.cls_token = nn.Parameter(torch.zeros(1, 1, uvit.embed_dim))
        
        self.linears = nn.ModuleList(
            [nn.Linear(uvit.embed_dim , num_classes * 2),
            nn.Linear(num_classes * 2, num_classes * 4),
            nn.Linear(num_classes * 4, num_classes * 2)
            ]
        )
        self.act = nn.PReLU(init=0.01)
        self.fc = nn.Linear(num_classes * 2, num_classes)

    def forward(self, x, target=None): 
        x, cls_token = self.uvit(x, self.cls_token)
        B = cls_token.shape[0]
        cls_token = cls_token.reshape(B, -1)
        for fc in self.linears:
            cls_token = self.act(fc(cls_token))
        cls_token = self.fc(cls_token)
        cls_token = F.softmax(cls_token, dim=1)
        if target is not None:
            loss = F.cross_entropy(cls_token, target)
            return cls_token, loss
        return cls_token
        

class DEMO(L.LightningModule):
    def __init__(self):
        super(DEMO, self).__init__()
        img_size = 64
        uvit = UViT(img_size=img_size, patch=8, in_chans=3, embed_dim=384, learnable_pos_embed=True, mid_pos_embed=True, 
                    attn_drop=0.1, mlp_drop=0.01) #  layers_config=[(0.5, 8), (1, 4), (1, 2)],
        self.model = UViT_Classifier_CLS(uvit, num_classes=10)
        self.train_transform = transforms.Compose([
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
            transforms.Resize((img_size, img_size)),
            # transforms.RandomHorizontalFlip(0.1),
            # transforms.RandomVerticalFlip(0.1),
        ])
        self.val_transform = transforms.Compose([
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
            transforms.Resize((img_size, img_size))
        ])
        self.lr = 1e-4
        self.training_step_outputs = []
        self.loss = FocalLoss(gamma=1.5, alpha=0.25, num_classes=10, reduction='mean')
        
    def training_step(self, batch, batch_idx):
        self.log('lr', self.optimizers(False).param_groups[0]['lr'], prog_bar=True, rank_zero_only=True)
        x, y = batch
        y_hat = self.model(x)
        loss = self.loss(y_hat, y)
        
        with torch.no_grad():
            y_hat = y_hat.argmax(dim=1)
            acc = (y_hat == y).sum() / len(y)
            self.training_step_outputs.append((loss, acc))
        return loss
    
    def on_train_epoch_end(self):
        # do something with all training_step outputs, for example:
        epoch_loss_mean = torch.stack([loss for loss, _ in  self.training_step_outputs]).mean()
        epoch_acc_mean = torch.stack([acc for _, acc in  self.training_step_outputs]).mean()
        self.log("train/loss", epoch_loss_mean, on_epoch=True, prog_bar=True)
        self.log("train/acc", epoch_acc_mean, on_epoch=True, prog_bar=True)
        # free up the memory
        self.training_step_outputs.clear()

    def configure_optimizers(self):
        optimizer = torch.optim.AdamW(self.parameters(), lr=self.lr)
        lr_scheduler = torch.optim.lr_scheduler.CosineAnnealingWarmRestarts(optimizer, eta_min=self.lr * 1e-1, T_0=10, T_mult=2)
        return {
            "optimizer": optimizer,
            "lr_scheduler": lr_scheduler,
        }

    def train_dataloader(self):
        transform = self.train_transform
        train_dataset = CIFAR10(root='/home/shared/CIFAR10', train=True, download=True, transform=transform)
        return DataLoader(train_dataset, batch_size=512, shuffle=True)

    def val_dataloader(self):
        transform = self.train_transform
        val_dataset = CIFAR10(root='/home/shared/CIFAR10', train=False, download=True, transform=transform)
        return DataLoader(val_dataset, batch_size=256, shuffle=False)
    
    def test_dataloader(self):
        transform = self.val_transform
        val_dataset = MNIST(root='/home/shared/mnist', train=False, download=True, transform=transform)
        return DataLoader(val_dataset, batch_size=128, shuffle=False)
    
    def validation_step(self, batch, batch_idx):
        x, y = batch
        y_hat = self.model(x)
        loss = F.cross_entropy(y_hat, y)
        self.log("val/loss", loss)
        acc1, acc5 = accuracy(y_hat, y, topk=(1, 5))
        self.log("val/acc1", acc1, prog_bar=True)
        self.log("val/acc5", acc5, prog_bar=True)
        
    
    def test_step(self, batch, batch_idx):
        x, y = batch
        y_hat = self.model(x)
        loss = F.cross_entropy(y_hat, y)
        self.log("test/loss", loss)
        y_hat = y_hat.argmax(dim=1)
        acc = (y_hat == y).sum() / len(y)
        self.log("test/acc", acc, reduce_fx="mean")
    

def mnist_demo():
    ckpt_callback_best = ModelCheckpoint(monitor="val/acc1", dirpath="./cifar10", filename="best", save_top_k=1, mode="max")
    ckpt_callback_last = ModelCheckpoint(dirpath="./cifar10", filename="last", save_top_k=1)
    
    demo = DEMO()
    # strategy = DDPStrategy(find_unused_parameters=False, static_graph=True)
    trainer = L.Trainer(devices=[4, 5, 6, 7], max_epochs=-1, log_every_n_steps=30, default_root_dir="./cifar10", callbacks=[ckpt_callback_best, ckpt_callback_last], precision="bf16-mixed")
    trainer.fit(demo)
    # trainer.test(demo)

if __name__ == '__main__':
    mnist_demo()

