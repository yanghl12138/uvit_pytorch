from uvit import UViT, build_uvit_base
import warnings
warnings.filterwarnings("ignore")
import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import transforms
from torchvision.datasets import MNIST, ImageNet
from torch.utils.data import DataLoader
from pytorch_lightning.strategies import DDPStrategy
import pytorch_lightning as L
from pytorch_lightning.callbacks import ModelCheckpoint

torch.set_float32_matmul_precision('medium')
torch.set_float32_matmul_precision('medium')
SEED = 42
torch.manual_seed(SEED)
torch.cuda.manual_seed_all(SEED)


class UViT_Classifier(nn.Module):
    def __init__(self, uvit: UViT, num_classes: int):
        super(UViT_Classifier, self).__init__()
        self.uvit = uvit
        self.act = nn.PReLU()
        # self.fc1 = nn.Linear(uvit.in_chans * uvit.hw[0] * uvit.hw[1], num_classes * 2)
        self.avgpool = nn.AdaptiveAvgPool2d((1, 1))
        
        
        # self.fc3 = nn.Linear(num_classes * 4, num_classes)
        self.num_classes = num_classes
        self.linears = nn.ModuleList(
            [nn.Linear(uvit.embed_dim , num_classes * 2),
            nn.Linear(num_classes * 2, num_classes * 4),
            nn.Linear(num_classes * 4, num_classes * 2)
            ]
        )
        self.fc = nn.Linear(num_classes * 2, num_classes)

    def forward(self, x, target=None): 
        x = self.uvit(x)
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


class IMAGENET(L.LightningModule):
    def __init__(self, img_size: int = 224, lr: float = 5e-5, weight_decay: float = 1e-5):
        super(IMAGENET, self).__init__()
        num_classes = 1000
        uvit = build_uvit_base(img_size=img_size, attn_drop=0.0, mlp_drop=0.0)
        self.classifier = UViT_Classifier(uvit, num_classes)
        self.lr = lr
        self.weight_decay = weight_decay
        
        self.train_transforms = transforms.Compose([
            transforms.RandomHorizontalFlip(0.1),
            transforms.RandomVerticalFlip(0.1),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
            transforms.Resize((img_size, img_size)),
            
        ])
        
        self.val_transforms = transforms.Compose([
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
            transforms.Resize((img_size, img_size)),
            
        ])
        self.train_batch_size = 72
        self.val_batch_size = 64
        
        self.training_step_outputs = []
        
        # self.automatic_optimization = False
        
    
    def training_step(self, batch, batch_idx):
        x, y = batch
        lr = self.optimizers(False).param_groups[0]['lr']
        self.log('lr', self.optimizers(False).param_groups[0]['lr'], prog_bar=True, rank_zero_only=True)
        
        # sch = self.lr_scheduler_step()
        
        # opt = self.optimizers()
        # opt.zero_grad()
        y_hat, loss = self.classifier(x, target=y)
        self.training_step_outputs.append(loss)
        
        # self.log('train_loss', loss, prog_bar=True)
        # loss.backward()
        # opt.step()
        # sch.step()
        return loss
    
    def on_train_epoch_end(self):
        # do something with all training_step outputs, for example:
        epoch_mean = torch.stack(self.training_step_outputs).mean()
        self.log("train/loss", epoch_mean, prog_bar=True, sync_dist=True)
        # free up the memory
        self.training_step_outputs.clear()
    
    def configure_optimizers(self):
        optimizer = torch.optim.AdamW(self.parameters(), lr=self.lr, weight_decay=self.weight_decay)
        lr_scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, eta_min=self.lr * 1e-2, T_max=50)
        return {
            "optimizer": optimizer,
            "lr_scheduler": lr_scheduler,
        }
    
    # def lr_schedulers(self):
    #     lr_scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(self.optimizers(False), T_max=30)
    #     return lr_scheduler
    
    


    def validation_step(self, batch, batch_idx):
        x, y = batch
        y_hat = self.classifier(x)
        loss = F.cross_entropy(y_hat, y)
        self.log('val/loss', loss, sync_dist=True)
        acc1, acc5 = accuracy(y_hat, y, topk=(1, 5))
        self.log('val/acc1', acc1, prog_bar=True, sync_dist=True)
        self.log('val/acc5', acc5, prog_bar=True, sync_dist=True)
        
        torch.cuda.empty_cache()
    
    def train_dataloader(self):
        train_dataset = ImageNet(root='/home/shared/imagenet', split='train', transform=self.train_transforms)
        return DataLoader(train_dataset, batch_size=self.train_batch_size, shuffle=True, num_workers=8)
    
    def val_dataloader(self):
        val_dataset = ImageNet(root='/home/shared/imagenet', split='val', transform=self.val_transforms)
        return DataLoader(val_dataset, batch_size=self.val_batch_size, shuffle=False, num_workers=8)

if __name__ == '__main__':
    ckpt_callback = ModelCheckpoint(monitor="val/acc1", dirpath="./imagenet_results", filename="best", save_top_k=5, mode="max")
    ckpt_callback_last = ModelCheckpoint(dirpath="./mnist_demo", filename="last", save_top_k=1)
    model = IMAGENET()
    
    strategy = DDPStrategy(find_unused_parameters=False, static_graph=True)
    trainer = L.Trainer(max_epochs=-1, devices=[2, 3, 4, 5, 6, 7], precision="bf16-mixed", strategy=strategy,
                        callbacks=[ckpt_callback, ckpt_callback_last], default_root_dir="./imagenet_results", log_every_n_steps=50)
    trainer.fit(model)
    # trainer.validate(model, ckpt_path='imagenet_results/best-v6.ckpt')