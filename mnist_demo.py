from uvit import UViT, build_uvit_base
import warnings
warnings.filterwarnings("ignore")
import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import transforms
from torchvision.datasets import MNIST, ImageNet
from torch.utils.data import DataLoader
import pytorch_lightning as L
from pytorch_lightning.callbacks import ModelCheckpoint

torch.set_float32_matmul_precision('medium')
SEED = 42
torch.manual_seed(SEED)
torch.cuda.manual_seed_all(SEED)


class UViT_Classifier(nn.Module):
    def __init__(self, uvit: UViT, num_classes: int):
        super(UViT_Classifier, self).__init__()
        self.uvit = uvit
        self.act = nn.PReLU(init=0.01)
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

class MNIST_DEMO(L.LightningModule):
    def __init__(self):
        super(MNIST_DEMO, self).__init__()
        img_size = 112
        uvit = UViT(img_size=img_size, patch=8, in_chans=1, embed_dim=222) #  layers_config=[(0.5, 8), (1, 4), (1, 2)],
        self.model = UViT_Classifier(uvit, num_classes=10)
        self.transform = transforms.Compose([
            transforms.ToTensor(),
            transforms.Normalize((0.1307,), (0.3081,)),
            transforms.Resize((img_size, img_size))
        ])
        self.lr = 5e-5
        self.training_step_outputs = []
        
    def training_step(self, batch, batch_idx):
        self.log('lr', self.optimizers(False).param_groups[0]['lr'], prog_bar=True, rank_zero_only=True)
        x, y = batch
        y_hat = self.model(x)
        loss = F.cross_entropy(y_hat, y)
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
        lr_scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, eta_min=self.lr * 1e-1, T_max=50)
        return {
            "optimizer": optimizer,
            "lr_scheduler": lr_scheduler,
        }

    def train_dataloader(self):
        transform = self.transform
        train_dataset = MNIST(root='/home/shared/mnist', train=True, download=True, transform=transform)
        return DataLoader(train_dataset, batch_size=256, shuffle=True)

    def val_dataloader(self):
        transform = self.transform
        val_dataset = MNIST(root='/home/shared/mnist', train=False, download=True, transform=transform)
        return DataLoader(val_dataset, batch_size=256, shuffle=False)
    
    def test_dataloader(self):
        transform = self.transform
        val_dataset = MNIST(root='/home/shared/mnist', train=False, download=True, transform=transform)
        return DataLoader(val_dataset, batch_size=128, shuffle=False)
    
    def validation_step(self, batch, batch_idx):
        x, y = batch
        y_hat = self.model(x)
        loss = F.cross_entropy(y_hat, y)
        self.log("val/loss", loss)
        y_hat = y_hat.argmax(dim=1)
        acc = (y_hat == y).sum() / len(y)
        self.log("val/acc", acc, prog_bar=True)
        
    
    def test_step(self, batch, batch_idx):
        x, y = batch
        y_hat = self.model(x)
        loss = F.cross_entropy(y_hat, y)
        self.log("test/loss", loss)
        y_hat = y_hat.argmax(dim=1)
        acc = (y_hat == y).sum() / len(y)
        self.log("test/acc", acc, reduce_fx="mean")
    

def mnist_demo():
    ckpt_callback_best = ModelCheckpoint(monitor="val/acc", dirpath="./mnist_demo", filename="best", save_top_k=1, mode="max")
    ckpt_callback_last = ModelCheckpoint(dirpath="./mnist_demo", filename="last", save_top_k=1)
    
    demo = MNIST_DEMO()
    trainer = L.Trainer(devices=[0, 1,2,3,4,5,6,7] ,max_epochs=-1, log_every_n_steps=30, default_root_dir="./mnist_demo", callbacks=[ckpt_callback_best, ckpt_callback_last], precision="bf16-mixed")
    trainer.fit(demo)
    # trainer.test(demo)

if __name__ == '__main__':
    mnist_demo()

