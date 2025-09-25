import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np

class FocalLoss(nn.Module):
    def __init__(self, gamma=2, alpha=None, num_classes=None, reduction='mean'):
        """
        Focal Loss 实现
        Args:
            gamma: 难易样本调节参数 gamma >= 0。默认2，RetinaNet论文中常用此值:cite[4]。
            alpha: 类别权重。可以是列表（为每个类别指定权重）或浮点数（二分类时背景类的权重）:cite[4]。
            num_classes: 类别数量（多分类时需要指定）
            reduction: 损失计算方式：'mean', 'sum' 或 'none'
        """
        super(FocalLoss, self).__init__()
        self.gamma = gamma
        self.reduction = reduction
        
        # 处理 alpha：支持按类别指定权重或使用单一数值
        if isinstance(alpha, (list, np.ndarray)):
            assert len(alpha) == num_classes, "Alpha list length must match number of classes"
            self.alpha = torch.Tensor(alpha)
        elif isinstance(alpha, float):
            # 对于二分类或多分类中的特定设置
            if num_classes is None:
                # 二分类情况：alpha 应用于正类:cite[8]
                self.alpha = torch.tensor([1 - alpha, alpha])
            else:
                # 多分类情况：创建一个所有类别的权重张量
                # 这里是一个示例性分配，实际应根据你的数据集调整
                self.alpha = torch.ones(num_classes) * (1 - alpha)
                self.alpha[0] = alpha  # 假设第0类是背景类或特定类
        else:
            self.alpha = None
        
        if self.alpha is not None:
            self.alpha = self.alpha.view(-1, 1)  #  reshape以便后续广播操作

    def forward(self, inputs, targets):
        """
        前向传播计算损失
        Args:
            inputs: 模型预测输出 (未经过softmax或sigmoid)，形状为 [B, C] 或 [B, C, ...]
            targets: 真实标签，形状为 [B] 或 [B, ...] (与inputs形状匹配，但不含通道维度C)
        """
        # 处理多分类情况
        if inputs.dim() > 2:
            inputs = inputs.view(inputs.size(0), inputs.size(1), -1)  # [B, C, D1, D2,...] -> [B, C, M]
            inputs = inputs.transpose(1, 2)  # [B, C, M] -> [B, M, C]
            inputs = inputs.contiguous().view(-1, inputs.size(-1))  # [B, M, C] -> [B*M, C]
        
        targets = targets.view(-1, 1)  # [B, ...] -> [B*M, 1]
        
        # 计算交叉熵损失
        ce_loss = F.cross_entropy(inputs, targets.squeeze(), reduction='none')  # [B*M]
        pt = torch.exp(-ce_loss)  # 计算pt = p_t，即模型预测真实类的概率:cite[1]:cite[2]
        
        # 计算Focal Loss
        focal_loss = (1 - pt) ** self.gamma * ce_loss  # Focal Loss的核心计算:cite[1]:cite[2]
        
        # 应用alpha权重（如果提供了alpha）
        if self.alpha is not None:
            # 将alpha移动到正确的设备上
            if self.alpha.device != inputs.device:
                self.alpha = self.alpha.to(inputs.device)
            # 为每个目标选择对应的alpha权重
            alpha_t = self.alpha[targets.data.view(-1)]  # [B*M, 1] -> [B*M]
            focal_loss = alpha_t.view(-1) * focal_loss  # 应用类别权重
        
        # 根据reduction参数返回最终损失
        if self.reduction == 'mean':
            return focal_loss.mean()
        elif self.reduction == 'sum':
            return focal_loss.sum()
        else:
            return focal_loss

if __name__ == '__main__':
    y_hat = torch.tensor([[0.1, 0.9], [0.8, 0.2], [0.4, 0.6]])
    y = torch.tensor([1, 0, 1])
    criterion = FocalLoss(gamma=2, alpha=0.25, num_classes=2, reduction='mean')
    loss = criterion(y_hat, y)
    print(loss)