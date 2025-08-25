import torch
import torch.nn as nn
import torch.nn.functional as F

from position_coding import position_embedding_sine

class Swish(nn.Module):
    def __init__(self, init_beta: float = 1.0, requires_grad: bool = True):
        super().__init__()
        self.beta = nn.Parameter(torch.tensor(init_beta), requires_grad=requires_grad)
    
    def forward(self, x):
        return x * F.sigmoid(x * self.beta)


def window_partition(x, H, W, win):
    B, N, C = x.shape
    assert N == H * W
    x = x.reshape(B, H, W, C)
    
    pad_h = (win - H % win) % win
    pad_w = (win - W % win) % win
    if pad_h > 0 or pad_w > 0:
        x = F.pad(x, (0, 0, 0, pad_w, 0, pad_h))
    
    Hp, Wp = x.shape[1], x.shape[2]
    x = x.view(B, Hp // win, win, Wp // win, win, C)
    x = x.permute(0, 1, 3, 2, 4, 5).reshape(-1, win * win, C)
    return x, Hp, Wp


def window_reverse(x, Hp, Wp, win, B):
    C = x.shape[-1]
    x = x.view(B, Hp // win, Wp // win, win, win, C).permute(0, 1, 3, 2, 4, 5)
    x = x.reshape(B, Hp, Wp, C)
    return x

class MLP(nn.Module):
    def __init__(self, dim, hidden, drop=0.0):
        super().__init__()
        self.fc1 = nn.Linear(dim, hidden)
        self.act = nn.PReLU()
        self.fc2 = nn.Linear(hidden, dim)
        self.drop = nn.Dropout(drop)

    def forward(self, x):
        x = self.act(self.fc1(x)); x = self.drop(x)
        x = self.fc2(x); x = self.drop(x)
        return x

class TransformerBlock(nn.Module):
    def __init__(self, dim=384, heads=6, mlp_ratio=4.0, attn_drop=0.0 ,mlp_drop=0.0):
        super().__init__()
        self.norm1 = nn.LayerNorm(dim)
        self.attn = nn.MultiheadAttention(dim, heads, dropout=attn_drop, batch_first=True)
        self.norm2 = nn.LayerNorm(dim)
        self.mlp = MLP(dim, int(dim * mlp_ratio), mlp_drop)

    def forward(self, x):
        identity = x
        x = self.norm1(x)
        x, _ = self.attn(x, x, x, need_weights=False)
        x += identity
        identity = x
        x = self.norm2(x)
        x = self.mlp(x)
        return x + identity

class UViTLayer(nn.Module):
    def __init__ (self, depth, win, hw, dim=384, heads=6, mlp_ratio=4.0, attn_drop=0.0, mlp_drop=0.0):
        super().__init__()
        self.blocks = nn.Sequential(*[TransformerBlock(dim, heads, mlp_ratio, attn_drop, mlp_drop) for _ in range(depth)])
        self.win = win
        self.H, self.W = hw

    def forward(self, x, addition_token: torch.Tensor = None):
        B, N, C = x.shape
        H, W = self.H, self.W
        assert N == H * W
        if self.win >= max(self.H, self.W):
            
            if addition_token is not None:
                addition_token_size = addition_token.size(1)
                x = torch.cat([addition_token, x], dim=1)
            
            x = self.blocks(x)
            
            if addition_token is not None:
                addition_token = x[:, :addition_token_size, :]
                x = x[:, addition_token_size:, :]
                addition_token = addition_token.mean(dim=1, keepdim=True)
        else:
            x, Hp, Wp = window_partition(x, H, W, self.win)
            
            if addition_token is not None:
                addition_token_size = addition_token.size(1)
                x = torch.cat([addition_token, x], dim=1)
            
            x = self.blocks(x)
            
            if addition_token is not None:
                addition_token = x[:, :addition_token_size, :]
                x = x[:, addition_token_size:, :]
            
            x = window_reverse(x, Hp, Wp, self.win, B)
            # x = x[:, :H, :W, :].contiguous()
            x = x[:, :H, :W, :]
            x = x.view(B, H * W, C)
        return x, addition_token

class UViTEncoder(nn.Module):
    def __init__ (self, hw, layers_config: tuple = [(0.25, 14), (0.5, 2), (1, 2)], dim=384, heads=6, mlp_ratio=4.0, attn_drop=0.0, mlp_drop=0.0):
        super().__init__()
        self.layers = nn.ModuleList()
        self.layers_config = layers_config
        for i, (scale, depth) in enumerate(layers_config):
            win = max(hw[0], hw[1]) * scale
            win = int(win)
            self.layers.add_module(f"layer{i}_{int(scale*100)}", UViTLayer(depth, win, hw, dim, heads, mlp_ratio, attn_drop, mlp_drop))
    
    def forward(self, x, addition_token: torch.Tensor = None):
        B, _, C = x.shape
        _, N_add, _ = addition_token.shape
        for layer, (scale, _) in zip(self.layers, self.layers_config):
            patch_size = int(1 / scale ** 2)
            addition_token = addition_token.unsqueeze(1).repeat(1, patch_size, 1, 1) # [B, patch_size, N, C]
            addition_token = addition_token.reshape(B * patch_size, N_add, C) # [B * patch_size, N, C]
            x, addition_token = layer(x, addition_token=addition_token)
            addition_token = addition_token.reshape(B, patch_size, N_add, C) # [B, patch_size, N, C]
            addition_token = addition_token.mean(dim=1, keepdim=True) # [B, 1, N, C]
            addition_token = addition_token.reshape(B, N_add, C) # [B, N, C]
        return x, addition_token
    
    def reset_win(hw):
        scales = []
        for scale, depth in self.layers_config:
            scales.extend([scale] * depth)
        for scale, layer in zip(scales, self.layers):
            win = max(hw[0], hw[1]) * scale
            win = int(win)
            layer.win = win
        
    
class PatchEmbed(nn.Module):
    def __init__(self, patch_size=8, in_chans=3, embed_dim=384):
        super().__init__()
        self.proj = nn.Conv2d(in_chans, embed_dim, kernel_size=patch_size, stride=patch_size)
        self.bn = nn.BatchNorm2d(embed_dim)
        self.embed_dim = embed_dim

    def forward(self, x):
        x = self.proj(x)               # B,C,H',W'
        x = self.bn(x)                 # B,C,H',W'
        # tokens = x.flatten(2).transpose(1, 2)  # B,N',C
        return x

class CBA(nn.Module):
    def __init__(self, in_chans, out_chans, kernel_size=3, stride=1, padding=1, bias=False):
        super().__init__()
        self.conv = nn.Conv2d(in_chans, out_chans, kernel_size, stride, padding, bias=bias)
        self.bn = nn.BatchNorm2d(out_chans)
        self.act = nn.ReLU()

    def forward(self, x):
        x = self.conv(x)
        x = self.bn(x)
        x = self.act(x)
        return x

class ConvPatchEmbed(nn.Module):
    def __init__(self, patch_size=8, in_chans=3, embed_dim=384):
        super().__init__()
        is_2_n = lambda x: (x ^ (x & -x)) == 0
        assert is_2_n(patch_size)
        n = 0
        while patch_size > 1:
            patch_size //= 2
            n += 1
        channel_list = [in_chans]
        base_channel = embed_dim // 2
        for _ in range(n):
            channel_list.append(base_channel)
            base_channel *= 2
        self.conv_layers = nn.ModuleList()
        for i in range(n):
            self.conv_layers.add_module(f"conv{i}", CBA(channel_list[i], channel_list[i+1], kernel_size=3, stride=2, padding=1))
        self.proj = nn.Conv2d(channel_list[-1], embed_dim, kernel_size=1, stride=1, padding=0)
    
    def forward(self, x):
        for conv in self.conv_layers:
            x = conv(x)
        x = self.proj(x)
        return x
    

class UViT(nn.Module):
    def __init__(self, img_size=896, patch=8, in_chans=3, 
                 embed_dim=384, layers_config: tuple = [(0.25, 14), (0.5, 2), (1, 2)], 
                 heads=6, mlp_ratio=4.0, attn_drop=0.0, mlp_drop=0.0):
        super().__init__()
        self.patch_embed = ConvPatchEmbed(patch, in_chans, embed_dim)
        if isinstance(img_size, list) or isinstance(img_size, tuple):
            assert img_size[0] % patch == 0 and img_size[1] % patch == 0
            H, W = img_size[0] // patch, img_size[1] // patch
        elif isinstance(img_size, int):
            assert img_size % patch == 0
            H = W = img_size // patch

        # self.pos_embed = nn.Parameter(torch.zeros(1, H*W, embed_dim))
        # nn.init.trunc_normal_(self.pos_embed, std=0.02)
        self.register_buffer("pos_embed", position_embedding_sine((H, W), embed_dim // 2, normalize=True))
        
        self.hw = hw = (H, W)
        self.encoder = UViTEncoder(hw, layers_config=layers_config, 
                                   dim=embed_dim, heads=heads, 
                                   mlp_ratio=mlp_ratio, 
                                   attn_drop=attn_drop, mlp_drop=mlp_drop)
        self.in_chans = in_chans
        self.embed_dim = embed_dim
        self._init_weights()

    def _init_weights(self):
        def _init(m):
            if isinstance(m, nn.Linear):
                nn.init.trunc_normal_(m.weight, std=0.02)
                if m.bias is not None: nn.init.zeros_(m.bias)
            elif isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode="fan_out")
                if m.bias is not None: nn.init.zeros_(m.bias)
            elif isinstance(m, nn.LayerNorm):
                nn.init.zeros_(m.bias); nn.init.ones_(m.weight)
        self.apply(_init)

    def forward(self, x: torch.Tensor, addition_token: torch.Tensor=None):
        B = x.size(0)
        H, W = self.hw # H // patch, W // patch
        x = self.patch_embed(x)  
        x = x + self.pos_embed
        x = x.flatten(2).transpose(1, 2) # B,N,C
        assert x.size(1) == H * W, "input feature has wrong size"
        
        if addition_token is not None:
            addition_token = addition_token.repeat(B, 1, 1)
        
        x, addition_token = self.encoder(x, addition_token=addition_token)  # B,N,C
        x = x.view(B, H, W, self.embed_dim).permute(0, 3, 1, 2).contiguous()  # B,N,H',W'
        # x = self.proj(x)  # B,C,H',W'
        return x, addition_token
    
    def reset_hw(self, img_size):
        if isinstance(img_size, list) or isinstance(img_size, tuple):
            assert img_size[0] % self.patch == 0 and img_size[1] % self.patch == 0
            H, W = img_size[0] // self.patch, img_size[1] // self.patch
        elif isinstance(img_size, int):
            assert img_size % self.patch == 0
            H = W = img_size // self.patch
        self.hw = hw = (H, W)
        self.encoder.reset_win(hw)

def build_uvit_base(img_size: int, attn_drop=0.0, mlp_drop=0.0):
    model = UViT(img_size=img_size,
                 embed_dim=384,
                 attn_drop=attn_drop, mlp_drop=mlp_drop)
    return model

if __name__ == "__main__":
    model = build_uvit_base(img_size=224, attn_drop=0.0, mlp_drop=0.0)
    cls_token = nn.Parameter(torch.zeros(1, 1, 384))
    x = torch.randn(4, 3, 224, 224)
    x, y = model(x, cls_token)
    print(x.shape, y.shape)