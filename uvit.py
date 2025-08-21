import torch
import torch.nn as nn
import torch.nn.functional as F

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
        self.act = nn.ReLU()
        self.fc2 = nn.Linear(hidden, dim)
        self.drop = nn.Dropout(drop)

    def forward(self, x):
        x = self.fc1(x); x = self.act(x); x = self.drop(x)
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
        x = self.norm2(x)
        x += identity
        x = self.mlp(x)
        return x

class UViTLayer(nn.Module):
    def __init__ (self, depth, win, hw, dim=384, heads=6, mlp_ratio=4.0, attn_drop=0.0, mlp_drop=0.0):
        super().__init__()
        self.blocks = nn.Sequential(*[TransformerBlock(dim, heads, mlp_ratio, attn_drop, mlp_drop) for _ in range(depth)])
        self.win = win
        self.H, self.W = hw

    def forward(self, x):
        B, N, C = x.shape
        H, W = self.H, self.W
        assert N == H * W
        if self.win >= max(self.H, self.W):
            x = self.blocks(x)
        else:
            x, Hp, Wp = window_partition(x, H, W, self.win)
            x = self.blocks(x)
            x = window_reverse(x, Hp, Wp, self.win, B)
            x = x[:, :H, :W, :].contiguous()
            x = x.view(B, H * W, C)
        return x

class UViTEncoder(nn.Module):
    def __init__ (self, hw, layers_config: tuple = [(0.25, 14), (0.5, 2), (1, 2)], dim=384, heads=6, mlp_ratio=4.0, attn_drop=0.0, mlp_drop=0.0):
        super().__init__()
        self.layers = nn.Sequential()
        for i, (scale, depth) in enumerate(layers_config):
            win = max(hw[0], hw[1]) * scale
            win = int(win)
            self.layers.add_module(f"layer{i}_{int(scale*100)}", UViTLayer(depth, win, hw, dim, heads, mlp_ratio, attn_drop, mlp_drop))
    
    def forward(self, x):
        return self.layers(x)
    
class PatchEmbed(nn.Module):
    def __init__(self, patch_size=8, in_chans=3, embed_dim=384):
        super().__init__()
        self.proj = nn.Conv2d(in_chans, embed_dim, kernel_size=patch_size, stride=patch_size)
        self.embed_dim = embed_dim

    def forward(self, x):
        x = self.proj(x)               # B,C,H',W'
        tokens = x.flatten(2).transpose(1, 2)  # B,N',C
        return tokens

class UViT(nn.Module):
    def __init__(self, img_size=896, patch=8, in_chans=3, 
                 embed_dim=384, layers_config: tuple = [(0.25, 14), (0.5, 2), (1, 2)], 
                 heads=6, mlp_ratio=4.0, attn_drop=0.0, mlp_drop=0.0):
        super().__init__()
        self.patch_embed = PatchEmbed(patch, in_chans, embed_dim)
        if isinstance(img_size, list) or isinstance(img_size, tuple):
            assert img_size[0] % patch == 0 and img_size[1] % patch == 0
            H, W = img_size[0] // patch, img_size[1] // patch
        elif isinstance(img_size, int):
            assert img_size % patch == 0
            H = W = img_size // patch

        self.pos_embed = nn.Parameter(torch.zeros(1, H*W, embed_dim))
        nn.init.trunc_normal_(self.pos_embed, std=0.02)
        
        self.hw = hw = (H, W)
        self.encoder = UViTEncoder(hw, layers_config=layers_config, 
                                   dim=embed_dim, heads=heads, 
                                   mlp_ratio=mlp_ratio, 
                                   attn_drop=attn_drop, mlp_drop=mlp_drop)
        self.embed_dim = embed_dim
        self.proj = nn.Conv2d(embed_dim, in_chans, kernel_size=1)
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

    def forward(self, x):
        B = x.size(0)
        H, W = self.hw # H // patch, W // patch
        x = self.patch_embed(x)  # B,N,C
        
        assert x.size(1) == H * W, "input feature has wrong size"
        x = x + self.pos_embed
        x = self.encoder(x)  # B,N,C
        x = x.view(B, H, W, self.embed_dim).permute(0, 3, 1, 2).contiguous()  # B,N,H',W'
        x = self.proj(x)  # B,C,H',W'
        return x
