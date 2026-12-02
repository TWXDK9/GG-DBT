import torch
from torch import nn


class DualBranchTransformer(nn.Module):
    def __init__(self, surface_input_dim=7, profile_input_dim=31, emb_dim=66,
                 trans_layers=3, num_heads=6, fc_hidden=256, out_dim=31,
                 dropout_rate=0.1):
        super().__init__()

        # 海表变量分支
        self.surface_embed = nn.Linear(surface_input_dim, emb_dim)
        encoder_layer1 = nn.TransformerEncoderLayer(
            d_model=emb_dim, nhead=num_heads, batch_first=True
        )
        self.surface_encoder = nn.TransformerEncoder(encoder_layer1, num_layers=trans_layers)

        # 气候态温度剖面分支
        self.profile_embed = nn.Linear(1, emb_dim)
        encoder_layer2 = nn.TransformerEncoderLayer(
            d_model=emb_dim, nhead=num_heads, batch_first=True
        )
        self.profile_encoder = nn.TransformerEncoder(encoder_layer2, num_layers=trans_layers)

        concat_dim = 2 * emb_dim + profile_input_dim
        self.fc1 = nn.Linear(concat_dim, fc_hidden)
        self.fc2 = nn.Linear(fc_hidden, out_dim)
        self.fc3 = nn.Linear(out_dim, fc_hidden)
        self.fc4 = nn.Linear(fc_hidden, out_dim)
        self.bn1 = nn.BatchNorm1d(fc_hidden)
        self.bn2 = nn.BatchNorm1d(out_dim)
        self.bn3 = nn.BatchNorm1d(fc_hidden)
        self.dropout = nn.Dropout(dropout_rate)
        self.act = nn.LeakyReLU()

        for layer in (self.fc1, self.fc2, self.fc3):
            nn.init.kaiming_normal_(layer.weight, nonlinearity="leaky_relu")
            nn.init.zeros_(layer.bias)
        nn.init.kaiming_normal_(self.fc4.weight, nonlinearity="linear")
        nn.init.zeros_(self.fc4.bias)

    def forward(self, surface_vars, profile_mean):
        """默认输入形状为 [B, 7] 和 [B, 31]，输出形状为 [B, 31]。"""
        x_surface = self.surface_embed(surface_vars).unsqueeze(1)
        x_surface = self.surface_encoder(x_surface).squeeze(1)

        x_profile = self.profile_embed(profile_mean.unsqueeze(-1))
        x_profile = self.profile_encoder(x_profile).mean(dim=1)

        concat_feat = torch.cat([x_surface, x_profile, profile_mean], dim=1)
        x = self.dropout(self.act(self.bn1(self.fc1(concat_feat))))
        x = self.dropout(self.act(self.bn2(self.fc2(x))))
        x = self.act(self.bn3(self.fc3(x + profile_mean)))
        return self.fc4(x)
