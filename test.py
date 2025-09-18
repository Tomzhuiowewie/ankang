import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.nn import TransformerDecoderLayer
import math
from typing import Optional

# 1. 稀疏 MoE 层
class SparseMoELayer(nn.Module):
    def __init__(self, d_model, num_experts, top_k=2, aux_loss_weight=0.01):
        super().__init__()
        self.num_experts = num_experts
        self.top_k = top_k
        self.aux_loss_weight = aux_loss_weight

        # 专家网络（MLP）
        self.experts = nn.ModuleList([
            nn.Sequential(
                nn.Linear(d_model, d_model * 4),
                nn.ReLU(),
                nn.Linear(d_model * 4, d_model)
            ) for _ in range(num_experts)
        ])

        # 门控网络
        self.gate = nn.Linear(d_model, num_experts)

    def forward(self, x):
        B, S, D = x.shape
        gate_logits = self.gate(x)  # (B, S, E)
        gate_probs = F.softmax(gate_logits, dim=-1)

        # Top-k gating
        top_k_probs, top_k_indices = torch.topk(gate_probs, self.top_k, dim=-1)  # (B, S, k)
        top_k_probs = top_k_probs / top_k_probs.sum(dim=-1, keepdim=True)  # 归一化

        # 所有专家输出 (B, S, D, E)
        expert_outputs = torch.stack([expert(x) for expert in self.experts], dim=-1)

        # gather + einsum 实现高效加权
        gathered = torch.gather(expert_outputs, -1, top_k_indices.unsqueeze(2).expand(B, S, D, self.top_k))
        output = torch.einsum("bsk,bsdk->bsd", top_k_probs, gathered)

        # 负载均衡损失
        if self.training:
            # importance: 每个专家被 softmax 分配的平均概率
            importance = gate_probs.sum(dim=(0, 1))  # (E,)

            # load: 每个专家实际被 top-k 选中的次数
            one_hot_assign = F.one_hot(top_k_indices, num_classes=self.num_experts).float()  # (B, S, k, E)
            load = one_hot_assign.sum(dim=(0, 1, 2))  # (E,)

            # 归一化
            importance = importance / importance.sum()
            load = load / load.sum()

            # Switch Transformer 风格的负载均衡损失
            aux_loss = self.aux_loss_weight * self.num_experts * torch.sum(importance * load)
            return output, aux_loss

        return output

# 2. 嵌入层 + 位置编码
class TokenAndPositionEmbedding(nn.Module):
    def __init__(self, vocab_size, d_model, max_len=512):
        super().__init__()
        self.token_emb = nn.Embedding(vocab_size, d_model)
        self.pos_emb = nn.Embedding(max_len, d_model)

    def forward(self, x):
        positions = torch.arange(0, x.size(1), device=x.device).unsqueeze(0)
        return self.token_emb(x) + self.pos_emb(positions)

# 3. Transformer Decoder Block with MoE
class DecoderBlock(nn.Module):
    def __init__(self, d_model, nhead, num_experts, top_k, dropout=0.1):
        super().__init__()
        self.self_attn_layer = TransformerDecoderLayer(d_model, nhead, dim_feedforward=d_model*4, dropout=dropout)
        self.moe_layer = SparseMoELayer(d_model, num_experts, top_k)

    def forward(self, x, tgt_mask=None):
        x = self.self_attn_layer(x, x, tgt_mask=tgt_mask)
        x, aux_loss = self.moe_layer(x)
        return x, aux_loss

# 4. 完整的 MoE 模型
class MoEModel(nn.Module):
    def __init__(self, vocab_size, d_model=512, nhead=8, num_layers=6, num_experts=8, top_k=2):
        super().__init__()
        self.embedding = TokenAndPositionEmbedding(vocab_size, d_model)
        self.layers = nn.ModuleList([
            DecoderBlock(d_model, nhead, num_experts, top_k) for _ in range(num_layers)
        ])
        self.norm = nn.LayerNorm(d_model)
        self.output_head = nn.Linear(d_model, vocab_size)

    def forward(self, x, tgt_mask: Optional[torch.Tensor] = None):
        x = self.embedding(x)
        aux_losses = []
        for layer in self.layers:
            x, aux_loss = layer(x, tgt_mask)
            aux_losses.append(aux_loss)
        x = self.norm(x)
        logits = self.output_head(x)
        total_aux_loss = torch.stack(aux_losses).mean() if self.training else 0
        return logits, total_aux_loss

# 5. 训练流程示例
def train():
    vocab_size = 10000
    d_model = 256
    num_experts = 4
    top_k = 2
    batch_size = 32
    seq_len = 100
    epochs = 10

    model = MoEModel(vocab_size, d_model, num_experts=num_experts, top_k=top_k)
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-4)
    loss_fn = nn.CrossEntropyLoss()

    for epoch in range(epochs):
        inputs = torch.randint(0, vocab_size, (batch_size, seq_len))
        targets = torch.randint(0, vocab_size, (batch_size, seq_len))

        logits, aux_loss = model(inputs)
        loss = loss_fn(logits.view(-1, vocab_size), targets.reshape(-1)) + aux_loss

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        print(f"Epoch {epoch}, Loss: {loss.item():.4f}, Aux Loss: {aux_loss.item():.4f}")

# 6. 推理函数
def generate(model, tokenizer, prompt, max_len=50):
    model.eval()
    tokens = tokenizer.encode(prompt)
    for _ in range(max_len):
        inputs = torch.tensor(tokens).unsqueeze(0)
        with torch.no_grad():
            logits, _ = model(inputs)
        next_token = torch.argmax(logits[0, -1]).item()
        tokens.append(next_token)
        if next_token == tokenizer.eos_token_id:
            break
    return tokenizer.decode(tokens)

if __name__ == "__main__":
    train()