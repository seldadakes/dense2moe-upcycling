"""Dense -> MoE dönüşümü (sparse upcycling).

Seçilen her decoder katmanındaki FFN (mlp) bloğu E kopyaya (uzman) çoğaltılır ve
önüne bir router eklenir. Top-k ağırlıkları toplamı 1'e normalize edildiği ve
uzmanlar başlangıçta aynı olduğu için, dönüşümden hemen sonra MoE modeli dense
modelle aynı çıktıyı verir.
"""
import copy

import torch
import torch.nn as nn
import torch.nn.functional as F


class UpcycledMoE(nn.Module):
    def __init__(self, dense_mlp, hidden_size, num_experts=4, top_k=2, router_std=0.02):
        super().__init__()
        assert 1 <= top_k <= num_experts
        self.num_experts = num_experts
        self.top_k = top_k
        # 1) uzmanlar: orijinal FFN'in birebir kopyaları
        self.experts = nn.ModuleList([copy.deepcopy(dense_mlp) for _ in range(num_experts)])
        # 2) router: sıfırdan, küçük rastgele ağırlıklarla
        ref = next(dense_mlp.parameters())
        self.router = nn.Linear(hidden_size, num_experts, bias=False).to(ref.device, ref.dtype)
        nn.init.normal_(self.router.weight, std=router_std)

        self.aux_loss = None          # yük dengeleme kaybı (her forward'da güncellenir)
        self.record_routing = False   # True ise seçilen uzmanlar saklanır (analiz için)
        self.last_topi = None

    def forward(self, x):
        shape = x.shape                                    # [B, T, H]
        h = x.reshape(-1, shape[-1])                       # [N, H]  N = B*T token
        probs = self.router(h).float().softmax(dim=-1)     # [N, E]
        topw, topi = probs.topk(self.top_k, dim=-1)        # [N, k]
        if self.top_k == 1:
            topw = topw / topw.detach()   # değer 1, ama router'a gradyan akar (straight-through)
        else:
            topw = topw / topw.sum(dim=-1, keepdim=True)   # ağırlıkların toplamı = 1

        out = torch.zeros_like(h)
        for e, expert in enumerate(self.experts):
            sel = (topi == e)                              # hangi token'lar bu uzmanı seçti
            rows = sel.any(dim=-1).nonzero(as_tuple=True)[0]
            if rows.numel() == 0:
                continue
            w = (topw * sel).sum(dim=-1)[rows].unsqueeze(-1)
            out.index_add_(0, rows, (expert(h[rows]).float() * w).to(out.dtype))

        # Switch Transformer yük dengeleme kaybı: E * sum_i f_i * P_i  (eşit dağılımda 1)
        f = F.one_hot(topi, self.num_experts).sum(dim=1).float().mean(dim=0) / self.top_k
        P = probs.mean(dim=0)
        self.aux_loss = self.num_experts * (f * P).sum()

        if self.record_routing:
            self.last_topi = topi.reshape(*shape[:-1], self.top_k).detach().cpu()
        return out.reshape(shape)


def decoder_layers(model):
    m = model
    while not hasattr(m, "layers"):
        m = m.base_model if hasattr(m, "base_model") and m.base_model is not m else m.model
    return m.layers


def upcycle(model, num_experts=4, top_k=2, layers=None):
    """layers=None -> tüm katmanlar; aksi halde katman indeksleri listesi."""
    dl = decoder_layers(model)
    idx = list(range(len(dl))) if layers is None else list(layers)
    for i in idx:
        dl[i].mlp = UpcycledMoE(dl[i].mlp, model.config.hidden_size, num_experts, top_k)
    return idx


def moe_modules(model):
    return [m for m in model.modules() if isinstance(m, UpcycledMoE)]


def aux_loss(model):
    """Tüm MoE katmanlarının yük dengeleme kaybının ortalaması."""
    return torch.stack([m.aux_loss for m in moe_modules(model)]).mean()


def count_params(model):
    """toplam / token başına aktif / eğitilen parametre (LoRA hariç temel ağırlıklar)."""
    total = sum(p.numel() for n, p in model.named_parameters() if "lora_" not in n)
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    inactive = 0
    for m in moe_modules(model):
        per_expert = sum(p.numel() for n, p in m.experts[0].named_parameters() if "lora_" not in n)
        inactive += (m.num_experts - m.top_k) * per_expert
    return {"total": total, "active": total - inactive, "trainable": trainable}


@torch.no_grad()
def routing_stats(model, tok, data, encode_fn, bs=32):
    """Her MoE katmanında, her uzmanın kaç token tarafından 1. tercih olarak
    seçildiğini sayar (padding token'ları hariç). Dönüş: [katman][uzman] oranları."""
    mods = moe_modules(model)
    counts = torch.zeros(len(mods), mods[0].num_experts)
    was_training = model.training
    model.eval()
    for m in mods:
        m.record_routing = True
    for i in range(0, len(data), bs):
        ids, mask, pos = encode_fn(tok, data[i:i + bs])
        model(input_ids=ids, attention_mask=mask, position_ids=pos)
        valid = mask.bool().cpu()
        for li, m in enumerate(mods):
            top1 = m.last_topi[..., 0][valid]
            counts[li] += torch.bincount(top1, minlength=m.num_experts).float()
    for m in mods:
        m.record_routing = False
        m.last_topi = None
    model.train(was_training)
    return (counts / counts.sum(dim=1, keepdim=True)).tolist()
