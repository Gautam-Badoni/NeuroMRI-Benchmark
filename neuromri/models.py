import copy
import torch
import timm
from . import CLASSES

def build_model(cfg, pretrained=None):
    m = cfg["model"]
    requested = m["pretrained"] if pretrained is None else pretrained
    if m["name"] == "vit_convnext_fusion":
        from .hybrid import ViTConvNeXt
        return ViTConvNeXt(cfg, pretrained=requested)
    kwargs=dict(pretrained=requested,num_classes=len(CLASSES),
                drop_rate=m["drop_rate"],drop_path_rate=m["drop_path_rate"])
    # ConvNeXt accepts variable resolutions without the ViT constructor arg.
    if not m["name"].startswith("convnext_"):
        kwargs["img_size"]=cfg["data"]["image_size"]
    return timm.create_model(m["name"],**kwargs)

def build_optimizer(model, cfg, fused=False):
    t = cfg["train"]
    head = model.get_classifier()
    head_ids = {id(p) for p in head.parameters()}
    skip = model.no_weight_decay() if hasattr(model, "no_weight_decay") else set()
    groups = {}
    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue
        is_head = id(p) in head_ids
        decay = 0.0 if p.ndim <= 1 or name.endswith(".bias") or name in skip else t["weight_decay"]
        factor = t["head_lr_multiplier"] if is_head else 1.0
        if not is_head and cfg["model"]["name"] == "vit_convnext_fusion" and name.startswith("vit."):
            factor = cfg["model"]["hybrid"].get("vit_lr_multiplier",1.0)
        lr = t["lr"] * factor
        groups.setdefault((lr, decay), []).append(p)
    return torch.optim.AdamW([{"params": params, "lr": lr, "weight_decay": decay}
                              for (lr, decay), params in groups.items()], fused=fused)

class EMA:
    def __init__(self, model, decay):
        self.model = copy.deepcopy(model).eval()
        self.model.requires_grad_(False)
        self.decay = decay
        self.updates = 0
    @torch.no_grad()
    def update(self, model):
        self.updates += 1
        decay = min(self.decay, (1+self.updates)/(10+self.updates))
        for e, p in zip(self.model.parameters(), model.parameters()):
            e.lerp_(p.detach(), 1-decay)
        for e, p in zip(self.model.buffers(), model.buffers()):
            e.copy_(p)
