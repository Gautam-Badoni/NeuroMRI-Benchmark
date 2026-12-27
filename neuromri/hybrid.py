"""Two-stream ViT + ConvNeXt with optional convolutional block attention.

The source checkpoint must be a trusted local ViT checkpoint from the locked
training split. Evaluation/resume/smoke instantiate the model without loading
either external initialization source.
"""
from pathlib import Path
import hashlib

import numpy as np
import torch
from torch import nn
import timm
from timm.data import resolve_model_data_config
from . import CLASSES


class CBAM(nn.Module):
    """Channel attention followed by spatial attention on an NCHW feature map."""
    def __init__(self, channels, reduction=16, spatial_kernel=7):
        super().__init__()
        if reduction < 1 or spatial_kernel not in {3, 7}:
            raise ValueError("Invalid CBAM reduction or kernel")
        hidden=max(1,channels//reduction)
        self.channel_mlp=nn.Sequential(
            nn.Conv2d(channels,hidden,1,bias=False),
            nn.ReLU(inplace=False),
            nn.Conv2d(hidden,channels,1,bias=False),
        )
        self.spatial=nn.Conv2d(2,1,spatial_kernel,padding=spatial_kernel//2,bias=False)
    def forward(self,x):
        avg=x.mean(dim=(2,3),keepdim=True)
        mx=x.amax(dim=(2,3),keepdim=True)
        channel=(self.channel_mlp(avg)+self.channel_mlp(mx)).sigmoid()
        x=x*channel
        spatial=torch.cat((x.mean(dim=1,keepdim=True),x.amax(dim=1,keepdim=True)),dim=1)
        return x*self.spatial(spatial).sigmoid()


class FusionHead(nn.Module):
    def __init__(self,vit_dim,cnn_dim,with_cbam,reduction,hidden,dropout):
        super().__init__()
        self.cbam=CBAM(cnn_dim,reduction) if with_cbam else nn.Identity()
        self.vit_norm=nn.LayerNorm(vit_dim)
        self.cnn_norm=nn.LayerNorm(cnn_dim)
        self.classifier=nn.Sequential(
            nn.Linear(vit_dim+cnn_dim,hidden), nn.LayerNorm(hidden),
            nn.GELU(), nn.Dropout(dropout), nn.Linear(hidden,len(CLASSES))
        )
    def forward(self,vit_features,cnn_features):
        return self.classifier(torch.cat((self.vit_norm(vit_features),self.cnn_norm(cnn_features)),dim=-1))


def _norm_tensor(values):
    return torch.tensor(values,dtype=torch.float32).view(1,3,1,1)


def _source_vit(model,cfg,normalization):
    """Initialize backbone only; forbid different labels or split."""
    m=cfg["model"]
    h=m["hybrid"]
    source=Path(h["vit_checkpoint"])
    if not source.is_file():
        raise FileNotFoundError(f"ViT initialization checkpoint not found: {source}. Check path, or set vit_checkpoint: null for ImageNet initialization.")
    # Only load the user's own, trusted checkpoint. Never load arbitrary pickle.
    ck=torch.load(source,map_location="cpu",weights_only=False)
    if tuple(ck.get("classes",()))!=CLASSES:
        raise ValueError("ViT initialization checkpoint class mapping differs")
    old=ck["config"]
    if old["model"]["name"]!=h["vit_name"] or old["data"]["image_size"]!=cfg["data"]["image_size"]:
        raise ValueError("ViT initialization architecture or image size differs")
    digest=hashlib.sha256(Path(cfg["data"]["manifest"]).read_bytes()).hexdigest()
    if ck["manifest_sha256"]!=digest:
        raise ValueError("ViT initialization checkpoint did not use the identical locked dataset manifest")
    for field in ("mean","std"):
        if field not in old["data"] or not np.allclose(old["data"][field],normalization[field],rtol=0,atol=1e-7):
            raise ValueError(f"ViT checkpoint {field} does not match this hybrid's input normalization")
    state=dict(ck["model"])
    # This ViT version has a linear classifier named head; all other weights
    # must match exactly. No permissive partial loading.
    for key in ("head.weight","head.bias"):
        state.pop(key,None)
    model.load_state_dict(state,strict=True)
    print(f"Initialized ViT feature extractor from {source} (same manifest, classifier removed).",flush=True)


class ViTConvNeXt(nn.Module):
    def __init__(self,cfg,pretrained):
        super().__init__()
        m,h,d=cfg["model"],cfg["model"]["hybrid"],cfg["data"]
        if d["image_size"]!=224:
            raise ValueError("This hybrid profile expects 224-pixel inputs and a matching ViT checkpoint")
        source=h.get("vit_checkpoint")
        self.vit=timm.create_model(h["vit_name"],pretrained=bool(pretrained and not source),
                                   num_classes=0,img_size=224,drop_rate=m["drop_rate"],
                                   drop_path_rate=m["drop_path_rate"])
        # ConvNeXt does not take ViT's img_size constructor keyword.
        self.convnext=timm.create_model(h["convnext_name"],pretrained=bool(pretrained),
                                        num_classes=0,drop_rate=0.,
                                        drop_path_rate=m["drop_path_rate"])
        vn=resolve_model_data_config(self.vit)
        cn=resolve_model_data_config(self.convnext)
        # Use the saved input normalization for resume/eval; for new runs,
        # use the ViT default. The other branch sees its own expected statistics.
        vn["mean"]=tuple(d.get("mean",vn["mean"]))
        vn["std"]=tuple(d.get("std",vn["std"]))
        self.pretrained_cfg=dict(self.vit.pretrained_cfg)
        self.pretrained_cfg.update(input_size=(3,224,224),mean=vn["mean"],std=vn["std"])
        self.register_buffer("vit_mean",_norm_tensor(vn["mean"]))
        self.register_buffer("vit_std",_norm_tensor(vn["std"]))
        self.register_buffer("cnn_mean",_norm_tensor(cn["mean"]))
        self.register_buffer("cnn_std",_norm_tensor(cn["std"]))
        self.head=FusionHead(self.vit.num_features,self.convnext.num_features,
                             bool(h["cbam"]),int(h["cbam_reduction"]),
                             int(h["fusion_hidden"]),float(h["fusion_dropout"]))
        if pretrained and source:
            _source_vit(self.vit,cfg,vn)

    def get_classifier(self):
        # All newly initialized fusion/attention parameters get the head LR.
        return self.head

    def no_weight_decay(self):
        names=set()
        for prefix,backbone in (("vit",self.vit),("convnext",self.convnext)):
            if hasattr(backbone,"no_weight_decay"):
                names.update(f"{prefix}.{n}" for n in backbone.no_weight_decay())
        return names

    def forward(self,x):
        v=self.vit(x)
        # Convert once from the shared ViT-normalized tensor to the CNN's
        # normalization. Both branches therefore see the identical augmentation.
        cnn_x=(x*self.vit_std+self.vit_mean-self.cnn_mean)/self.cnn_std
        c=self.convnext.forward_features(cnn_x)
        c=self.head.cbam(c)
        c=self.convnext.forward_head(c,pre_logits=True)
        return self.head(v,c)
