"""CPU architecture check. No checkpoint or image download."""
import json
from pathlib import Path
import torch,timm
from neuromri.models import build_model
torch.set_num_threads(2)
for name in ['vit_base_patch16_224','swin_base_patch4_window7_224','convnext_tiny']:
    print(timm.__version__,name,timm.models.get_pretrained_cfg(name).tag)
cfg=json.loads(Path('configs/b200_vit_convnext_cbam.yaml').read_text())
model=build_model(cfg,pretrained=False).eval()
print('Trainable parameters',sum(p.numel() for p in model.parameters() if p.requires_grad))
with torch.inference_mode():
    logits=model(torch.zeros(1,3,224,224))
    assert tuple(logits.shape)==(1,10) and torch.isfinite(logits).all()
print('CPU shape check passed')
