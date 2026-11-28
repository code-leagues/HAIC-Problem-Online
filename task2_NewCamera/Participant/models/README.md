# resnet18.pth

| รายการ | ค่า |
|---|---|
| โมเดล | ResNet-18 (torchvision `resnet18`), ImageNet-1k weights `ResNet18_Weights.IMAGENET1K_V1` |
| แหล่งที่มา | https://download.pytorch.org/models/resnet18-f37072fd.pth (ไฟล์เดิม ไม่ได้แก้ไข) |
| ขนาด | 46,830,571 bytes |
| SHA-256 | `f37072fd47e89c5e827621c5baffa7500819f7896bbacec160b1a16c560e07ec` |
| จำนวน parameter | 11,689,512 (รวม fc 1000 class เดิม) |
| License | torchvision โค้ดและ weights เผยแพร่ภายใต้ BSD-3-Clause (https://github.com/pytorch/vision/blob/main/LICENSE). weights ถูก train บน ImageNet ซึ่งมีเงื่อนไขการใช้งานของ ImageNet (ใช้เพื่อการศึกษา/วิจัยที่ไม่ใช่เชิงพาณิชย์) |

ตรวจ checksum:

```python
import hashlib; print(hashlib.sha256(open("models/resnet18.pth", "rb").read()).hexdigest())
```

โหลด:

```python
import torch, torchvision
m = torchvision.models.resnet18(weights=None)
m.load_state_dict(torch.load("models/resnet18.pth", map_location="cpu"))
```
