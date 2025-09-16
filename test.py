import torch
import torch.nn as nn
from torchvision import transforms
from PIL import Image
import gradio as gr

# ----------- IMPORTA TU ARQUITECTURA -----------
import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import models

# -------- CBAM (Channel + Spatial Attention) --------
class ChannelAttention(nn.Module):
    def __init__(self, in_planes, ratio=16):
        super().__init__()
        self.avg_pool = nn.AdaptiveAvgPool2d(1)
        self.max_pool = nn.AdaptiveMaxPool2d(1)
        self.mlp = nn.Sequential(
            nn.Conv2d(in_planes, in_planes // ratio, 1, bias=False),
            nn.ReLU(inplace=True),
            nn.Conv2d(in_planes // ratio, in_planes, 1, bias=False)
        )
        self.sig = nn.Sigmoid()
    def forward(self, x):
        out = self.mlp(self.avg_pool(x)) + self.mlp(self.max_pool(x))
        return x * self.sig(out)

class SpatialAttention(nn.Module):
    def __init__(self, kernel_size=7):
        super().__init__()
        padding = (kernel_size - 1) // 2
        self.conv = nn.Conv2d(2, 1, kernel_size, padding=padding, bias=False)
        self.sig = nn.Sigmoid()
    def forward(self, x):
        avg = torch.mean(x, dim=1, keepdim=True)
        mx, _ = torch.max(x, dim=1, keepdim=True)
        attn = torch.cat([avg, mx], dim=1)
        attn = self.sig(self.conv(attn))
        return x * attn

class CBAM(nn.Module):
    def __init__(self, in_planes, ratio=16, k=7):
        super().__init__()
        self.ca = ChannelAttention(in_planes, ratio)
        self.sa = SpatialAttention(k)
    def forward(self, x):
        x = self.ca(x)
        x = self.sa(x)
        return x

# -------- Rama de Textura/Frecuencia (Sobel+Laplaciano -> miniCNN) --------
class TextureBranch(nn.Module):
    """
    Calcula Sobel X/Y y Laplaciano en el batch (diferenciable, sin grad en los kernels)
    y pasa 3 mapas HF por una mini-CNN. Salida: vector 256-d tras GAP.
    """
    def __init__(self, out_dim=256):
        super().__init__()
        # Kernels fijos (no entrenables)
        sobel_x = torch.tensor([[[[-1,0,1],[-2,0,2],[-1,0,1]]]], dtype=torch.float32)
        sobel_y = torch.tensor([[[[-1,-2,-1],[0,0,0],[1,2,1]]]], dtype=torch.float32)
        lap = torch.tensor([[[[0,1,0],[1,-4,1],[0,1,0]]]], dtype=torch.float32)
        self.register_buffer("kx", sobel_x)
        self.register_buffer("ky", sobel_y)
        self.register_buffer("kl", lap)

        # mini-CNN con CBAM
        self.conv1 = nn.Conv2d(3, 32, 3, padding=1)
        self.bn1   = nn.BatchNorm2d(32)
        self.conv2 = nn.Conv2d(32, 64, 3, padding=1)
        self.bn2   = nn.BatchNorm2d(64)
        self.cbam  = CBAM(64)
        self.conv3 = nn.Conv2d(64, 128, 3, padding=1)
        self.bn3   = nn.BatchNorm2d(128)
        self.gap   = nn.AdaptiveAvgPool2d(1)
        self.fc    = nn.Linear(128, out_dim)

    def forward(self, x):
        # x: [B,3,H,W] Normalizado ImageNet; convertimos a luminancia simple
        # Usamos media de canales (ya venía de gris replicado, pero funciona en general)
        gray = x.mean(dim=1, keepdim=True)  # [B,1,H,W]

        kx = self.kx.to(x.device)
        ky = self.ky.to(x.device)
        kl = self.kl.to(x.device)

        sx = F.conv2d(gray, kx, padding=1)
        sy = F.conv2d(gray, ky, padding=1)
        lp = F.conv2d(gray, kl, padding=1)

        hf = torch.cat([sx, sy, lp], dim=1)  # [B,3,H,W]

        z = F.relu(self.bn1(self.conv1(hf)))
        z = F.relu(self.bn2(self.conv2(z)))
        z = self.cbam(z)
        z = F.relu(self.bn3(self.conv3(z)))
        z = self.gap(z).flatten(1)           # [B,128]
        z = self.fc(z)                        # [B,256]
        return z

# -------- Teacher robusto: ResNet50 + EfficientNetB0 + Textura + CBAM --------
class TeacherFusionPAD(nn.Module):
    def __init__(self, freeze_backbones=True):
        super().__init__()
        # ResNet50 backbone hasta C5
        res = models.resnet50(weights=models.ResNet50_Weights.IMAGENET1K_V2)
        self.res_back = nn.Sequential(*list(res.children())[:-2])   # [B,2048,H/32,W/32]
        self.res_cbam = CBAM(2048)
        # EfficientNet-B0 backbone hasta último feature map
        eff = models.efficientnet_b0(weights=models.EfficientNet_B0_Weights.IMAGENET1K_V1)
        eff_features = list(eff.features.children())
        self.eff_back = nn.Sequential(*eff_features)                # [B,1280,H/32,W/32] aprox
        self.eff_cbam = CBAM(1280)

        # GAP para ambos
        self.gap = nn.AdaptiveAvgPool2d(1)

        # Rama de textura
        self.tex = TextureBranch(out_dim=256)

        # Head
        fusion_dim = 2048 + 1280 + 256
        self.head = nn.Sequential(
            nn.Linear(fusion_dim, 512),
            nn.ReLU(inplace=True),
            nn.Dropout(0.2),
            nn.Linear(512, 128),
            nn.ReLU(inplace=True),
            nn.Linear(128, 1)  # logit
        )

        if freeze_backbones:
            for p in self.res_back.parameters(): p.requires_grad = False
            for p in self.eff_back.parameters(): p.requires_grad = False

    def forward(self, x):
        # Rama ResNet50
        r = self.res_back(x)              # [B,2048,h,w]
        r = self.res_cbam(r)
        r = self.gap(r).flatten(1)        # [B,2048]

        # Rama EfficientNet-B0
        e = self.eff_back(x)              # [B,1280,h,w]
        e = self.eff_cbam(e)
        e = self.gap(e).flatten(1)        # [B,1280]

        # Rama textura/frecuencia
        t = self.tex(x)                   # [B,256]

        z = torch.cat([r,e,t], dim=1)     # [B, 2048+1280+256]
        out = self.head(z).squeeze(1)     # [B]
        return out


# ----------- CARGAR MODELO -----------
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

model = TeacherFusionPAD(freeze_backbones=True)
model.load_state_dict(torch.load(r"FusionPAD_Todo.pth", map_location=device))
model.to(device)
model.eval()

# ----------- PREPROCESAMIENTO -----------
transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(
        mean=[0.485, 0.456, 0.406],   # igual que ImageNet
        std=[0.229, 0.224, 0.225]
    )
])

# ----------- PREDICCIÓN -----------
def predict(img):
    # convertir a tensor
    x = transform(img).unsqueeze(0).to(device)

    with torch.no_grad():
        logit = model(x)
        prob = torch.sigmoid(logit).item()  # salida ∈ [0,1]

    if prob >= 0.5:
        return {"Huella REAL": prob, "Huella FALSA": 1 - prob}
    else:
        return {"Huella REAL": prob, "Huella FALSA": 1 - prob}

# ----------- INTERFAZ (Gradio) -----------
demo = gr.Interface(
    fn=predict,
    inputs=gr.Image(type="pil"),
    outputs=gr.Label(),
    title="Clasificador de Huellas",
    description="Sube una imagen de huella y el modelo dirá si es REAL o FALSA."
)

demo.launch()
