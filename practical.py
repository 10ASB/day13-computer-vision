"""Frozen ImageNet ResNet18 features on digits. Install torch torchvision scikit-learn.
The first run downloads pretrained weights to the local torch cache.
"""
import torch
from torchvision.models import resnet18, ResNet18_Weights
from sklearn.datasets import load_digits
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split

torch.set_num_threads(2)
weights = ResNet18_Weights.DEFAULT
net = resnet18(weights=weights)
net.fc = torch.nn.Identity()
net.eval()
digits = load_digits(n_class=3)
x = torch.tensor(digits.images,dtype=torch.float32)[:,None].repeat(1,3,1,1)/16
transform = weights.transforms(crop_size=96,resize_size=112)
with torch.inference_mode():
    vectors = torch.cat([net(transform(batch)) for batch in x.split(32)]).numpy()
assert vectors.shape == (len(x),512)
a,b,c,d = train_test_split(vectors,digits.target,stratify=digits.target,random_state=42)
model = LogisticRegression(max_iter=1000).fit(a,c)
print('Held-out accuracy on digits 0, 1 and 2',model.score(b,d))
