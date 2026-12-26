# CNN classification on bundled handwritten digits
# Install: pip install torch scikit-learn
import torch
from sklearn.datasets import load_digits
from sklearn.model_selection import train_test_split
torch.manual_seed(42)
X,y=load_digits(return_X_y=True)
a,b,c,d=train_test_split(X,y,test_size=.2,stratify=y,random_state=42)
def images(x): return torch.tensor(x/16,dtype=torch.float32).reshape(-1,1,8,8)
model=torch.nn.Sequential(torch.nn.Conv2d(1,16,3),torch.nn.ReLU(),torch.nn.Flatten(),torch.nn.Linear(576,10))
opt=torch.optim.Adam(model.parameters(),lr=.01)
for _ in range(60):
    opt.zero_grad()
    loss=torch.nn.functional.cross_entropy(model(images(a)),torch.tensor(c))
    loss.backward(); opt.step()
with torch.no_grad():
    print("Test accuracy:",(model(images(b)).argmax(1)==torch.tensor(d)).float().mean().item())
