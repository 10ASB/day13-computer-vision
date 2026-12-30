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
# Convert once, outside the training loop. Class indices must be int64.
train_images = images(a)
targets = torch.as_tensor(c, dtype=torch.long)
for _ in range(60):
    opt.zero_grad()
    loss = torch.nn.functional.cross_entropy(model(train_images), targets)
    loss.backward()
    opt.step()

model.eval()
with torch.inference_mode():
    predicted = model(images(b)).argmax(1)
    truth = torch.as_tensor(d, dtype=torch.long)
    matrix = torch.bincount(10 * truth + predicted, minlength=100).reshape(10,10)
    assert matrix.sum().item() == len(d)
    print('Test accuracy', matrix.trace().item() / len(d))
    print('Rows are actual digits and columns are predictions', matrix)
    print('Recall by digit', matrix.diag() / matrix.sum(1).clamp_min(1))
    errors = matrix.clone().fill_diagonal_(0)
    assert errors.sum() == (predicted != truth).sum()
    for index in errors.flatten().argsort(descending=True, stable=True)[:3].tolist():
        actual, guess = divmod(index, 10)
        count = errors[actual, guess].item()
        if count:
            print(f'Digit {actual} mistaken for {guess} on {count} test images')
