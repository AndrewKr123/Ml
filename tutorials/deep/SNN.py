import warnings
warnings.filterwarnings("ignore")
import numpy as np
from tqdm.auto import tqdm
import matplotlib.pyplot as plt
import seaborn as sns
from IPython.display import clear_output

sns.set_style('whitegrid')
plt.rcParams.update({'font.size': 15})
import torch
import torchvision

import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim

from torchvision import transforms as T
from mlcourse.paths import DATA
device = "cuda" if torch.cuda.is_available() else "cpu"
device


transform = T.Compose(
    [
        T.ToTensor(),
#         T.Resize((32, 32)),
        T.Normalize((0.1307,), (0.3081,))
    ]
)

train_dataset = torchvision.datasets.MNIST(
    str(DATA / 'mnist'), train=True, download=True, transform=transform
)
val_dataset = torchvision.datasets.MNIST(
    str(DATA / 'mnist'), train=False, download=True, transform=transform
)

train_loader = torch.utils.data.DataLoader(
    train_dataset, batch_size=32, shuffle=True, num_workers=4
)
val_loader = torch.utils.data.DataLoader(
    val_dataset, batch_size=1024, shuffle=False, num_workers=4
)

def train_epoch(model, optimizer, criterion):
    loss_log, acc_log = [], []
    
    model.train()
    for batch_num, (x_batch, y_batch) in enumerate(train_loader):
        x_batch = x_batch.to(device)
        y_batch = y_batch.to(device)
        
        optimizer.zero_grad()
        
        # x_batch: [batch_size x num_channels x height x width]
        logits = model(x_batch)
        
        # logits: [batch_size x num_classes]
        loss = criterion(logits, y_batch)
        loss.backward()
        optimizer.step()
        
        loss_log.append(loss.item())
            
        pred = torch.max(logits, 1)[1].data.numpy()
        acc = np.mean(pred == y_batch.data.numpy())
        acc_log.append(acc)
    return loss_log, acc_log 

def test(model, criterion):
    loss_log, acc_log = [], []
    
    model.eval()
    for batch_num, (x_batch, y_batch) in enumerate(val_loader):
        x_batch = x_batch.to(device)
        y_batch = y_batch.to(device)
        
        with torch.no_grad():
            logits = model(x_batch)
            loss = criterion(logits, y_batch)

        pred = torch.max(logits, 1)[1].data.numpy()
        acc = np.mean(pred == y_batch.data.numpy())
        acc_log.append(acc)
        
        loss = loss.item()
        loss_log.append(loss)
    return loss_log, acc_log

def plot_losses(train_losses, test_losses, train_accuracies, test_accuracies):
    clear_output()
    fig, axs = plt.subplots(1, 2, figsize=(13, 4))
    
    axs[0].plot(train_losses, label='train')
    
    points = np.array(test_losses)
    axs[0].scatter(points[:, 0], points[:, 1], marker='+', s=180, c='orange', label='val', zorder=2)
    axs[0].set_ylabel('loss')

    axs[1].plot(train_accuracies, label='train')
    points = np.array(test_accuracies)
    axs[1].scatter(points[:, 0], points[:, 1], marker='+', s=180, c='orange', label='val', zorder=2)
    axs[1].set_ylabel('accuracy')

    for ax in axs:
        ax.set_xlabel('step')
        ax.legend()

    plt.show()
def train(model, optimizer, criterion, n_epochs, batch_size):
   
    train_log, train_acc_log = [], []
    val_log, val_acc_log = [], []

    for epoch in range(n_epochs):
        
        train_loss, train_acc = train_epoch(model, optimizer, criterion)
        val_loss, val_acc = test(model, criterion)

        train_log.extend(train_loss)
        train_acc_log.extend(train_acc)
        
        steps = len(train_dataset) / batch_size
        
        val_log.append((steps * (epoch + 1), np.mean(val_loss)))
        val_acc_log.append((steps * (epoch + 1), np.mean(val_acc)))
        
        clear_output()
        plot_losses(train_log, val_log, train_acc_log, val_acc_log)  
        
    return {
        'train_logloss': np.mean(train_loss), 'train_accuracy': np.mean(train_acc),
        'val_logloss': val_log[-1], 'val_accuracy': val_acc_log[-1]
    }

INP_SHAPE = int(np.prod(train_dataset.data.shape[1:]))
INP_SHAPE

class LeNet(nn.Module):
    def __init__(self, image_channels=1):
        super().__init__()
        self.encoder = nn.Sequential(  # 28 x 28
            nn.Conv2d(in_channels=image_channels, out_channels=6, 
                      kernel_size=5, padding='same'),  # 28 x 28
            nn.ReLU(),
            nn.MaxPool2d(2),  # 14 x 14
            nn.Conv2d(in_channels=6, out_channels=16, 
                      kernel_size=5, padding='same'),  # 14 x 14
            nn.ReLU(),
            nn.MaxPool2d(2),  # 7 x 7
            nn.Conv2d(in_channels=16, out_channels=10, kernel_size=5)  # 3 x 3
        )
        
        self.head = nn.Sequential(
            nn.Linear(in_features=90, out_features=84), # 90
            nn.ReLU(),
            nn.Linear(in_features=84, out_features=10)
        )
    
    def forward(self, x):
        # x: B x 1 x 28 x 28
        out = self.encoder(x)
        # out: B x 120 x 1 x 1
        out = nn.Flatten()(out)
        # out: B x 120
        out = self.head(out)
        # out: B x 10
        return out
    
    def get_embedding(self, x):
        out = self.encoder(x)
        return nn.Flatten()(out)