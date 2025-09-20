import torch
import torch.nn as nn
import torchvision
import matplotlib.pyplot as plt


train_data = torchvision.datasets.EMNIST('./data', train = True, transform = torchvision.transforms.ToTensor(), download = True, split='letters')
test_data = torchvision.datasets.EMNIST('./data', train = False, transform = torchvision.transforms.ToTensor(), download = True, split='letters')

train_loader = torch.utils.data.DataLoader(train_data, batch_size = 128, shuffle = True)
test_loader = torch.utils.data.DataLoader(test_data, batch_size = 128, shuffle = True)

num = len(train_data.classes)

class Net(nn.Module):
    def __init__(self):
        super(Net, self).__init__()
        self.f1 = nn.Linear(784, 392)
        self.f2 = nn.Linear(392, 196)
        self.relu = nn.ReLU()
        self.f3 = nn.Linear(196, num)
    
    def forward(self, x):
        x = x.view(x.size(0), -1) 
        x = self.f1(x)
        x = self.relu(x)
        x = self.f2(x)
        x = self.relu(x)
        x = self.f3(x)
        return x
    
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
net = Net().to(device)

criterion = nn.CrossEntropyLoss()
optimizer = torch.optim.Adam(net.parameters(), lr=0.001)

epochs = 10
train_acc_lst = []
test_acc_lst = []

for epoch in range(epochs):
    net.train()
    total = 0
    correct = 0
    for img, label in train_loader:

        img = img.float().to(device)
        label = label.long().to(device)
        # 前向
        outputs = net(img)
        loss = criterion(outputs, label)
        #反向
        optimizer.zero_grad()
        loss.backward()
        #更新
        optimizer.step()

        value, predict = outputs.max(1)
        total += label.size(0)
        correct += predict.eq(label).sum().item()
    train_acc = correct / total
    train_acc_lst.append(train_acc)

    net.eval()
    total = 0
    correct = 0
    with torch.no_grad():
        for img, label in test_loader:

            img = img.float().to(device)
            label = label.long().to(device)
            outputs = net(img)
            value, predict = outputs.max(1)
            total += label.size(0)
            correct += predict.eq(label).sum().item()
        test_acc = correct / total
        test_acc_lst.append(test_acc)

    print(f"Epoch [{epoch+1}/{epochs}], Train_Acc: {train_acc:.4f}, Test_Acc: {test_acc:.4f}")

plt.plot(range(1, epochs + 1), train_acc_lst, label = 'Train Accuracy')
plt.plot(range(1, epochs + 1), test_acc_lst, label = 'Test Accuracy')
plt.xlabel('Epochs')  
plt.ylabel('Accuracy')
plt.legend()
plt.title('Accuracy')
plt.show()
