import pandas as pd
import sklearn
import matplotlib.pyplot as plt
import seaborn as sns
import torch
import torch.nn as nn
import numpy as np


mat = pd.read_csv('./student/student-mat.csv', sep=';')
por = pd.read_csv('./student/student-por.csv', sep=';')


numeric_features = ['age', 'Medu','Fedu','traveltime','studytime','failures','famrel','freetime','goout','Dalc','Walc','health','absences']
text_features = ['school','sex','address','famsize','Pstatus','Mjob','Fjob','reason','guardian','schoolsup','famsup','paid','activities','nursery','higher','internet','romantic']
target_cols = ['G1','G2','G3']

transformer = sklearn.compose.ColumnTransformer(
    transformers = [
        ('num', sklearn.preprocessing.StandardScaler(), numeric_features),
        ('onehot', sklearn.preprocessing.OneHotEncoder(handle_unknown='ignore'), text_features)
    ],
)


transformered_mat_data = transformer.fit_transform(mat)
transformered_por_data = transformer.fit_transform(por)


all_columns = transformer.get_feature_names_out()

df_mat = pd.DataFrame(transformered_mat_data, columns=all_columns)

X_mat = df_mat.values 
y_mat = mat[target_cols].values 

X_train, X_test, y_train, y_test = sklearn.model_selection.train_test_split(X_mat, y_mat, test_size=0.2, random_state=42)

X_train_tensor = torch.tensor(X_train, dtype=torch.float32)
y_train_tensor = torch.tensor(y_train, dtype=torch.float32)
X_test_tensor = torch.tensor(X_test, dtype=torch.float32)
y_test_tensor = torch.tensor(y_test, dtype=torch.float32)

train_dataset = torch.utils.data.TensorDataset(X_train_tensor, y_train_tensor)
train_dataloader = torch.utils.data.DataLoader(train_dataset, batch_size=32, shuffle=True)

test_dataset = torch.utils.data.TensorDataset(X_test_tensor, y_test_tensor)
test_dataloader = torch.utils.data.DataLoader(test_dataset, batch_size=32, shuffle=True)


input_dim = X_train_tensor.shape[1] 

class Net(nn.Module):
    def __init__(self, input_dim):
        super(Net, self).__init__()
        self.f1 = nn.Linear(input_dim, 32)
        self.f2 = nn.Linear(32, 16)
        self.relu = nn.ReLU()
        self.f3 = nn.Linear(16, 1)
    
    def forward(self, x):
        x = self.f1(x)
        x = self.relu(x)
        x = self.f2(x)
        x = self.relu(x)
        x = self.f3(x)
        return x
    
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
net = Net(input_dim).to(device)

criterion = nn.MSELoss()
optimizer = torch.optim.Adam(net.parameters(), lr=0.001)


epochs = 500



for epoch in range(epochs):
    net.train()

    MAE_lst = []
    for batch_X, batch_y in train_dataloader:
        batch_X, batch_y = batch_X.to(device), batch_y.to(device)
        outputs = net(batch_X)
        loss = criterion(outputs, batch_y)
        
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        MAE = torch.mean(torch.abs(batch_y - outputs))
        MAE_lst.append(MAE)
    train_MAE = torch.mean(torch.stack(MAE_lst)).item()

    net.eval()

    MAE_lst = []
    with torch.no_grad():
        for batch_X, batch_y in test_dataloader:
            batch_X, batch_y = batch_X.to(device), batch_y.to(device)
            outputs = net(batch_X)

            MAE = torch.mean(torch.abs(batch_y - outputs))
            MAE_lst.append(MAE)
        test_MAE = torch.mean(torch.stack(MAE_lst)).item()

    if (epoch + 1) % 5 == 0:
        print(f'Epoch {epoch+1}/{epochs}, Train_MAE {train_MAE:.2f}, Test_MAE {test_MAE:.2f}')