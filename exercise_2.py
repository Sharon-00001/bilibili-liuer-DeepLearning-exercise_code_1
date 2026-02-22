import torch

x_data = [1.0, 2.0, 3.0]
y_data = [2.0, 4.0, 6.0]

w1 = torch.tensor([1.0])
w2 = torch.tensor([1.0])
b  = torch.tensor([1.0])

w1.requires_grad = True
w2.requires_grad = True
b.requires_grad = True

def forward(x):
    return w1 * x ** 2 + w2 * x + b

def loss(x, y):
    y_pred = forward(x)
    return (y_pred - y) ** 2

lr = 0.01

for epoch in range (100):
    for x,y in zip(x_data, y_data):
        l = loss(x, y)
        l.backward()
        print(f'w1 = {w1.item()}  w2 = {w2.item()}  b = {b.item()}')

        w1.data = w1.data - lr * w1.grad.data
        w2.data = w2.data - lr * w2.grad.data
        b.data = b.data - lr * b.grad.data

        w1.grad.data.zero_()
        w2.grad.data.zero_()
        b.grad.data.zero_()

    print(f'epoch: {epoch}   loss = {l.item()} \n') 





