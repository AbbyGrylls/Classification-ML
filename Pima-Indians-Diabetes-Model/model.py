import numpy as np
import matplotlib.pyplot as plt
import pandas as pd

df = pd.read_csv("diabetes.csv",low_memory=False)
Glucose=df["Glucose"].to_numpy()[:750]
BP=df["BloodPressure"].to_numpy()[:750]
Insulin=df["Insulin"].to_numpy()[:750]
BMI=df["BMI"].to_numpy()[:750]
DPF=df["DiabetesPedigreeFunction"].to_numpy()[:750]
age=df["Age"].to_numpy()[:750]
varX=np.column_stack([Glucose, BP, Insulin, BMI, DPF, age])
means=varX.mean(axis=0)
stds=varX.std(axis=0)
varX= (varX-means)/stds
varY=df["Outcome"].to_numpy()[:750]

n=6 # no of features
m=750 # total training examples
mt=m # training set
b=0
w = np.zeros(n)
lmda=0.01
alpha=0.1

def compute_func(x):
    z=np.dot(x,w)+b
    sigmoid= 1/(1+np.exp(-z))
    return sigmoid

def compute_grad():
    dw = np.zeros(n)
    db=0
    for i in range(mt):
        diff=compute_func(varX[i,:])-varY[i]
        dw += diff*varX[i,:]
        db += diff
    dw= (dw/mt) +(lmda/mt)*w
    db=db/mt
    return dw, db
def train(epochs=100):
    global w,b
    for _ in range(epochs):
        dw,db = compute_grad()
        w= w-alpha*dw
        b=b-alpha*db
    return w,b
def predict(x):
    y_hat = compute_func(x)
    return (y_hat >= 0.5).astype(int)

w , b = train()
preds = predict(varX)

print(w , b)
print(preds)

# Example: preds and varY should be numpy arrays of 0s and 1s
TN = np.sum((preds == 0) & (varY == 0))
TP = np.sum((preds == 1) & (varY == 1))
FP = np.sum((preds == 1) & (varY == 0))
FN = np.sum((preds == 0) & (varY == 1))
cm = np.array([[TN, FP],
               [FN, TP]])
print("Confusion Matrix:")
print(cm)
# Optional: plot it
plt.imshow(cm, cmap='Blues')
plt.colorbar()
plt.xticks([0, 1], ["Pred 0", "Pred 1"])
plt.yticks([0, 1], ["Actual 0", "Actual 1"])
# Add counts inside the squares
for i in range(2):
    for j in range(2):
        plt.text(j, i, cm[i, j], ha='center', va='center', color='black')

plt.title("Confusion Matrix")
plt.show()
