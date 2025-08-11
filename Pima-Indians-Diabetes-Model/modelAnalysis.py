import numpy as np
import matplotlib.pyplot as plt
import pandas as pd
from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay

df = pd.read_csv("synthetic_diabetes.csv",low_memory=False)
Glucose=df["Glucose"].to_numpy()[:5750]
BP=df["BloodPressure"].to_numpy()[:5750]
Insulin=df["Insulin"].to_numpy()[:5750]
BMI=df["BMI"].to_numpy()[:5750]
DPF=df["DiabetesPedigreeFunction"].to_numpy()[:5750]
age=df["Age"].to_numpy()[:5750]

varX=np.column_stack([Glucose, BP, Insulin, BMI, DPF, age])
means=varX.mean(axis=0)
stds=varX.std(axis=0)
varX= (varX-means)/stds
varY=df["Outcome"].to_numpy()[:5750]

m=varX.shape[0]
np.random.seed(42) #[IMP]-> computer will take diff randomised sets for diff lamnda 
#so if we define initial step i.e 42nd example. it will take same sets for all the lamndas. Not necessary if single lambda is used
indices=np.random.permutation(m) # very important as CV set selection might have bias given the data initally.
mtrain=int(0.68 * m)
mcv=int(0.16 * m)
mtest=m-mtrain-mcv


train_idx=indices[:mtrain]
cv_idx=indices[mtrain:mtrain+mcv]
test_idx=indices[mtrain+mcv:]
X_train,y_train=varX[train_idx],varY[train_idx]
X_cv,y_cv=varX[cv_idx],varY[cv_idx]
X_test,y_test=varX[test_idx],varY[test_idx]

def compute_func(x,w,b):
    z=np.dot(x,w)+b
    sigmoid= 1/(1+np.exp(-z))
    return sigmoid

def compute_cost(X,y,w,b,lmda):
    cost=0
    m=X.shape[0]
    for i in range(m):
        z=np.dot(X[i,:],w)+b
        f_wb=1/(1+np.exp(-z))
        # avoids log(0) issues->np.clip
        f_wb = np.clip(f_wb, 1e-10, 1 - 1e-10)
        cost += -y[i]*np.log(f_wb)-(1-y[i])*np.log(1-f_wb)
    cost = cost/m
    reg_term=(lmda/(2*m))*np.sum(w**2)
    return cost+reg_term

def compute_grad(X,y,w,b,lmda):
    m= X.shape[0]
    dw=np.zeros_like(w)
    db=0
    for i in range(m):
        diff=compute_func(X[i,:],w,b)-y[i]
        dw += diff*X[i,:]
        db += diff
    dw=(dw/m) +(lmda/m)*w
    db=db/m
    return dw,db

def train(X,y,X_cv,y_cv,epochs,lmda,alpha):
    cost_history=[]
    cv_ch=[]
    w=np.zeros(X.shape[1])
    b=0
    for _ in range(epochs):
        dw,db=compute_grad(X,y,w,b,lmda)
        w=w-alpha*dw
        b=b-alpha*db
        cost=compute_cost(X,y,w,b,lmda)
        cv_cost=compute_cost(X_cv,y_cv,w,b,lmda)
        cost_history.append(cost)
        cv_ch.append(cv_cost)
    return w, b, cost_history,cv_ch
lmdas=[0.001,0.01,0.1,1,2]
epochs=200
alpha=0.1
results={} # dictionary
for lmda in lmdas:
    print(f"training with lamda = {lmda}...")
    w,b,train_costs,cv_costs=train(X_train,y_train,X_cv,y_cv,epochs=epochs,alpha=alpha,lmda=lmda)
    results[lmda]={'w':w,'b':b,'train_costs':train_costs,'cv_costs':cv_costs}


# ---------------- First Plot: Training vs CV Cost for each Lambda ----------------
plt.figure(figsize=(14, 7))
for lmda, res in results.items():
    plt.plot(res['train_costs'], linestyle='--', label=f'Training Cost (λ={lmda})')
    plt.plot(res['cv_costs'], linestyle='-', label=f'CV Cost (λ={lmda})')
plt.xlabel("Epochs")
plt.ylabel("Cost")
plt.title("Training vs CV Cost for Different Lambda Values")
plt.legend()
plt.grid(True)
plt.show()
# ---------------- Find the best lambda and plot confusion matrix ----------------
best_lmda = None
min_cv_cost = float('inf')
for lmda, res in results.items():
    final_cv_cost = res['cv_costs'][-1]
    if final_cv_cost < min_cv_cost:
        min_cv_cost = final_cv_cost
        best_lmda = lmda
print(f"\nThe best lambda value based on CV cost is: {best_lmda}")
best_w = results[best_lmda]['w']
best_b = results[best_lmda]['b']
# Plot confusion matrix on the test set for the best model
y_pred_probs = compute_func(X_test, best_w, best_b)
y_pred = (y_pred_probs >= 0.5).astype(int)
cm = confusion_matrix(y_test, y_pred)
disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=[0, 1])
plt.figure(figsize=(8, 8))
ax = plt.gca() # Get current axes to pass to plot
disp.plot(cmap=plt.cm.Blues, ax=ax, colorbar=False)
ax.set_title(f"Confusion Matrix (Test Set) with Best Lambda (λ={best_lmda})")
plt.show()