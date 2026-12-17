import numpy as np
import matplotlib.pyplot as plt
from sklearn.datasets import make_classification #for synthetic dataset
from sklearn.model_selection import train_test_split

X = np.array([[1,2],[2,3],[3,5],[4,6]])

y = np.array([1,0,1,0]).reshape(-1,1) #shape(4,1)
X_Artificial , y_AI = make_classification(n_samples=200,n_features=2,n_informative=2,n_redundant=0,n_clusters_per_class=1,random_state=42)
y_Artificial = y_AI.reshape(-1, 1)

train_x, test_x, train_y, test_y = train_test_split(X_Artificial,y_Artificial,test_size=0.2,random_state=42,stratify=y_AI)

#Preprocessing Class
class Preprocessor():
    def __init__(self):
        self.mean = None
        self.std = None
    def fit(self,X):
        self.mean = np.mean(X,axis=0)
        self.std = np.std(X,axis=0)
        self.std[self.std==0] = 1

    def transform(self, X): 
        SD = (X - self.mean)/self.std
        return SD


#preprocessing object
preprocessor = Preprocessor()

preprocessor.fit(train_x)
train_x_scaled = preprocessor.transform(train_x)
test_x_scaled = preprocessor.transform(test_x)
print(test_x_scaled)


#parameters initialization
def initialize_parameters(n_features):
    w = np.zeros((n_features,1))
    b = 0
    return w,b


#feature prediction 
def prediction (X,w,b):
    predict =( X @ w ) + b
    
    return predict


def sigmoid(predict):
    probability = np.zeros_like(predict, dtype=float)

    #to overcome overflow problem
    positive_mask = predict >= 0
    negative_mask = predict < 0

    probability[negative_mask] = (np.exp(predict[negative_mask]))/ (1 + np.exp(predict[negative_mask]))
    probability[positive_mask] =  1 / (1 + np.exp(-predict[positive_mask]))

    return probability

def predict_proba(X, w, b):
    predict = prediction(X,w,b)
    prob = sigmoid(predict)
    return prob

def predict(X, w, b, threshold=0.5):
    prediction = predict_proba(X,w,b)
    prediction = (prediction >= threshold).astype('int')
    return prediction 

#cross entropy
def binary_cross_entropy(y,p):
    epsilon = 10**-15
    p = np.clip(p,epsilon,1-epsilon)
    BCE = -(y * (np.log(p)) + (1-y)* (np.log((1-p))))
    BCE_mean = np.mean(BCE)
    return BCE_mean 

#weight, bais update
def w_b_gradient(X,p,y):
    gradient_w =( X.T @ (p-y))/len(X)

    gradient_b = np.mean(p-y)

    return gradient_w,gradient_b


def parameters_updates(w,b,gradient_w, gradient_b, lr):
    w_update = w - (lr * gradient_w)
    b_update = b - (lr * gradient_b)
    return w_update, b_update

def train(X,y,w,b,lr,epochs):
    loss_history = []
    for epoch in range(epochs):
        probability = predict_proba(X, w, b)
        BCE = binary_cross_entropy(y,probability)
        loss_history.append(BCE)
        w_gradient, b_gradient = w_b_gradient(X,probability,y)
        w , b = parameters_updates(w,b,w_gradient, b_gradient, lr)
    return w,b, loss_history


LR = [0.1,0.01,0.001]
colors = {
    0.1: "red",
    0.01: "royalblue",
    0.001: "green"
}

for lr in LR:
    w,b= initialize_parameters(train_x.shape[1])
    w_up,b_up, loss_history = train(train_x_scaled,train_y,w,b,lr,1000)
    plt.plot(
    loss_history,
    label=f"LR = {lr}",
    color=colors[lr],
    linewidth=2.5
)
    
    print(w_up,b_up,loss_history[0],loss_history[-1])
plt.xlabel("Epochs", fontsize=12)
plt.ylabel("Binary Cross-Entropy Loss", fontsize=12)
plt.title("Logistic Regression - Learning Rate Comparison", fontsize=14)

plt.legend(title="Learning Rates")
plt.grid(True, alpha=0.1)
plt.tight_layout()
plt.show()






w_, b_  = initialize_parameters(train_x.shape[1])
w_train, b_train, loss_ = train(train_x_scaled, train_y, w_,b_,0.1,1000)
probabilities = predict_proba(test_x_scaled,w_train,b_train)
y_predict = predict(test_x_scaled,w_train,b_train)


#Confusion Matrix
True_positive = np.sum((y_predict == 1) & (test_y==1))
True_negative = np.sum((y_predict == 0) & (test_y==0))
False_positive = np.sum((y_predict == 1) & (test_y==0))
False_negative = np.sum((y_predict == 0) & (test_y==1))
confusion_matrix = np.array([[True_negative,False_positive],[False_negative,True_positive]])
print(confusion_matrix)


#Precision 
precision = True_positive/(True_positive+False_positive)

#Recall Score
recall = True_positive/(True_positive+False_negative)

#F1 Score
F1 = 2 * (precision * recall)/(precision + recall)

#prediction on unseen data
print(f"Prediction Process")
# print(test_x_scaled.shape)
# print(b_train.shape)
# print(w_train.shape)
y_predict = predict(test_x_scaled , w_train,b_train)
print(y_predict)
    




