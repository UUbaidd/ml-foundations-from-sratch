import numpy as np
import matplotlib.pyplot as plt
import time
from functools import wraps

# X = np.array([1,2,3,4,5])
# experience, project completed
X = np.array([[1,2,3,4],[2,3,5,6]]) #features as row

X = np.transpose(X) # To make features as col


y = np.array([30,40,55,60]) #salary


#feature scaling 
x_min  = np.min(X, axis=0)
x_max = np.max(X,axis=0)

X_scalar =  (X - x_min)/(x_max-x_min) #vectorization 
# print(X_scalar)


print(f"Shape of X {X.shape}")
print(f"Shape of Y {y.shape}")
#Assume shape of X is:  X = (100,3) and shape of w will be :   w = (3,1) then resulted dimention would be (100,1)
#reshaping X
# X = X.reshape(X.shape[0],1)
y = y.reshape(-1,1)
print(f"After reshpae, shape of X {X.shape}")


#sigmoid function testing
def sigmoid_fun(z):
    sigmoid_ = 1/ (1+(np.exp(-z)))
    return sigmoid_

# print(sigmoid_fun(0))
# print(sigmoid_fun(5))
# print(sigmoid_fun(-5))

#parameter initilaisation 
w = np.zeros((X.shape[1],1))
b = 0
# lr= 0.1
lr= 0.01
epochs= 100
#prediction function

def timed(func):
    @wraps(func)
    def wrapper(*args,**kwargs):
        start_time = time.perf_counter()
        result = func(*args,**kwargs)
        end_time = time.perf_counter()
        total_time = end_time - start_time
        print(f"{func.__name__} execution time is  {total_time} ")
        return result
    return wrapper

def prediction(features,w,b):

    predict_value = np.dot(features,w) + b
    return predict_value

#loss function
#for seperately calcuating loss of any value


#calculate gradient
def calculate_gradient(X,y,prediction):
    error = y - prediction
    gradient_w = -(2*( X.T @ error ))/ len(prediction) # staric for element wise multiplication and scalar multiplication
    gradient_b = (-2 *(np.sum(error))) /len(prediction) # np.dot or '@' for matrix multiplication
    return gradient_w, gradient_b   

def update_weights(w,b,lr,gradient_w, gradient_b):
    w_update = w - lr*(gradient_w)
    b_update = b-lr*(gradient_b)
    return w_update, b_update




def mse_loss(result,y):
    
    error = y - result
    
    squre = error * error
        
    M_S_E = np.mean(squre)
    return  M_S_E
    
@timed
def train(X, y, w, b, lr, epochs):
    
    loss_history = []
    for epoch in range(epochs):

        predict_value = prediction(X, w, b)
        loss = mse_loss(predict_value,y)
        w_grad, b_grad = calculate_gradient(X,y,predict_value)
        w, b = update_weights(w,b,lr,w_grad, b_grad)

        if epoch % 100 == 0:
            print(f"loss : {loss} at epoch {epoch}")
            
        loss_history.append(loss)
        
    return w,b, loss_history

#y_hat -> prediction
w,b, loss_history = train(X,y,w,b,lr,epochs)

predict_value = prediction(X,w,b)
print(f"Prediction {predict_value}")
final_loss = mse_loss(predict_value,y)
print(f"final loss {final_loss}")
print(f"values of w: {w} ,  values of b : {b} , learning rate {lr}")
# print(f"loss history {loss_history}")
print(f"Epoch value is {epochs}, so len of history should be same, {len(loss_history)}")
plt.plot(loss_history)
plt.show()


def gradient_confirmation(X,y , w,b, gradient):
    h = 0.01
    w_plus = w.copy()
    w_minus = w.copy()

    # w_plus[1][0] += h
    for i in range(len(w)):
        for j in range(len(w[0])):
            w_plus = w.copy()
            w_minus = w.copy()
            w_plus[i][j] += h
            w_minus[i][j] -= h
            

    # w_minus[1][0] -= h
            pr_value = prediction(X,w_plus,b)
            pr_value_2 = prediction(X,w_minus,b)
   
            G_loss = (mse_loss(pr_value,y) - (mse_loss(pr_value_2,y)))/(2*h)
            final_value = G_loss - gradient[i][j]

            print("Original weights:", w)
            print("Increased weights:", w_plus)
            print("Decreased weights:", w_minus)

    return final_value
w_grad, b_grad = calculate_gradient(X,y,predict_value)
print(w_grad)
differene = gradient_confirmation(X,y,w, b, w_grad)
print(differene)

assert abs(differene) < 1e-6 

<<<<<<< HEAD
    


y_ = np.array([1, 0, 1,0])
p = np.array([0.9, 0.2, 0.8,1.1])
y_  = np.reshape(y_,(y_.shape[0],1))
p = np.reshape(p,(p.shape[0],1))
w_logistic = np.zeros_like(w)
b_logistic = 0

def binary_cross_entropy(y,p):
    BCE = -np.mean(y*(np.log(p)) + (1-y)*(np.log((1-p))))
    return BCE


def logistci_gradient_Confirmation(y_,w,b):
    h = 0.001
    w_plus = w.copy()
    w_minus = w.copy()
    w_plus[0][0] += h
    w_minus[0][0] -= h
    z_plus = prediction(X,w_plus,b)
    z_minus = prediction(X,w_minus,b)
    sigmoid_1 = sigmoid_fun(z_plus)
    sigmoid_2 = sigmoid_fun(z_minus)
    print("Sigmoid plus:", sigmoid_1)
    print("Sigmoid minus:", sigmoid_2)
    BCE_1 = binary_cross_entropy(y_,sigmoid_1)
    BCE_2 = binary_cross_entropy(y_,sigmoid_2)
    return BCE_1, BCE_2

print(logistci_gradient_Confirmation(y_,w_logistic,b_logistic))
=======
#####Testing Learning rate 
learning_rate = [0.001, 0.01,0.1, 1.0]
loss = dict()
for learn in learning_rate:
    w_new = np.zeros_like(w)
    b_new = 0
    training_w, training_b, loss_testing = train(X_scalar, y, w_new, b_new, learn, epochs)
    #we test training with original X, then loss for 0.1 learning rate was so big and loss for 1.0 was inf, but
    #with scaling now loss for 0.1 is 2.19 and 1.0 is finite, so actually scaling change magnitude of feature, which 
    #change gradient  and allow learning rate so make manageable results. 
    loss[learn] = loss_testing
for rate, initial_final in loss.items():
    print(f"Learning rate {rate} with initial loss {initial_final[0]} and final loss {initial_final[-1]}")
    plt.plot(loss[rate])
    plt.show()

####Normal Equation 

ones = np.ones((X.shape[0], 1))
X_bais = np.concatenate((X, ones),axis=1)
X_trans = X_bais.T
Normal_eq = np.linalg.inv((X_trans @ X_bais) )@ X_trans @ y
predict = X_bais @ Normal_eq
print(mse_loss(predict,y))
>>>>>>> origin/main


