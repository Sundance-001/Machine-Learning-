import numpy as np
import matplotlib.pyplot as plt

a =[0, 0, 1, 1, 0, 0,
   0, 1, 0, 0, 1, 0,
   1, 1, 1, 1, 1, 1,
   1, 0, 0, 0, 0, 1,
   1, 0, 0, 0, 0, 1]

b =[0, 1, 1, 1, 1, 0,
   0, 1, 0, 0, 1, 0,
   0, 1, 1, 1, 1, 0,
   0, 1, 0, 0, 1, 0,
   0, 1, 1, 1, 1, 0]

c =[0, 1, 1, 1, 1, 0,
   0, 1, 0, 0, 0, 0,
   0, 1, 0, 0, 0, 0,
   0, 1, 0, 0, 0, 0,
   0, 1, 1, 1, 1, 0]

y =[[1, 0, 0],
   [0, 1, 0],
   [0, 0, 1]]

plt.imshow(np.array(a).reshape(5,6))
plt.show()
x = np.array(c).reshape(1,30)
y = np.array(y)
print(x, "\n\n", y)

# defining architecture
# aacivation function 

def sigmoid(x):
    return(1/(1+ np.exp(-x)))

# feed forward nn

def f_forward (x, w1, w2):
    z1 = x.dot(w1)
    a1 = sigmoid(z1)
    z2 = a1.dot(w2)
    a2 = sigmoid(z2)
    return a2

# initializing weights randomly 

def gen_wt(x,y):
    li = []
    for i in range (x*y):
        li.append(np.random.randn())
    return np.array(li).reshape(x,y)

# loss using MSE 
def loss(out, Y):
    s = (np.square(out-Y))
    s = np.sum(s)/ len(y)
    return s

def back_prop(x, y, w1, w2, alpha):
    z1 = x.dot(w1)
    a1 = sigmoid(z1)
    z2 = a1.dot(w2)
    a2 = sigmoid(z2)
    # error in output layer
    d2 = x.dot(w1)
    d1 = np.multiply((w2.dot((d2.transpose()))).transpose(), np.multiply(a1, 1-a1))
    # gradient for w1 and w2
    w1_adj = x.transpose().dot(d1)
    w2_adj = a1.transpose().dot(d2)
    
    # updating params 
    w1 = w1 - (alpha*(w1_adj))
    w2 = w2 - (alpha*w2_adj)
    
    return (w1, w2)
# 

# initializing weights 
w1 = gen_wt(30,5)
w2 = gen_wt(5,3)
print(w1, "\n\n", w2)



































    
            


    































