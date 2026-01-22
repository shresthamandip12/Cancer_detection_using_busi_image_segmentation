import cv2

import pandas as pd

import torch
import torch.nn as nn 
import torch.nn.functional as F  #this is the function that moves neural network from one layer to anotehr 

img = cv2.imread('assets/testimage.jpg', 0)
img2 = cv2.resize(img,(500,500) )
# cv2.imshow('Image',img2)
# cv2.waitKey(0)
# cv2.destroyAllWindows()
print(img[0][45:400])
def model( in_features = 4 , h1 = 8 , h2 = 9 , out_features = 3 ):
    fc1 = nn.Linear(in_features, h1 )
    fc2 = nn.Linear(h1, h2)
    out = nn.Linear(h2 , out_features)

    return fc1 , fc2 , out 

def foward (x, fc1, fc2, out):
    x = F.relu(fc1(x))
    x = F.relu(fc2(x))
    x = out(x)
    return x 

model()
