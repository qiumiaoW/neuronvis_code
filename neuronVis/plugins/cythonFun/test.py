# import pyximport 
# pyximport.install()
# help(pyximport)

import foo
import numpy as np
# example.py
def fib(A,B):
    c=A-B
    d=c*c
    dist = np.sum(d,axis=1)
    iVertex = np.argmin(dist)
    return iVertex
    
a = np.random.random((300000,3))
b=[0.5,0.5,0.5]
print(a)


# print(foo.foo(a,1))
print(foo.foo(a,b))
