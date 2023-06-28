# example.pyx
cimport numpy as cnp
cnp.import_array()
cpdef foo(cnp.ndarray[double, ndim=2] A,B):
    cdef long long a = 0, b = 1
    cdef long iVertex
    cdef cnp.ndarray[double, ndim=2] c,d
    cdef cnp.ndarray[double, ndim=1] dist

    c=A-B
    d=c*c
    dist = sum(d.T,0)
    #iVertex = min(dist)
    cdef float mindist=9999
    for i in range(dist.shape[0]):
        if mindist>dist[i]:
            mindist=dist[i]
            iVertex=i
    return mindist,iVertex
