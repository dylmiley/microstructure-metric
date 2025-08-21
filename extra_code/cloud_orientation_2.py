import sys
fp = '/home/cloud/microstructure-metric/'
sys.path.append(fp+'state-space')
import numpy as np
import orientation_dev as ordev
from scipy import optimize
import matplotlib.pyplot as plt
import window_sampling_algorithm as wsa 
import multiprocessing
import master_wass_metric_binary as mwmb


def mp_test_2(A,B,n,iwB):
    beta = np.shape(A)[1]/np.pi
    o = 0
    for i in range(n):
        for j in range(i+1,n):
            o+=1
    ijd=np.zeros((o,3))
    dmat = np.zeros((n,n))
    count = 0
    with multiprocessing.Pool(processes=64) as pool:
        for i in range(n):
            multiple_results = [pool.apply_async(window_distance, (A[i], B[j], i, j, beta, iwB)) for j in range(i+1,n)]
            for res in multiple_results:
                ijd[count] = res.get()
                a = int(ijd[count,0])
                b = int(ijd[count,1])
                d = ijd[count,2]
                dmat[a,b] = d
    return dmat

def window_distance(w1,w2,i,j,beta,iwB):
    l = np.shape(w1)[0]
    G = ordev.texture_graph(w1, w2, plotting = False)
    Graph = np.copy(iwB)
    Graph[:-1, :-1] += G*beta
    Graph = ordev.full_bipartite(Graph)
    r,c = optimize.linear_sum_assignment(Graph)
    d = Graph[r,c].sum()/l**2
    return i, j, d

wn = 1
l = int(100/5)
#q_grid  = np.load(fp + 'orientation-metric/r1_p22_quaternion.npy')
q_grid  = np.load(fp + 'orientation-metric/ds5x.npy')

A = q_grid[:l, :l]
B = q_grid[l:2*l, 7*l:8*l]


iwB = mwmb.intrawindow_block(l)
i,j,d = window_distance(A,B,0,0,l/np.pi,iwB)
print('distance between ebsd[:l,:l] and ebsd[l:2l,7l:8l] for no downsampling: ',d)

#dmat = mp_test_2(A,B,n,iwB)
#np.save('ebsd1x_01x01_12x78.npy', dmat)
