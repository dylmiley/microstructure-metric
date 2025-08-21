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
rng = np.random.default_rng()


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

wn = 10
l = 50
# q_grid  = np.load(fp + 'orientation-metric/r1_p22_quaternion.npy')


# ds_22   = np.load(fp + 'orientation-metric/ds18x_site7.npy')
# ds4x_61 = np.load(fp + 'orientation-metric/ds4x_61.npy')
# ds6x_63 = np.load(fp + 'orientation-metric/ds6x_63.npy')

dsp22 = np.load(fp + 'orientation-metric/dsp22.npy')
dsp61 = np.load(fp + 'orientation-metric/dsp61.npy')
dsp63 = np.load(fp + 'orientation-metric/dsp63.npy')

windowB = np.load(fp + 'orientation-metric/A_sl50_gaussian.npy')

random_sampling = False
if random_sampling:
    ws = np.zeros((wn, l, l, 4))
    wsB = np.zeros((wn, l, l, 4))
    ind = wsa.find_valid_wnds(153, l, wn)[0]
    for i in range(wn):
        a = ind[0,i]
        b = ind[1,i]
        ws[i] = q_grid[a:a+l, b:b+l]
    
    ind = wsa.find_valid_wnds(200, l, wn)[0]
    for i in range(wn):
        a = ind[0,i]
        b = ind[1,i]
        wsB[i] = windowB[a:a+l, b:b+l]

    sets = [ws,wsB]
    sn = len(sets)
    n = sn*wn
    A = np.zeros((sn*wn,l,l,4))
    for i in range(sn):
        for j in range(wn):
            A[i*wn+j] = sets[i][j]


L1_sweep = False
if L1_sweep:
    n = 50
    A = np.zeros((n,l,l,4))
    for i in range(n):
        A[i] = q_grid[:l, i:l+i]


all_structs = True
if all_structs:
    n = 3
    r1p22 = np.load('r1_p22_10slices_ds.npy')
    r1p61 = np.load('r1_p61_10slices_ds.npy')
    r1p63 = np.load('r1_p63_10slices_ds.npy')
    r2p22 = np.load('r2_p22_10slices_ds.npy')
    r2p61 = np.load('r2_p61_10slices_ds.npy')
    r2p63 = np.load('r2_p63_10slices_ds.npy')
    p22s = [dsp22, r1p22, r2p22] 
    p61s = [dsp61, r1p61, r2p61] 
    p63s = [dsp63, r1p63, r2p63]
    A = np.zeros((n*10,l,l,4))
    
    structs = p63s# p61s # p22s
    structs = [dsp22, dsp61, dsp63]
    c = 0
    for i in range(10):
        a = rng.integers(np.shape(structs[0])[0]-l)           
        b = rng.integers(np.shape(structs[0])[1]-l)           
        print(a,b)
        A[c] = structs[0][a:a+l, b:b+l]
        c += 1
    for i in range(10):
        a = rng.integers(np.shape(structs[1])[0]-l)           
        b = rng.integers(np.shape(structs[1])[1]-l)           
        print(a,b)
        A[c] = structs[1][a:a+l, b:b+l]
        c += 1
    for i in range(10):
        a = rng.integers(np.shape(structs[2])[0]-l)           
        b = rng.integers(np.shape(structs[2])[1]-l)           
        print(a,b)
        A[c] = structs[2][a:a+l, b:b+l]
        c += 1
#    for i in range(1,n):
#        for j in range(10):
#            k = rng.integers(3,10)
#            a = rng.integers(np.shape(structs[i])[1]-l)           
#            b = rng.integers(np.shape(structs[i])[2]-l)           
#            A[c] = structs[i][k, a:a+l, b:b+l]
#            c += 1
    
iwB = mwmb.intrawindow_block(l)
dmat = mp_test_2(A,A,n*10,iwB)
np.save('ebsd_10wn_50ws.npy', dmat)
# np.save('p63s_50x50_10winds.npy', dmat)
