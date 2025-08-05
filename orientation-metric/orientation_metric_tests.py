#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Fri Jul 25 16:35:43 2025

@author: dx1
"""
import sys
sys.path.append('../state-space')
import numpy as np
import orientation_dev as ordev
import master_wass_metric_binary as mwmb
from scipy import optimize
import matplotlib.pyplot as plt
import window_sampling_algorithm as wsa

rng = np.random.default_rng()

def create_quaternion(sl):
    m = np.shape(np.unique(sl))[0]
    qs = rng.normal(size = (m,4))
    for i in range(m):
        qs[i] = qs[i] / np.linalg.norm(qs[i]) 
    return qs

def assign_quats(window, quats, strength):
    n = np.shape(window)
    nq = np.shape(quats)[0]
    s = np.max((int(nq * (1-strength)), 1))
    window_quats = np.zeros((n[0],n[0],4))
    c = 0    
    for FID in np.unique(window):
        window_quats[np.where(window == FID)] = quats[rng.integers(s)]
        c+=1
    
    return window_quats
        
def compare(w1, w2, iwB, l, beta = 5):
    G = ordev.texture_graph(w1, w2, plotting = False)
    Graph = np.copy(iwB)
    Graph[:-1, :-1] += G*beta
    Graph = ordev.full_bipartite(Graph)
    r,c = optimize.linear_sum_assignment(Graph)
    return Graph[r,c].sum()/l**2, Graph
    
def sweep(W1, W2, beta):
    wn = np.shape(W1)[0]
    dmat = np.zeros((wn,wn))
    start = 0
    if (W1 == W2).all():
        start = 1
    for i in range(wn):
        w1 = W1[i]
        for j in range((i+1)*start,wn):
            w2 = W2[j]
            dmat[i,j] = compare(w1,w2,iwB,l,beta=beta)
    return dmat


fp = '/Users/dx1/Research/microstructure_data/TestMicrostructures/micro_'
slicesA = np.load(fp+'A.npy')
slicesB = np.load(fp+'B.npy')

slA_0 = np.copy(slicesA[0]) 
slA_10 = np.copy(slicesA[10]) 
slA_20 = np.copy(slicesA[20])
slA_50 = np.copy(slicesA[50])

l = 20
median = 1.393
alpha = 1
beta  = 7.5 

iwB = alpha * mwmb.intrawindow_block(l) 
# iwB[l**2:,:l**2] += beta * median # np.pi #
# iwB[:l**2,l**2:] += beta * median # np.pi #

new_quats = True
if new_quats:
    quats0 = create_quaternion(slA_0)
    #quats10 = create_quaternion(slA_10)
    quats50 = create_quaternion(slA_50)
    
    windowA = assign_quats(slA_0, quats0, strength = 0.998)
    windowB = assign_quats(slA_50, quats50, strength = 0.99)
    #np.save('./test_windowA.npy', windowA)
    #np.save('./test_windowB.npy', windowB)
    np.save('./A_sl0_gaussian.npy',windowA)
    np.save('./A_sl50_gaussian.npy',windowB)


windowA = np.load('./A_sl0_gaussian.npy')
windowB = np.load('./A_sl50_gaussian.npy')

striped = False
if striped:
    uniqa = np.unique(windowA.reshape(-1,4), axis=0)
    windowA[:,:] = uniqa[0]
    windowA[0::10] = uniqa[1]

avg_dist_weight_test = False
if avg_dist_weight_test:
    tests = 10
    w1 = windowA[:l,:l]
    avgdists = np.zeros(10)
    a_s = np.zeros(400)

    for j in range(10):
        w1 = ordev.gen_textured_window(l, l)
        w2 = np.zeros((tests,l,l,4))
        
        dists = np.zeros(tests)
        
        alpha = (j+1)/tests
        beta = 5 

        iwB = alpha * mwmb.intrawindow_block(l) 
        iwB[l**2:,:l**2] += beta * median # np.pi # 
        iwB[:l**2,l**2:] += beta * median # np.pi # 

        for i in range(tests):
            w2[i] = windowA[int((i*2./l)*l):int((i*2./l+1)*l),:l]
        
        for i in range(tests):
            misdict = ordev.misorientation_dict(w1, w2[i])
            G = ordev.texture_graph(w1, w2[i], plotting = False)
            
            Graph = np.copy(iwB)
            Graph[:-1, :-1] += G*5
            Graph = ordev.full_bipartite(Graph)
            
            r,c = optimize.linear_sum_assignment(Graph)
            dists[i] = Graph[r,c].sum()/l**2
            # plt.imshow(w2[i,:,:,0]-w1[:,:,0], vmax=1)
            # plt.show()
            
            for k in range(400):
                a_s[k]+=np.shape(np.where(Graph[k,:400] < Graph[k,k]))[1]
            
        plt.hist(a_s/100)
        plt.title('alpha = ' + str(alpha) + ': number with cost < dii')
        plt.show()
            
        avgdists[j] = np.average(dists)
    # dists[i] = dist
    plt.scatter(np.arange(10)/10, avgdists)
    plt.show()
    
texture_test = True
if texture_test:

    sample_windows  = False
    assign_A0t1     = False
    run_comparison  = False
    solve           = False
    bw              = False
    overlay         = False

    #l = 20
    wn = 30
    if sample_windows:
        ind = wsa.find_valid_wnds(200, l, wn)[0]
        A0t4 = np.zeros((wn,l,l,4))
        for i in range(10):
            A0t4[i] = windowA[ind[0,i]:ind[0,i]+l, ind[1,i]:ind[1,i]+l]
        for i in range(10):
            plt.imshow(A0t4[i,:,:,0])
            plt.show()
        np.save('./A0t4_str05.npy', A0t4)
        
    full_matrix = True
    sweep_windows = True
    
    if sweep_windows:
        wn = 20
        ws = np.zeros((wn, l, l, 4))
        wsB = np.zeros((wn, l, l, 4))

        ind = wsa.find_valid_wnds(200, l, wn)[0]

        for i in range(wn):
            #ws[i] = np.copy(windowA[2*l:3*l, int(l*i*0.1/.5):int(np.around((1+(i*0.1)/.5)*l))])
            #ws[0] = assign_quats(rng.normal(size=(l,l)), create_quaternion(rng.normal(size=(l**2,4))), strength = 0)
            a = ind[0,i]
            b = ind[1,i]
            ws[i] = windowA[a:a+l, b:b+l]
            plt.figure()
            plt.imshow(abs(ws[i,:,:,:3]), vmax = 1)
            plt.show()
            
        for i in range(wn):
            #wsB[0] = assign_quats(rng.normal(size=(l,l)), create_quaternion(rng.normal(size=(l**2,4))), strength = 0)
            a = ind[0,i]
            b = ind[1,i]
            wsB[i] = windowB[a:a+l, b:b+l]
            plt.figure()
            plt.imshow(abs(wsB[i,:,:,:3]), vmax = 1)
            plt.show()
            
        Gs = np.zeros((1,wn))
        dis_line = np.zeros((1,wn))
        
        end = 1
        if full_matrix: 
            end = wn
            Gs = np.zeros((wn,wn))
            dis_line = np.zeros((wn,wn))
        
        plotting = False
        for j in range(wn):
            for i in range(wn):
                #dis_line[i],G = compare(ws[0],ws[i],iwB,l,beta=(0.9*l/np.pi))
                dis_line[j,i],G = compare(wsB[j],ws[i],iwB,l,beta=(l/np.pi))
                Gs[j,i] = np.average(G[:l**2, :l**2] - iwB[:l**2, :l**2])
                
                # dis_line[i,j] = dis_line[j,i]
                # Gs[i,j] = Gs[j,i]

                #plt.figure()
                #plt.imshow(abs(ws[i,:,:,:3]), vmax = 1)
                #plt.show()
                if plotting:
                    plt.imshow(np.reshape(G[int(l**2/2+l/2),:l**2], (l,l)), 'RdBu')
                    plt.colorbar()
                    plt.show()
                    
            #print('average G for: 0' +str(i), np.average(Gs[j]))
            plt.scatter(np.arange(wn),dis_line[j,:])  
            #plt.ylim(np.sort(dis_line)[j,1]-1,np.max(dis_line)+1)
            plt.show()
        
        if full_matrix: 
            plt.imshow(dis_line)
            plt.colorbar()
            plt.show()

        r,c = optimize.linear_sum_assignment(dis_line)
        print(dis_line[r,c].sum()/wn)

    A0t0 = np.load('./A0t0_texture_test.npy')
    A0t3 = np.load('./A0t3_str50.npy')
    A0t4 = np.load('./A0t4_str05.npy')
    A1t0 = np.load('./A1t0_texture_test.npy')
    B0t0 = np.load('./B0t0_texture_test.npy')

    if assign_A0t1:
        A0t1 = np.copy(A0t0)
    
        qnew = create_quaternion(np.arange(3))
        c = 0 
        
        uniqa = np.unique(A0t0.reshape(-1,4), axis=0)
        qn = np.shape(qnew)[0]
        for i in range(wn): 
            for j in range(qn):
                a,b = np.where(A0t0[i,:,:,0] == uniqa[j,0])
                A0t1[i,a,b,:] = qnew[j]
        np.save('./A0t1_texture_test.npy',A0t1)
    A0t1 = np.load('./A0t1_texture_test.npy')
    samples = [A0t0, A0t1, A1t0, B0t0, A0t3, A0t4]
    
    if run_comparison:

        #samples = [A0t0, A0t1, A1t0, A0t3]
        ns = len(samples)
        
        all_ds = np.zeros((wn*ns, wn*ns))
        for i in range(ns):
            for j in range(i,ns):
                all_ds[i*wn:(i+1)*wn, j*wn:(j+1)*wn] = sweep(samples[i], samples[j], beta = beta)
        
        all_ds+=all_ds.T
        plt.imshow(all_ds)
        plt.show()
     
    if solve:
        maximize = 1
        for i in range(wn*ns):
            all_ds[i,i] = (1-maximize)*100
        Wd = np.zeros((ns, ns))
        for i in range(ns):
            for j in range(i,ns):
                r,c = optimize.linear_sum_assignment(all_ds[i*10:(i+1)*10, j*10:(j+1)*10], maximize = maximize)
                Wd[i,j] = all_ds[i*10:(i+1)*10, j*10:(j+1)*10][r,c].sum()/wn
                Wd[j,i] = Wd[i,j]
                print(str(i) + str(j), c)
        
        print(np.around(Wd,2))

    if bw:
        bigwindows = np.zeros((ns, l, l*10))
        
        for i in range(ns):
            for j in range(wn):
                bigwindows[i, :l, j*l:(j + 1)*l] = samples[i][j,:,:,0]
            plt.figure()
            plt.imshow(bigwindows[i], vmax=1)
        plt.show()

    r = np.arange(10)
    c = [2, 8, 4, 1, 5, 7, 9, 3, 0, 6]

    if overlay:
        for i in range(wn):
            w1 = samples[2][r[i]]
            w2 = samples[3][c[i]]
            
            plt.figure()
            plt.imshow(10*w1[:,:,0] - 10*w2[:,:,0], cmap = 'RdBu_r')
            plt.colorbar()
    
            plt.figure()
            image = np.zeros((20,20))
            dists = compare(w1,w2,iwB,l)[1]
            for j in range(400):
                image[int(np.floor(j/20)), j%20] = dists[j,j]
            plt.imshow( image )
            plt.colorbar()
        plt.show()