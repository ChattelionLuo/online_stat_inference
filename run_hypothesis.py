import numpy as np
import matplotlib.pyplot as plt
import random
import time
import multiprocessing
import os

import cal
import adl
from scipy.stats import chi2

sim = 2000   #number of simulations
NB = 500    #number of data batch
B = 1           #one data per batch
p = 500


# GLM objective
family = "binomial"     #"binomial", "bin","gaussian"
penalty = "l1"  #"scad", "mcp"
Ga=2.7          #2.7, concavatiy of SCAD/MCP (optional)

# for data generation
corst_x = "AR-1"    #"ind", "AR-1"
rho_x = 0.5     #AR-1 correlation 
phi = 1         #noise level for linear model

factor=1

beta01 = 1
beta02 = -1
k = 6        #sparsity

#(adaptive) RADAR tuning perameters
lr=10
R1=1.2
R2=1
lam_list=list(np.logspace(-4, -2, 5, base=10))

T_list1 = [0] + [2 ** i * np.ceil(np.log(p))*4 for i in range(15)]     #*4
T_list2 = [0] + [2 ** i * np.ceil(np.log(p))*4+1 for i in range(15)]    #*4j
start=3

alpha = 0.05
beta_alt =[1]#[-0.5,-0.4,-0.3,-0.2,-0.1,0,0.1,0.2,0.3,0.4,0.5,0.6,0.7,0.8,0.9] #[-0.5,-0.3,-0.1,0.1,0.3,0.5,0.7,0.9]
folder_name = "p500_type1/sim%s_power_p%s_n%s_%s_%s_k%s_%s_" % (sim, p, NB, corst_x, rho_x, k, family)
os.mkdir(folder_name)

rejected = np.zeros((sim,len(beta_alt)) , dtype=bool)

def worker1(num):

    print(f'worker {num} started')

    for u in range(sim):
        
        beta_a=cal.betagenerator(p,k,beta01,beta02)
        beta_a[230] = beta_alt[num]                  # generae data under alternative hypothesis
        X,X_total,y=cal.datagenerator(NB, p, B, phi,corst_x, rho_x, beta_a ,family,np.sqrt(factor),u)

        subset=[230] #90
        
        model=adl.on_ADL(lr,lam_list,subset,T_list1,T_list2,R1*np.linalg.norm(beta_a, ord=1),R2,family,beta_a,penalty,start,Ga)
        #lr=10
        start_time = time.time()
        model.fit( X,y )
        print("---%s-th simulation, worker-%s, %s seconds --- " % (u+1 ,num,(time.time() - start_time)) )

        wald_stat = (((model.beta_de-1)/model.tao)**2).item()
        
        p_value = 1 - chi2.cdf(wald_stat, df=1)
        rejected[u,num] = (p_value < alpha)

    np.save(os.path.join(folder_name, 'slice%s.npy'%(num)), rejected[:,num])

if __name__ == '__main__':

    processes=[]
    for ii in range(len(beta_alt)):
        proc = multiprocessing.Process(target=worker1,args=(ii,))
        processes.append(proc)
        proc.start()

    for p in processes:
        p.join()

    for k in range(len(beta_alt)): 
        rejected[:,k] = np.load(os.path.join(folder_name, 'slice%s.npy'%(k)))

    np.save(os.path.join(folder_name, 'rejected.npy'), rejected)
    plt.figure()
    plt.plot(beta_alt, np.mean(rejected,axis=0))
    plt.xlabel('Alternative Hypothesis')
    plt.ylabel('Power')
    plt.title('Power vs Alternative Hypothesis')
    plt.tight_layout()
    plt.savefig(os.path.join(folder_name, 'wald_test.png') )
    print("finished")