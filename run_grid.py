import numpy as np
import matplotlib.pyplot as plt
import random
import time
import multiprocessing
import os

import cal
import adl

sim = 500   #number of simulations
NB = 1000     #number of data batch
B = 1           #one data per batch
p = 20000


# GLM objective
family = "binomial"     #"binomial", "bin","gaussian"
penalty = "mcp"  #"scad", "mcp"
Ga=2.7          #2.7, concavatiy of SCAD/MCP (optional)

# for data generation
corst_x = "AR-1"    #"ind", "AR-1"
rho_x = 0.5     #AR-1 correlation 
phi = 1         #noise level

factor=1

beta01 = 1
beta02 = 0.8
beta03 = 0.6
beta04 = 0.4
beta05 = 0.2
k = 20         #sparsity

#(adaptive) RADAR tuning perameters
lr=10      #
lam_coef=1  #0.5
R1_list=[1.2]     # for RADAR, multiple of beta* L1 norm    if p in 500 to 1000 , set R1=[1.3,1.4,1.5]
R2_list=[1]     # for adaptive RADAR
lam_list=list(lam_coef*np.logspace(-4, -2, 5, base=10))#[0.30,0.35,0.40,0.45]#    #[0.01,0.02,0.03,0.04,0.05]
T=4

T_list1 = [0] + [2 ** i * np.ceil(np.log(p))*T for i in range(15)]     #*4
T_list2 = [0] + [2 ** i * np.ceil(np.log(p))*T+1 for i in range(15)]    #*4j
start=3

#XX = np.load('XX_.npy') #load data from folder (optional)
#yy=np.load('yy_.npy')
#B0=np.load('B0_.npy')

def worker1(num):

    print(f'worker {num} started')
    R1_0=R1_list[num // len(R2_list)]
    R2_0=R2_list[num % len(R2_list)]

    folder_name = "sim%s_grid_p%s_n%s_%s_%s_k%s_%s_lr(%s)_R(%s)_Rldp(%s)_T(%s)_lam(%s)_(%s)Sig_beta(%s,%s)_%s_start%s" % (sim, p, NB, corst_x, rho_x, k, family,lr,R1_0,R2_0,T,lam_coef,factor,beta01,beta02,penalty,start)
    data_folder = "%s/data" % (folder_name)
    os.mkdir(folder_name)
    os.mkdir(data_folder)

    LB= []
    UB=[]
    DEBETA=[]
    TAO=[]
    Summary= []
    Ti=[]
    BETABAR = []

    XX=[]
    yy=[]
    B0=[]
    for u in range(sim):
        
        beta0=cal.betagenerator2(p,k,beta01,beta02,beta03,beta04,beta05)
        X,X_total,y=cal.datagenerator(NB, p, B, phi,corst_x, rho_x, beta0,family,np.sqrt(factor),u)

        #np.savetxt("%s/%s_X.csv"%(data_folder,(u+1)), X_total, delimiter=",")   #save data in csv format (optional)
        #np.savetxt("%s/%s_y.csv"%(data_folder,(u+1)), y.reshape(NB).tolist(), delimiter=",")
        #np.savetxt("%s/%s_beta0.csv"%(data_folder,(u+1)), beta0.reshape(p).tolist(), delimiter=",")
        
        #XX.append(X)
        #yy.append(y)
        #B0.append(beta0)
        random.seed(2024)
        a0 = random.sample(np.where((beta0 == 0))[0].tolist(), 4)  #pick 4 coefficients from each set
        a1 = random.sample(np.where((beta0 == beta01))[0].tolist(), 4)
        a2 = random.sample(np.where((beta0 == beta02))[0].tolist(), 4)
        a3 = random.sample(np.where((beta0 == beta03))[0].tolist(), 4)
        a4 = random.sample(np.where((beta0 == beta04))[0].tolist(), 4)
        a5 = random.sample(np.where((beta0 == beta05))[0].tolist(), 4)
        random.seed()

        subset=a0+a1+a2+a3+a4+a5
        
        model=adl.on_ADL(lr,lam_list,subset,T_list1,T_list2,R1_0*np.linalg.norm(beta0, ord=1),R2_0,family,beta0,penalty,start,Ga)
        #lr=10
        start_time = time.time()
        model.fit( X,y )
        Ti.append((time.time() - start_time))
        print("---%s-th simulation, worker-%s, %s seconds --- R1-%s;R2-%s" % (u+1 ,num,(time.time() - start_time),R1_0,R2_0) )

        report=[int(np.ceil((NB/10)*(i+1)-1)) for i in range(10)]   #record summary in 10 steps
        E=cal.summary2(model.debeta_trajec,model.lb_trajec,model.ub_trajec,model.tao_trajec,np.arange(NB),beta0,subset,beta01,beta02,beta03,beta04,beta05)
        Summary.append(E)
        DEBETA.append(model.debeta_trajec)
        LB.append(model.lb_trajec)
        UB.append(model.ub_trajec)
        TAO.append(model.tao_trajec)
        BETABAR.append(model.beta_bar[model.subset])
        

    #np.save(os.path.join(folder_name,'XX_.npy'),np.array(XX))
    #np.save(os.path.join(folder_name,'yy_.npy'), np.array(yy))
    #np.save(os.path.join(folder_name,'B0_.npy'), np.array(B0))
    np.save(os.path.join(folder_name, 'lb.npy'), LB)
    np.save(os.path.join(folder_name, 'ub.npy'), UB) 
    np.save(os.path.join(folder_name, 'debeta.npy'), DEBETA)
    np.save(os.path.join(folder_name, 'tao.npy'), TAO) 
    with open(os.path.join(folder_name, "summary.txt"), "w") as f:  # creat text file and write results in
        f.write(str([np.mean(np.array(Summary),axis=0)[:,report],np.mean(np.array(Ti))]))
        
    with open(os.path.join(folder_name, "STDs.txt"), "w") as f:  # creat text file and write results in
        f.write(str(cal.print_std(np.array(DEBETA),report)))
    #print(np.mean(np.array(Summary),axis=1)[:,report])

    cal.plot1_k20(DEBETA,LB,UB,NB,p,T_list1,folder_name)

    #cal.hist_Kolmogorov_Smirnov(np.array(BETABAR).reshape(sim, len(subset)),folder_name,"betabar_Kolmogorov-Smirnov_test.png")
    #cal.hist_Kolmogorov_Smirnov(np.array(DEBETA)[:,:,-1],folder_name,"debata_Kolmogorov-Smirnov_test.png")
    #cal.Wald_test(np.array(DEBETA)[:,3,-1],np.array(TAO)[:,3,-1],[0,0.1,0.2,0.3,0.4,0.5,0.6,0.7,0.8,0.9,1],0.05,folder_name,"wald_test_1.png")
    
    #cal.print_std(np.array(DEBETA),report)
    #CP=np.mean(np.array(Summary),axis=0)[0]    #plot coverage probability againt time
    #cal.plot2(CP,folder_name)


# Check if this script is being run as the main program.
if __name__ == '__main__':

    processes=[]
    for ii in range(len(R1_list)*len(R2_list)): #len(Rldp_list)*len(lr_list)
        proc = multiprocessing.Process(target=worker1,args=(ii,))
        processes.append(proc)
        proc.start()

    for p in processes:
        p.join()

    print("finished")