# Project 9, Global optimization on LJ clusters

## Introduce the basin hopping algorithm:

Basin hopping is a method of optimization that can be applied to a function to find the global minimum.
It is a stepping algorithm and it performs a local minimum computation at each step until the global minimum is found. 


Each iteration performed will produce random coordinates and then the program will either accept or reject this value as the new local minimum based on the given minimized function.

It is based off of the Monte Carlo minimization method because we are taking a lot of random points and checking each point to see if it is less than the previous point.

### How do we do this?

First, we provide a function that we want to find the global minimum of.
In this case, we want to find the global minimum of our atomic clusters total energy.
We will use the Lennard-Jones method to calculate the potential.
The Lennard-Jones method calculates the potential energy between each pair of atoms.

Then, once we have the potential, we want to find the total energy of our cluster.
This will be the function that we will perform basin-hopping on.
We will go through the total energy function, at random points and a specified step-size.
Each lowest point will be kept, if the next step is not lower than the previous, then it will be rejected.
We find the local minima at each step based on our specified optimization function.

Finally, we iterate this method until the ground state (global minimum) is found. There are different parameters that we can manipulate to make basin-hopping more efficient and result in less error.

### Step 1: Write functions

Let's use the code from our Lectures to get the required functions that we will need to do the basin hopping.

We will need functions to:
* Calculate the Lennard-Jones potential
* Calculate the total energy of our configuration
* Generate a random initial position
* Read the data from website to get the actual minimum for comparison

```
import numpy as np
import requests
import timeit

def LJ(r):
    '''
    function that returns the Lennard-Jones potential
    r = distance between atoms
    '''
    r6 = r**6
    r12 = r6*r6
    V = 4*(1/r12 - 1/r6)
    return V

def total_energy(positions):
    '''
    function to calculate the total energy
    positions = array to represent the atomic positions
    returns the total energy
    '''
    E = 0
    N_atom = int(len(positions)/3)

    for i in range(N_atom-1):
        for j in range(i+1, N_atom):
            pos1 = positions[i*3:(i+1)*3]
            pos2 = positions[j*3:(j+1)*3]
            dist = np.linalg.norm(pos1-pos2)
            E += LJ(dist)
    return E
            
def init_pos(N, L=5):
    '''
    function to give us random starting coordinates
    '''
    np.random.seed(13)
    return L*np.random.random_sample((N*3,))

def get_pos_from_url(address='http://doye.chem.ox.ac.uk/jon/structures/LJ/points/',N=6):
    '''
    function to get data from ground state of LJ clusters
    '''
    url_address = address + str(N)
    data_str = requests.get(url_address).text
    return parse_url_text(data_str)    
    
def parse_url_text(data_str):
    x_array = []
    text = data_str.split('\n')
    for line in text:
        [x_array.append(float(i)) for i in line.split()]
    return np.array(x_array)
```

### Step 2: Choose three numbers between 10 and 30.

I will choose 10,20, and 30 and apply the basin-hopping algorithm.
Then I will go from there to find the parameters that lead to the ground state.

We can look at SciPy's documentation to help us understand the parameters of the Basin Hopping function:

https://docs.scipy.org/doc/scipy/reference/generated/scipy.optimize.basinhopping.html

We can see from the documentation that there are a lot of parameters we can manipulate.
The ones that I am going to use are:

* niter = number of basin-hopping iterations
* T = (float) the temperature for the accepting criteria
   * if temp is high, we will make large jumps
   * if temp is low, we will make small jumps
   * Optimal temperature should be around phase transition
        (see https://aip.scitation.org/doi/full/10.1063/1.4893344)
* stepsize = the step size used for each random step
* minimizer_kwargs = specify minimization for more efficiency
    
I am going to specify a seed so that we can compare the results using different parameters.

Let's first start with no optimization techniques and compare the computation time.

### For N =10 atoms

```
from scipy.optimize import basinhopping

start = timeit.default_timer()

N_atom = 10
pos = init_pos(N_atom)
result = basinhopping(total_energy, pos,
                        niter=10, T=2.0,stepsize=3.0, 
                        seed=13, disp=True)

#Print out true ground state
ground_state = get_pos_from_url(N=10)

stop = timeit.default_timer()
print('\n True Ground State:', total_energy(ground_state))
print('\n Time Elapsed', stop - start)
```
```
basinhopping step 0: f -27.4797
basinhopping step 1: f -27.4797 trial_f -27.4797 accepted 1  lowest_f -27.4797
basinhopping step 2: f -26.5217 trial_f -26.5217 accepted 1  lowest_f -27.4797
warning: basinhopping: local minimization failure
basinhopping step 3: f -26.4429 trial_f -26.4429 accepted 1  lowest_f -27.4797
warning: basinhopping: local minimization failure
basinhopping step 4: f -27.4797 trial_f -27.4797 accepted 1  lowest_f -27.4797
warning: basinhopping: local minimization failure
basinhopping step 5: f -26.4429 trial_f -26.4429 accepted 1  lowest_f -27.4797
warning: basinhopping: local minimization failure
basinhopping step 6: f -27.1149 trial_f -27.1149 accepted 1  lowest_f -27.4797
basinhopping step 7: f -27.1149 trial_f -27.1149 accepted 1  lowest_f -27.4797
basinhopping step 8: f -27.1149 trial_f -23.1708 accepted 0  lowest_f -27.4797
warning: basinhopping: local minimization failure
basinhopping step 9: f -26.5955 trial_f -26.5955 accepted 1  lowest_f -27.4797
warning: basinhopping: local minimization failure
basinhopping step 10: f -26.5217 trial_f -26.5217 accepted 1  lowest_f -27.4797

 Ground State: -28.422531893437565

 Time Elapsed 32.35209479599871
```

According to the documentation, the best temperature is comparable to the difference between the function minimums.
In this case, we can see that the optimal temp would be approximately 0.8.
We will also lower the step size.

Let's do it again with these new parameters:

```
start = timeit.default_timer()

N_atom = 10
pos = init_pos(N_atom)
result = basinhopping(total_energy, pos,  
                        niter=10, T=0.8,stepsize=2.0, 
                        seed=13, disp=True)

#Print out true ground state
ground_state = get_pos_from_url(N=10)

stop = timeit.default_timer()
print('\n True Ground State:', total_energy(ground_state))
print('\n Time Elapsed', stop - start)
```
```
basinhopping step 0: f -27.4797
warning: basinhopping: local minimization failure
basinhopping step 1: f -27.4797 trial_f -27.4797 accepted 1  lowest_f -27.4797
basinhopping step 2: f -27.4797 trial_f -27.4797 accepted 1  lowest_f -27.4797
warning: basinhopping: local minimization failure
basinhopping step 3: f -26.4429 trial_f -26.4429 accepted 1  lowest_f -27.4797
warning: basinhopping: local minimization failure
basinhopping step 4: f -27.4797 trial_f -27.4797 accepted 1  lowest_f -27.4797
warning: basinhopping: local minimization failure
basinhopping step 5: f -27.4797 trial_f -26.4165 accepted 0  lowest_f -27.4797
warning: basinhopping: local minimization failure
basinhopping step 6: f -27.1149 trial_f -27.1149 accepted 1  lowest_f -27.4797
basinhopping step 7: f -27.1149 trial_f -9.10386 accepted 0  lowest_f -27.4797
warning: basinhopping: local minimization failure
basinhopping step 8: f -27.4468 trial_f -27.4468 accepted 1  lowest_f -27.4797
warning: basinhopping: local minimization failure
basinhopping step 9: f -28.4225 trial_f -28.4225 accepted 1  lowest_f -28.4225
found new global minimum on step 9 with function value -28.4225
basinhopping step 10: f -28.4225 trial_f -19.8215 accepted 0  lowest_f -28.4225

 True Ground State: -28.422531893437565

 Time Elapsed 24.23385757200049
```
We can see that we were successful in finding the ground state after fewer iterations after altering the temperature.

Let's see if the computation is faster by specifiying an explicit gradient function. 
From Lec. 18 HW, the best methods were BFGS and CG.
Each basin-hopping step will call this local minimization function once.

We can find the minimize functions from Scipy here:
https://docs.scipy.org/doc/scipy/reference/generated/scipy.optimize.minimize.html#scipy.optimize.minimize

```
start = timeit.default_timer()

N_atom = 10
pos = init_pos(N_atom)
result = basinhopping(total_energy, pos, 
                        minimizer_kwargs={'method': 'BFGS'}, 
                        niter=10, T=0.8,stepsize=2.0, 
                        seed=13, disp=True)

#Print out true ground state
ground_state = get_pos_from_url(N=10)

stop = timeit.default_timer()
print('\n  True Ground State:', total_energy(ground_state))
print('\n Time Elapsed', stop - start)
```
```
basinhopping step 0: f -27.4797
warning: basinhopping: local minimization failure
basinhopping step 1: f -27.4797 trial_f -27.4797 accepted 1  lowest_f -27.4797
basinhopping step 2: f -27.4797 trial_f -27.4797 accepted 1  lowest_f -27.4797
warning: basinhopping: local minimization failure
basinhopping step 3: f -26.4429 trial_f -26.4429 accepted 1  lowest_f -27.4797
warning: basinhopping: local minimization failure
basinhopping step 4: f -27.4797 trial_f -27.4797 accepted 1  lowest_f -27.4797
warning: basinhopping: local minimization failure
basinhopping step 5: f -27.4797 trial_f -26.4165 accepted 0  lowest_f -27.4797
warning: basinhopping: local minimization failure
basinhopping step 6: f -27.1149 trial_f -27.1149 accepted 1  lowest_f -27.4797
basinhopping step 7: f -27.1149 trial_f -9.10386 accepted 0  lowest_f -27.4797
warning: basinhopping: local minimization failure
basinhopping step 8: f -27.4468 trial_f -27.4468 accepted 1  lowest_f -27.4797
warning: basinhopping: local minimization failure
basinhopping step 9: f -28.4225 trial_f -28.4225 accepted 1  lowest_f -28.4225
found new global minimum on step 9 with function value -28.4225
basinhopping step 10: f -28.4225 trial_f -19.8215 accepted 0  lowest_f -28.4225

 True Ground State: -28.422531893437565

 Time Elapsed 22.81443313100135
```
We were able to find the ground state much sooner on average and faster computation time when we specified our gradient method. Let's try using the other method that was most successful from Lec. 18 homework.
```
start = timeit.default_timer()

N_atom = 10
pos = init_pos(N_atom)
result = basinhopping(total_energy, pos, 
                        minimizer_kwargs={'method': 'CG'}, 
                        niter=10, T=0.8,stepsize=2.0, 
                        seed=13, disp=True)

#Print out true ground state
ground_state_1 = get_pos_from_url(N=10)

stop = timeit.default_timer()
print('\n True Ground State:', total_energy(ground_state))
print('\n Time Elapsed', stop - start)
```
```
basinhopping step 0: f -27.4797
basinhopping step 1: f -27.4797 trial_f -27.4797 accepted 1  lowest_f -27.4797
basinhopping step 2: f -27.5559 trial_f -27.5559 accepted 1  lowest_f -27.5559
found new global minimum on step 2 with function value -27.5559
basinhopping step 3: f -27.5223 trial_f -27.5223 accepted 1  lowest_f -27.5559
basinhopping step 4: f -27.5223 trial_f -26.3287 accepted 0  lowest_f -27.5559
basinhopping step 5: f -27.5223 trial_f -26.4165 accepted 0  lowest_f -27.5559
basinhopping step 6: f -27.5559 trial_f -27.5559 accepted 1  lowest_f -27.5559
found new global minimum on step 6 with function value -27.5559
basinhopping step 7: f -27.5559 trial_f -26.5314 accepted 0  lowest_f -27.5559
basinhopping step 8: f -27.4468 trial_f -27.4468 accepted 1  lowest_f -27.5559
basinhopping step 9: f -27.5559 trial_f -27.5559 accepted 1  lowest_f -27.5559
basinhopping step 10: f -27.5559 trial_f -26.3287 accepted 0  lowest_f -27.5559

  True Ground State: -28.422531893437565

 Time Elapsed 34.82120421000036
```
The CG method is typically successful at finding the ground state however, the computational time is costs is much more.
So we can see that best method is BFGS, so this is what we will use.

We were able to cut a few seconds off of our computation time by explicitly stating these parameters.
Now let's speed up our code using the @jit decoration from numba and see how much faster the computation is.
```
from numba import jit

@jit
def LJ(r):
    '''
    function that returns the Lennard-Jones potential
    r = distance between atoms
    '''
    r6 = r**6
    r12 = r6*r6
    V = 4*(1/r12 - 1/r6)
    return V

@jit
def total_energy(positions):
    '''
    function to calculate the total energy
    positions = array to represent the atomic positions
    returns the total energy
    '''
    E = 0
    N_atom = int(len(positions)/3)

    for i in range(N_atom-1):
        for j in range(i+1, N_atom):
            pos1 = positions[i*3:(i+1)*3]
            pos2 = positions[j*3:(j+1)*3]
            dist = np.linalg.norm(pos1-pos2)
            E += LJ(dist)
    return E

@jit
def init_pos(N, L=5):
    '''
    function to give us random starting coordinates
    '''
    np.random.seed(13)
    return L*np.random.random_sample((N*3,))
```
```
start = timeit.default_timer()

N_atom = 10
pos = init_pos(N_atom)
result = basinhopping(total_energy, pos, 
                        minimizer_kwargs={'method': 'BFGS'}, 
                        niter=10, T=0.8,stepsize=2.0, 
                        seed=13, disp=True)

#Print out true ground state
ground_state_1 = get_pos_from_url(N=10)

stop = timeit.default_timer()
print('\n True Ground State:', total_energy(ground_state))
print('\n Time Elapsed', stop - start)
```
```
basinhopping step 0: f -27.5559
warning: basinhopping: local minimization failure
basinhopping step 1: f -27.4797 trial_f -27.4797 accepted 1  lowest_f -27.5559
warning: basinhopping: local minimization failure
basinhopping step 2: f -27.4797 trial_f -27.4797 accepted 1  lowest_f -27.5559
warning: basinhopping: local minimization failure
basinhopping step 3: f -26.4184 trial_f -26.4184 accepted 1  lowest_f -27.5559
warning: basinhopping: local minimization failure
basinhopping step 4: f -27.5223 trial_f -27.5223 accepted 1  lowest_f -27.5559
basinhopping step 5: f -27.5223 trial_f -26.5217 accepted 0  lowest_f -27.5559
warning: basinhopping: local minimization failure
basinhopping step 6: f -28.4225 trial_f -28.4225 accepted 1  lowest_f -28.4225
found new global minimum on step 6 with function value -28.4225
basinhopping step 7: f -28.4225 trial_f -27.4797 accepted 0  lowest_f -28.4225
basinhopping step 8: f -28.4225 trial_f -18.7782 accepted 0  lowest_f -28.4225
warning: basinhopping: local minimization failure
basinhopping step 9: f -26.4184 trial_f -26.4184 accepted 1  lowest_f -28.4225
warning: basinhopping: local minimization failure
basinhopping step 10: f -27.5223 trial_f -27.5223 accepted 1  lowest_f -28.4225

 Ground State: -28.422531893437565

 Time Elapsed 3.048211454999546
```

Combining all of these parameters and the jit decoration, we are able to cut off about 20 seconds of computation time.

### For N=20 atoms

First we will run the code with our default temperature T=2, then we can calculate the best temperature. We will continue to use our BFGS method to help speed things up.

Before I added the jit decorations, the computation time was almost 300 seconds for N=20. 

```
start = timeit.default_timer()

N_atom = 20
pos = init_pos(N_atom)
result = basinhopping(total_energy, pos, 
                        minimizer_kwargs={'method': 'BFGS'}, 
                        niter=10, T=2.0,stepsize=3.0, 
                        seed=13, disp=True)

#Print out true ground state
ground_state = get_pos_from_url(N=20)

stop = timeit.default_timer()
print('\n True Ground State:', total_energy(ground_state))
print('\n Time Elapsed', stop - start)
```
```
warning: basinhopping: local minimization failure
basinhopping step 0: f -63.2849
warning: basinhopping: local minimization failure
basinhopping step 1: f -66.4462 trial_f -66.4462 accepted 1  lowest_f -66.4462
found new global minimum on step 1 with function value -66.4462
basinhopping step 2: f -69.4456 trial_f -69.4456 accepted 1  lowest_f -69.4456
found new global minimum on step 2 with function value -69.4456
warning: basinhopping: local minimization failure
basinhopping step 3: f -70.1709 trial_f -70.1709 accepted 1  lowest_f -70.1709
found new global minimum on step 3 with function value -70.1709
warning: basinhopping: local minimization failure
basinhopping step 4: f -70.1709 trial_f -65.3701 accepted 0  lowest_f -70.1709
basinhopping step 5: f -70.1709 trial_f -65.8402 accepted 0  lowest_f -70.1709
warning: basinhopping: local minimization failure
basinhopping step 6: f -70.1709 trial_f -67.278 accepted 0  lowest_f -70.1709
warning: basinhopping: local minimization failure
basinhopping step 7: f -70.1709 trial_f -66.2123 accepted 0  lowest_f -70.1709
basinhopping step 8: f -70.1709 trial_f -62.6792 accepted 0  lowest_f -70.1709
warning: basinhopping: local minimization failure
basinhopping step 9: f -70.1709 trial_f -64.1645 accepted 0  lowest_f -70.1709
warning: basinhopping: local minimization failure
basinhopping step 10: f -70.1709 trial_f -44.2459 accepted 0  lowest_f -70.1709

 Ground State: -77.17704248805858

 Time Elapsed 16.236262571001134
```
We can see that the difference between minimas is approximately 3.1. Let's see if we can get the minima by changing the temperature, step size and iterations.
```
start = timeit.default_timer()

N_atom = 20
pos = init_pos(N_atom)
result = basinhopping(total_energy, pos, 
                        minimizer_kwargs={'method': 'L-BFGS-B'}, 
                        niter=15, T=3.5,stepsize=0.5, 
                        seed=13, disp=True)

#Print out true ground state
ground_state = get_pos_from_url(N=20)

stop = timeit.default_timer()
print('\n True Ground State:', total_energy(ground_state))
print('\n Time Elapsed', stop - start)
```
```
warning: basinhopping: local minimization failure
basinhopping step 0: f -70.5796
basinhopping step 1: f -70.5796 trial_f -70.5796 accepted 1  lowest_f -70.5796
found new global minimum on step 1 with function value -70.5796
basinhopping step 2: f -72.1744 trial_f -72.1744 accepted 1  lowest_f -72.1744
found new global minimum on step 2 with function value -72.1744
basinhopping step 3: f -72.9415 trial_f -72.9415 accepted 1  lowest_f -72.9415
found new global minimum on step 3 with function value -72.9415
basinhopping step 4: f -74.5624 trial_f -74.5624 accepted 1  lowest_f -74.5624
found new global minimum on step 4 with function value -74.5624
basinhopping step 5: f -72.7228 trial_f -72.7228 accepted 1  lowest_f -74.5624
basinhopping step 6: f -72.405 trial_f -72.405 accepted 1  lowest_f -74.5624
basinhopping step 7: f -72.5478 trial_f -72.5478 accepted 1  lowest_f -74.5624
basinhopping step 8: f -75.6384 trial_f -75.6384 accepted 1  lowest_f -75.6384
found new global minimum on step 8 with function value -75.6384
basinhopping step 9: f -75.2294 trial_f -75.2294 accepted 1  lowest_f -75.6384
basinhopping step 10: f -76.2101 trial_f -76.2101 accepted 1  lowest_f -76.2101
found new global minimum on step 10 with function value -76.2101
basinhopping step 11: f -77.177 trial_f -77.177 accepted 1  lowest_f -77.177
found new global minimum on step 11 with function value -77.177
basinhopping step 12: f -72.9811 trial_f -72.9811 accepted 1  lowest_f -77.177
basinhopping step 13: f -74.836 trial_f -74.836 accepted 1  lowest_f -77.177
basinhopping step 14: f -74.836 trial_f -74.7325 accepted 0  lowest_f -77.177
basinhopping step 15: f -74.836 trial_f -71.8501 accepted 0  lowest_f -77.177

 True Ground State: -77.17704248805858

 Time Elapsed 7.315159026000401
```
We can see that we were able to successfully find the ground state by altering the parameters.
When we move on to higher number of atoms, the L-BFGS-B method seems to work better for finding the local minima.
When we use this minimizer method, we have to increase the temperature more than usual and decrease the step size more as well.

### For N=30 atoms

Again, let's start with the default temperature of T=2 and go from there to find the appropriate temperature.
```
start = timeit.default_timer()

N_atom = 30
pos = init_pos(N_atom)
result = basinhopping(total_energy, pos, 
                        minimizer_kwargs={'method':'BFGS'}, 
                        niter=10, T=2.0,stepsize=3.0, 
                        seed=13, disp=True)

#Print out true ground state
ground_state = get_pos_from_url(N=30)

stop = timeit.default_timer()
print('\n True Ground State:', total_energy(ground_state))
print('\n Time Elapsed', stop - start)
```
```
basinhopping step 0: f -108.446
basinhopping step 1: f -110.866 trial_f -110.866 accepted 1  lowest_f -110.866
found new global minimum on step 1 with function value -110.866
warning: basinhopping: local minimization failure
basinhopping step 2: f -110.741 trial_f -110.741 accepted 1  lowest_f -110.866
warning: basinhopping: local minimization failure
basinhopping step 3: f -110.741 trial_f -108.102 accepted 0  lowest_f -110.866
basinhopping step 4: f -110.741 trial_f -99.7211 accepted 0  lowest_f -110.866
warning: basinhopping: local minimization failure
basinhopping step 5: f -110.741 trial_f -80.8204 accepted 0  lowest_f -110.866
warning: basinhopping: local minimization failure
basinhopping step 6: f -110.741 trial_f -107.124 accepted 0  lowest_f -110.866
warning: basinhopping: local minimization failure
basinhopping step 7: f -110.741 trial_f -94.1895 accepted 0  lowest_f -110.866
warning: basinhopping: local minimization failure
basinhopping step 8: f -110.741 trial_f -89.0542 accepted 0  lowest_f -110.866
warning: basinhopping: local minimization failure
basinhopping step 9: f -110.741 trial_f -102.306 accepted 0  lowest_f -110.866
warning: basinhopping: local minimization failure
basinhopping step 10: f -110.741 trial_f -107.375 accepted 0  lowest_f -110.866

 True Ground State: -128.28657056294892

 Time Elapsed 120.85548271399966
```
The average change in temperature is about 2.9.
We can see that using the BFGS method is slow due to the amont of atoms that we have.
Changing to the L-BFGS-B method will speed things up.
So, we will also have to increase the temperature more than the average change and decrease the step size.
```
start = timeit.default_timer()

N_atom = 30
pos = init_pos(N_atom)
result = basinhopping(total_energy, pos, 
                        minimizer_kwargs={'method':'L-BFGS-B'}, 
                        niter=15, T=18.5,stepsize=0.6, 
                        seed=13, disp=True)

#Print out true ground state
ground_state = get_pos_from_url(N=30)

stop = timeit.default_timer()
print('\n True Ground State:', total_energy(ground_state))
print('\n Time Elapsed', stop - start)
```
```
warning: basinhopping: local minimization failure
basinhopping step 0: f -105.151
warning: basinhopping: local minimization failure
basinhopping step 1: f -108.931 trial_f -108.931 accepted 1  lowest_f -108.931
found new global minimum on step 1 with function value -108.931
warning: basinhopping: local minimization failure
basinhopping step 2: f -109.42 trial_f -109.42 accepted 1  lowest_f -109.42
found new global minimum on step 2 with function value -109.42
warning: basinhopping: local minimization failure
basinhopping step 3: f -105.714 trial_f -105.714 accepted 1  lowest_f -109.42
warning: basinhopping: local minimization failure
basinhopping step 4: f -111.347 trial_f -111.347 accepted 1  lowest_f -111.347
found new global minimum on step 4 with function value -111.347
warning: basinhopping: local minimization failure
basinhopping step 5: f -125.789 trial_f -125.789 accepted 1  lowest_f -125.789
found new global minimum on step 5 with function value -125.789
basinhopping step 6: f -125.483 trial_f -125.483 accepted 1  lowest_f -125.789
warning: basinhopping: local minimization failure
basinhopping step 7: f -126.013 trial_f -126.013 accepted 1  lowest_f -126.013
found new global minimum on step 7 with function value -126.013
basinhopping step 8: f -126.688 trial_f -126.688 accepted 1  lowest_f -126.688
found new global minimum on step 8 with function value -126.688
warning: basinhopping: local minimization failure
basinhopping step 9: f -128.287 trial_f -128.287 accepted 1  lowest_f -128.287
found new global minimum on step 9 with function value -128.287
warning: basinhopping: local minimization failure
basinhopping step 10: f -125.122 trial_f -125.122 accepted 1  lowest_f -128.287
basinhopping step 11: f -124.433 trial_f -124.433 accepted 1  lowest_f -128.287
basinhopping step 12: f -124.433 trial_f -122.006 accepted 0  lowest_f -128.287
warning: basinhopping: local minimization failure
basinhopping step 13: f -123.795 trial_f -123.795 accepted 1  lowest_f -128.287
warning: basinhopping: local minimization failure
basinhopping step 14: f -124.684 trial_f -124.684 accepted 1  lowest_f -128.287
basinhopping step 15: f -126.774 trial_f -126.774 accepted 1  lowest_f -128.287

 True Ground State: -128.28657056294892

 Time Elapsed 35.06388747299934
```
We found that increasing the temperature and also decreasing the step size made larger jumps which led us to the ground state faster.
We were able to successfully find the ground state quickly and with few iterations even though we have a large number of atoms.

### Conclusion

The more atoms you are dealing with, the more difficult it is to find the ground state.
Each different set of atoms will have their own parameters that work best to be able to find the ground state most efficiently.
Sometimes these parameters can be found by simple algorithms but as you go up in the number of atoms, it becomes more difficult and you have to resort to trial-and-error methods.

### Step 3: Plot the energy evolution as a function of steps

Now we will make an array to hold all of our energy values that basin-hopping finds.
From this we will be able to make a plot.
To do this, I will rerun each of our computations for N=10,20, and 30 atoms.
The reason that I didn't do this in the beginning is because I would have to repeat several iterations of of the basin-hopping algorithm to be able to append each energy after each run.

I have left this to the page with my code because I cannot figure out how to put my output images of the plots on this wiki page.

![data:image/png;base64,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%0A](https://github.com/macink/ComputationalPhysics300/blob/master/Projects/Final_Project.ipynb)