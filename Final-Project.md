# Project 9, Global optimization on LJ clusters

## Introduce the basin hopping algorithm:

Basin hopping is a method of optimization that can be applied to a function to find the global minimum.
It is a stepping algorithm and it performs a local minimum computation at each step until the global minimum is found. 


Each iteration performed will produce random coordinates and then the program will either accept or reject this value as the new local minimum based on the given minimized function.

It is based off of the Monte Carlo minimization method because we are taking a lot of random points and checking each point to see if it is less than the previous point.

First, we provide a function that we want to find the global minimum of.
In this case, we want to find the global minimum of our atomic clusters potential energy.
We will use the Lennard-Jones method to calculate the potential.
The Lennard-Jones method calculates the potential energy between each pair of atoms.

Then, once we have the potential, we want to find the total energy of our cluster.
This will be the function that we will perform basin-hopping on.
We will go through the total energy function, at random points and a specified step-size.
Each lowest point will be kept, if the next step is not lower than the previous, then it will be rejected.

Finally, we iterate this method until the ground state (global minimum) is found. There are different parameter that we can manipulate to make basin-hopping more efficient and result in less error.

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
print('\n Ground State:', total_energy(ground_state))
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
Let's do it again with this new parameter:

```
start = timeit.default_timer()

N_atom = 10
pos = init_pos(N_atom)
result = basinhopping(total_energy, pos,  
                        niter=10, T=0.7,stepsize=3.0, 
                        seed=13, disp=True)

#Print out true ground state
ground_state = get_pos_from_url(N=10)

stop = timeit.default_timer()
print('\n Ground State:', total_energy(ground_state))
print('\n Time Elapsed', stop - start)
```
```
warning: basinhopping: local minimization failure
basinhopping step 0: f -26.4429
warning: basinhopping: local minimization failure
basinhopping step 1: f -27.5559 trial_f -27.5559 accepted 1  lowest_f -27.5559
found new global minimum on step 1 with function value -27.5559
warning: basinhopping: local minimization failure
basinhopping step 2: f -28.4225 trial_f -28.4225 accepted 1  lowest_f -28.4225
found new global minimum on step 2 with function value -28.4225
warning: basinhopping: local minimization failure
basinhopping step 3: f -28.4225 trial_f -26.4165 accepted 0  lowest_f -28.4225
warning: basinhopping: local minimization failure
basinhopping step 4: f -28.4225 trial_f -24.1134 accepted 0  lowest_f -28.4225
warning: basinhopping: local minimization failure
basinhopping step 5: f -27.4797 trial_f -27.4797 accepted 1  lowest_f -28.4225
warning: basinhopping: local minimization failure
basinhopping step 6: f -27.5559 trial_f -27.5559 accepted 1  lowest_f -28.4225

 Ground State: -28.422531893437565

 Time Elapsed 18.066429968999728
```
We can see that we were successful in finding the ground state after fewer iterations after altering the temperature.

Let's see if the computation is faster by specifiying an explicit gradient function. 
From Lec. 18 HW, the best methods were BFGS and CG.
Each basin-hopping step will call this local minimization function once.

We can find the minimize functions from Scipy here:
https://docs.scipy.org/doc/scipy/reference/generated/scipy.optimize.minimize.html#scipy.optimize.minimize

```
start = timeit.default_timer()

minimizer_1 = {'method': 'BFGS'}
N_atom = 10
pos = init_pos(N_atom)
result = basinhopping(total_energy, pos, 
                        minimizer_kwargs=minimizer_1, 
                        niter=10, T=0.8,stepsize=3.0, 
                        seed=13, disp=True)

#Print out true ground state
ground_state = get_pos_from_url(N=10)

stop = timeit.default_timer()
print('\n Ground State:', total_energy(ground_state))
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
basinhopping step 5: f -27.4797 trial_f -26.4429 accepted 0  lowest_f -27.4797
basinhopping step 6: f -27.4797 trial_f -25.4434 accepted 0  lowest_f -27.4797
warning: basinhopping: local minimization failure
basinhopping step 7: f -27.4797 trial_f -26.558 accepted 0  lowest_f -27.4797
basinhopping step 8: f -28.4225 trial_f -28.4225 accepted 1  lowest_f -28.4225
found new global minimum on step 8 with function value -28.4225
basinhopping step 9: f -26.5217 trial_f -26.5217 accepted 1  lowest_f -28.4225
warning: basinhopping: local minimization failure
basinhopping step 10: f -26.4921 trial_f -26.4921 accepted 1  lowest_f -28.4225

 Ground State: -28.422531893437565

 Time Elapsed 26.471116134000113
```
We were able to find the ground state much sooner on average and faster computation time when we specified our gradient method. Let's try using the other method that was most successful from Lec. 18 homework.
```
start = timeit.default_timer()

minimizer_2 = {'method': 'CG'}
N_atom = 10
pos = init_pos(N_atom)
result = basinhopping(total_energy, pos, 
                        minimizer_kwargs=minimizer_2, 
                        niter=10, T=0.8,stepsize=3.0, 
                        seed=13, disp=True)

#Print out true ground state
ground_state_1 = get_pos_from_url(N=10)

stop = timeit.default_timer()
print('\n Ground State:', total_energy(ground_state))
print('\n Time Elapsed', stop - start)
```
```
basinhopping step 0: f -27.4797
basinhopping step 1: f -27.4797 trial_f -26.4184 accepted 0  lowest_f -27.4797
basinhopping step 2: f -27.4797 trial_f -27.4797 accepted 1  lowest_f -27.4797
found new global minimum on step 2 with function value -27.4797
basinhopping step 3: f -27.5559 trial_f -27.5559 accepted 1  lowest_f -27.5559
found new global minimum on step 3 with function value -27.5559
basinhopping step 4: f -27.5559 trial_f -25.4075 accepted 0  lowest_f -27.5559
basinhopping step 5: f -27.5559 trial_f -26.558 accepted 0  lowest_f -27.5559
basinhopping step 6: f -27.5559 trial_f -27.5559 accepted 1  lowest_f -27.5559
basinhopping step 7: f -27.5559 trial_f -26.558 accepted 0  lowest_f -27.5559
basinhopping step 8: f -27.5559 trial_f -25.504 accepted 0  lowest_f -27.5559
basinhopping step 9: f -27.4797 trial_f -27.4797 accepted 1  lowest_f -27.5559
basinhopping step 10: f -27.4797 trial_f -25.504 accepted 0  lowest_f -27.5559

 Ground State: -28.422531893437565

 Time Elapsed 56.22692563599958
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
    return L*np.random.random_sample((N*3,))
```
```
start = timeit.default_timer()

N_atom = 10
pos = init_pos(N_atom)
result = basinhopping(total_energy, pos, 
                        minimizer_kwargs=minimizer_1, 
                        niter=10, T=0.8,stepsize=3.0, 
                        seed=13, disp=True)

#Print out true ground state
ground_state_1 = get_pos_from_url(N=10)

stop = timeit.default_timer()
print('\n Ground State:', total_energy(ground_state))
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
                        minimizer_kwargs=minimizer_1, 
                        niter=10, T=2.0,stepsize=3.0, 
                        seed=13, disp=True)

#Print out true ground state
ground_state = get_pos_from_url(N=20)

stop = timeit.default_timer()
print('\n Ground State:', total_energy(ground_state))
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
We can see that the difference between minimas is approximately 3.1. Let's see if we can get the minima by changing the temperature.
```
start = timeit.default_timer()

N_atom = 20
pos = init_pos(N_atom)
result = basinhopping(total_energy, pos, 
                        minimizer_kwargs=minimizer_1, 
                        niter=10, T=3.1,stepsize=3.0, 
                        seed=13, disp=True)

#Print out true ground state
ground_state = get_pos_from_url(N=20)

stop = timeit.default_timer()
print('\n Ground State:', total_energy(ground_state))
print('\n Time Elapsed', stop - start)
```
```
warning: basinhopping: local minimization failure
basinhopping step 0: f -72.5741
warning: basinhopping: local minimization failure
basinhopping step 1: f -72.7365 trial_f -72.7365 accepted 1  lowest_f -72.7365
found new global minimum on step 1 with function value -72.7365
warning: basinhopping: local minimization failure
basinhopping step 2: f -75.3347 trial_f -75.3347 accepted 1  lowest_f -75.3347
found new global minimum on step 2 with function value -75.3347
warning: basinhopping: local minimization failure
basinhopping step 3: f -75.3347 trial_f -71.6365 accepted 0  lowest_f -75.3347
warning: basinhopping: local minimization failure
basinhopping step 4: f -77.177 trial_f -77.177 accepted 1  lowest_f -77.177
found new global minimum on step 4 with function value -77.177
warning: basinhopping: local minimization failure
basinhopping step 5: f -77.177 trial_f -72.6487 accepted 0  lowest_f -77.177
warning: basinhopping: local minimization failure
basinhopping step 6: f -77.177 trial_f -72.0015 accepted 0  lowest_f -77.177
basinhopping step 7: f -77.177 trial_f -72.1586 accepted 0  lowest_f -77.177
warning: basinhopping: local minimization failure
basinhopping step 8: f -77.177 trial_f -77.177 accepted 1  lowest_f -77.177
warning: basinhopping: local minimization failure
basinhopping step 9: f -77.177 trial_f -72.486 accepted 0  lowest_f -77.177
warning: basinhopping: local minimization failure
basinhopping step 10: f -77.177 trial_f -62.9195 accepted 0  lowest_f -77.177

 Ground State: -77.17704248805858

 Time Elapsed 17.13418219199957
```
We can see that we were able to successfully find the ground state by finding the proper temperature.

### For N=30 atoms

Again, let's start with the default temperature of T=2 and go from there to find the appropriate temperature.
```
start = timeit.default_timer()

N_atom = 30
pos = init_pos(N_atom)
result = basinhopping(total_energy, pos, 
                        minimizer_kwargs=minimizer_1, 
                        niter=10, T=2.0,stepsize=3.0, 
                        seed=13, disp=True)

#Print out true ground state
ground_state = get_pos_from_url(N=30)

stop_none = timeit.default_timer()
print('\n Ground State:', total_energy(ground_state))
print('\n Time Elapsed', stop - start)
```
```
warning: basinhopping: local minimization failure
basinhopping step 0: f -119.566
warning: basinhopping: local minimization failure
basinhopping step 1: f -119.566 trial_f -101.04 accepted 0  lowest_f -119.566
warning: basinhopping: local minimization failure
basinhopping step 2: f -124.225 trial_f -124.225 accepted 1  lowest_f -124.225
found new global minimum on step 2 with function value -124.225
warning: basinhopping: local minimization failure
basinhopping step 3: f -124.225 trial_f -122.346 accepted 0  lowest_f -124.225
warning: basinhopping: local minimization failure
basinhopping step 4: f -124.225 trial_f -120.499 accepted 0  lowest_f -124.225
warning: basinhopping: local minimization failure
basinhopping step 5: f -122.962 trial_f -122.962 accepted 1  lowest_f -124.225
warning: basinhopping: local minimization failure
basinhopping step 6: f -122.962 trial_f -119.861 accepted 0  lowest_f -124.225
basinhopping step 7: f -124.435 trial_f -124.435 accepted 1  lowest_f -124.435
found new global minimum on step 7 with function value -124.435
warning: basinhopping: local minimization failure
basinhopping step 8: f -124.435 trial_f -121.109 accepted 0  lowest_f -124.435
warning: basinhopping: local minimization failure
basinhopping step 9: f -124.435 trial_f -123.857 accepted 0  lowest_f -124.435
basinhopping step 10: f -124.435 trial_f -110.376 accepted 0  lowest_f -124.435

 Ground State: -128.28657056294892

 Time Elapsed -285.3819474739994
```
The average change in temperature is about 2.19. Let's try again with our adjusted temperature.

I have also changed the minimize function because the method L-BFGS-B is much faster than BFGS.
The difference is that the parameters are more difficult to find the right ones.

```
start = timeit.default_timer()

N_atom = 30
pos = init_pos(N_atom)
minimizer_3 = {'method':'L-BFGS-B'}
result = basinhopping(total_energy, pos, 
                        minimizer_kwargs=minimizer_3, 
                        niter=50, T=8.5,stepsize=0.5, 
                        seed=13, disp=True)

#Print out true ground state
ground_state = get_pos_from_url(N=30)

stop = timeit.default_timer()
print('\n Ground State:', total_energy(ground_state))
print('\n Time Elapsed', stop - start)
```
```
warning: basinhopping: local minimization failure
basinhopping step 0: f -114.246
warning: basinhopping: local minimization failure
basinhopping step 1: f -123.187 trial_f -123.187 accepted 1  lowest_f -123.187
found new global minimum on step 1 with function value -123.187
basinhopping step 2: f -124.247 trial_f -124.247 accepted 1  lowest_f -124.247
found new global minimum on step 2 with function value -124.247
basinhopping step 3: f -125.458 trial_f -125.458 accepted 1  lowest_f -125.458
found new global minimum on step 3 with function value -125.458
basinhopping step 4: f -122.189 trial_f -122.189 accepted 1  lowest_f -125.458
basinhopping step 5: f -123.4 trial_f -123.4 accepted 1  lowest_f -125.458
warning: basinhopping: local minimization failure
basinhopping step 6: f -122.835 trial_f -122.835 accepted 1  lowest_f -125.458
warning: basinhopping: local minimization failure
basinhopping step 7: f -128.287 trial_f -128.287 accepted 1  lowest_f -128.287
found new global minimum on step 7 with function value -128.287
basinhopping step 8: f -128.287 trial_f -121.023 accepted 0  lowest_f -128.287
warning: basinhopping: local minimization failure
basinhopping step 9: f -128.287 trial_f -125.893 accepted 0  lowest_f -128.287
warning: basinhopping: local minimization failure
basinhopping step 10: f -128.287 trial_f -126.24 accepted 0  lowest_f -128.287
basinhopping step 11: f -128.287 trial_f -124.417 accepted 0  lowest_f -128.287
basinhopping step 12: f -128.287 trial_f -124.116 accepted 0  lowest_f -128.287
basinhopping step 13: f -128.287 trial_f -128.287 accepted 1  lowest_f -128.287
basinhopping step 14: f -121.74 trial_f -121.74 accepted 1  lowest_f -128.287
warning: basinhopping: local minimization failure
basinhopping step 15: f -124.195 trial_f -124.195 accepted 1  lowest_f -128.287
basinhopping step 16: f -120.419 trial_f -120.419 accepted 1  lowest_f -128.287
basinhopping step 17: f -123.547 trial_f -123.547 accepted 1  lowest_f -128.287
basinhopping step 18: f -124.182 trial_f -124.182 accepted 1  lowest_f -128.287
basinhopping step 19: f -124.451 trial_f -124.451 accepted 1  lowest_f -128.287
warning: basinhopping: local minimization failure
basinhopping step 20: f -125.452 trial_f -125.452 accepted 1  lowest_f -128.287
warning: basinhopping: local minimization failure
basinhopping step 21: f -126.377 trial_f -126.377 accepted 1  lowest_f -128.287
basinhopping step 22: f -126.38 trial_f -126.38 accepted 1  lowest_f -128.287
warning: basinhopping: local minimization failure
basinhopping step 23: f -126.38 trial_f -122.916 accepted 0  lowest_f -128.287
warning: basinhopping: local minimization failure
basinhopping step 24: f -123.427 trial_f -123.427 accepted 1  lowest_f -128.287
basinhopping step 25: f -124.096 trial_f -124.096 accepted 1  lowest_f -128.287
warning: basinhopping: local minimization failure
basinhopping step 26: f -123.826 trial_f -123.826 accepted 1  lowest_f -128.287
basinhopping step 27: f -123.826 trial_f -121.856 accepted 0  lowest_f -128.287
warning: basinhopping: local minimization failure
basinhopping step 28: f -120.956 trial_f -120.956 accepted 1  lowest_f -128.287
basinhopping step 29: f -124.32 trial_f -124.32 accepted 1  lowest_f -128.287
warning: basinhopping: local minimization failure
basinhopping step 30: f -126.316 trial_f -126.316 accepted 1  lowest_f -128.287
basinhopping step 31: f -124.974 trial_f -124.974 accepted 1  lowest_f -128.287
warning: basinhopping: local minimization failure
basinhopping step 32: f -125.489 trial_f -125.489 accepted 1  lowest_f -128.287
warning: basinhopping: local minimization failure
basinhopping step 33: f -123.551 trial_f -123.551 accepted 1  lowest_f -128.287
basinhopping step 34: f -123.551 trial_f -121.292 accepted 0  lowest_f -128.287
warning: basinhopping: local minimization failure
basinhopping step 35: f -124.24 trial_f -124.24 accepted 1  lowest_f -128.287
basinhopping step 36: f -126.189 trial_f -126.189 accepted 1  lowest_f -128.287
basinhopping step 37: f -126.189 trial_f -126.189 accepted 1  lowest_f -128.287
basinhopping step 38: f -124.858 trial_f -124.858 accepted 1  lowest_f -128.287
warning: basinhopping: local minimization failure
basinhopping step 39: f -123.344 trial_f -123.344 accepted 1  lowest_f -128.287
warning: basinhopping: local minimization failure
basinhopping step 40: f -122.985 trial_f -122.985 accepted 1  lowest_f -128.287
warning: basinhopping: local minimization failure
basinhopping step 41: f -123.255 trial_f -123.255 accepted 1  lowest_f -128.287
basinhopping step 42: f -123.52 trial_f -123.52 accepted 1  lowest_f -128.287
warning: basinhopping: local minimization failure
basinhopping step 43: f -124.847 trial_f -124.847 accepted 1  lowest_f -128.287
warning: basinhopping: local minimization failure
basinhopping step 44: f -124.604 trial_f -124.604 accepted 1  lowest_f -128.287
basinhopping step 45: f -124.701 trial_f -124.701 accepted 1  lowest_f -128.287
basinhopping step 46: f -128.097 trial_f -128.097 accepted 1  lowest_f -128.287
basinhopping step 47: f -125.485 trial_f -125.485 accepted 1  lowest_f -128.287
warning: basinhopping: local minimization failure
basinhopping step 48: f -125.04 trial_f -125.04 accepted 1  lowest_f -128.287
basinhopping step 49: f -127.378 trial_f -127.378 accepted 1  lowest_f -128.287
adaptive stepsize: acceptance rate 0.820000 target 0.500000 new stepsize 0.555556 old stepsize 0.5
basinhopping step 50: f -121.484 trial_f -121.484 accepted 1  lowest_f -128.287

 Ground State: -128.28657056294892

 Time Elapsed 95.58289121499911
```
Since we could not achieve the proper ground state using the typical techniques because we are dealing with so many atoms, we had to change some things and go by trial and error.
Even though we did 50 iterations, the computation still did not take too long since we change the minimize function.

We found that increasing the temperature and also decreasing the step size made larger jumps which led us to the ground state faster.

### Conclusion

The more atoms you are dealing with, the more difficult it is to find the ground state.
Each different set of atoms will have their own parameters that work best to be able to find the ground state most efficiently.
Sometimes these parameters can be found by simple algorithms and as you go up in the number of atoms, it becomes more difficult.

### Step 3: Plot the energy evolution as a function of steps

Now we will make an array to hold all of our energy values that basin-hopping finds.
From this we will be able to make a plot.
To do this, I will rerun each of our computations for N=10,20, and 30 atoms.
The reason that I didn't do this in the beginning is because I would have to repeat several iterations of of the basin-hopping algorithm to be able to append each energy after each run.
```
import matplotlib.pyplot as plt

N_atom_1 = 10

#Array to store energy history
energy_hist1 = []

#get random initial position
pos_1 = init_pos(N_atom_1)

#perform basin hopping method
for i in range(N_atom_1):
    res1 = basinhopping(total_energy, pos_1, niter=10, 
                       T=0.8, stepsize=3.0, disp=False)
    new1 = res1.fun
    energy_hist1.append(new1)
    
ground_state_1 = get_pos_from_url(N=10)
print('Ground State for N=10:', total_energy(ground_state_1))
    
#Make plot of energy evolution as a function of steps
N10 = plt.plot(energy_hist1, label='N=10')
plt.legend()
plt.xlabel('steps')
plt.ylabel('energy')
plt.show()
```
```
Ground State for N=10: -28.422531893437565
