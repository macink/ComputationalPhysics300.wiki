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

![](data:image/png;base64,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)