# Project 9, Global optimization on LJ clusters

## Introduce the basin hopping algorithm:

Basin hopping is a method of optimization that can be applied to a function to find the global minimum.
It is a stepping algorithm and it performs a local minimum computation at each step until the global minimum is found. 


Each iteration performed will produce random coordinates and then the program will either accept or reject this value as the new local minimum based on the given minimized function.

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
* niter_success = will stop when we reach this number of successful minimums
    
I am going to specify a seed so that we can compare the results using different parameters.

```
#For N = 10 atoms
from scipy.optimize import basinhopping

#timer with no speed up improvements
start_none = timeit.default_timer()

N_atom_1 = 10
pos_1 = init_pos(N_atom_1)

#from Lec. 18 HW this was best minimization method
minimizer_1 = {'method': 'BFGS'}
result_1 = basinhopping(total_energy, pos_1, 
                        minimizer_kwargs=minimizer_1, 
                        niter=10, T=2.0,stepsize=3.0, 
                        niter_success=3, seed=1, disp=True)

#Print out true ground state
ground_state_1 = get_pos_from_url(N=10)

stop_none = timeit.default_timer()
print('\n Ground State:', total_energy(ground_state_1))
print('\n Time Elapsed', stop_none - start_none)
```
```
warning: basinhopping: local minimization failure
basinhopping step 0: f -26.4905
warning: basinhopping: local minimization failure
basinhopping step 1: f -26.558 trial_f -26.558 accepted 1  lowest_f -26.558
found new global minimum on step 1 with function value -26.558
basinhopping step 2: f -27.5559 trial_f -27.5559 accepted 1  lowest_f -27.5559
found new global minimum on step 2 with function value -27.5559
basinhopping step 3: f -27.5559 trial_f -19.8215 accepted 0  lowest_f -27.5559
warning: basinhopping: local minimization failure
basinhopping step 4: f -26.5217 trial_f -26.5217 accepted 1  lowest_f -27.5559
warning: basinhopping: local minimization failure
basinhopping step 5: f -26.558 trial_f -26.558 accepted 1  lowest_f -27.5559
warning: basinhopping: local minimization failure
basinhopping step 6: f -27.4468 trial_f -27.4468 accepted 1  lowest_f -27.5559

 Ground State: -28.422531893437565

 Time Elapsed 18.419212580998646
```

According to the documentation, the best temperature is comparable to the difference between the function minimums.
In this case, we can see that the optimal temp would be approximately 0.7.
Let's do it again with this new parameter:

```
#timer with no speed up improvements
start_none = timeit.default_timer()

N_atom_1 = 10
pos_1 = init_pos(N_atom_1)

#from Lec. 18 HW this was best minimization method
minimizer_1 = {'method': 'BFGS'}
result_1 = basinhopping(total_energy, pos_1, 
                        minimizer_kwargs=minimizer_1, 
                        niter=10, T=0.7,stepsize=3.0, 
                        niter_success=3, seed=1, disp=True)

#Print out true ground state
ground_state_1 = get_pos_from_url(N=10)

stop_none = timeit.default_timer()
print('\n Ground State:', total_energy(ground_state_1))
print('\n Time Elapsed', stop_none - start_none)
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
We can see that we were successful in finding the correct ground state after altering the temperature.
Let's move on to a higher number of atoms.
```
#For N = 20 atoms

#Let's first run it to see what the appropriate temp should be

#timer with no speed up improvements
start_none = timeit.default_timer()

N_atom_2 = 20
pos_2 = init_pos(N_atom_2)

#from Lec. 18 HW this was best minimization method
minimizer_1 = {'method': 'BFGS'}
result_2 = basinhopping(total_energy, pos_2, 
                        minimizer_kwargs=minimizer_1, 
                        niter=10, T=2.0,stepsize=3.0, 
                        niter_success=3, seed=1, disp=True)

#Print out true ground state
ground_state_2 = get_pos_from_url(N=20)

stop_none = timeit.default_timer()
print('\n Ground State:', total_energy(ground_state_2))
print('\n Time Elapsed', stop_none - start_none)
```
```
warning: basinhopping: local minimization failure
basinhopping step 0: f -50.6654
basinhopping step 1: f -52.9017 trial_f -52.9017 accepted 1  lowest_f -52.9017
found new global minimum on step 1 with function value -52.9017
warning: basinhopping: local minimization failure
basinhopping step 2: f -51.0506 trial_f -51.0506 accepted 1  lowest_f -52.9017
warning: basinhopping: local minimization failure
basinhopping step 3: f -51.0506 trial_f -35.2638 accepted 0  lowest_f -52.9017
warning: basinhopping: local minimization failure
basinhopping step 4: f -54.948 trial_f -54.948 accepted 1  lowest_f -54.948
found new global minimum on step 4 with function value -54.948
warning: basinhopping: local minimization failure
basinhopping step 5: f -54.948 trial_f -44.0354 accepted 0  lowest_f -54.948
warning: basinhopping: local minimization failure
basinhopping step 6: f -54.948 trial_f -50.746 accepted 0  lowest_f -54.948
warning: basinhopping: local minimization failure
basinhopping step 7: f -55.5869 trial_f -55.5869 accepted 1  lowest_f -55.5869
found new global minimum on step 7 with function value -55.5869
warning: basinhopping: local minimization failure
basinhopping step 8: f -50.6303 trial_f -50.6303 accepted 1  lowest_f -55.5869
warning: basinhopping: local minimization failure
basinhopping step 9: f -53.9682 trial_f -53.9682 accepted 1  lowest_f -55.5869
warning: basinhopping: local minimization failure
basinhopping step 10: f -53.9682 trial_f -52.7073 accepted 0  lowest_f -55.5869

 Ground State: -77.17704248805858

 Time Elapsed 297.1670789810014
```
Let's try to speed up the code since it is begging to take a long time with N=20.
First, let's compare the speed when we add the @jit decoration from numba.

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
```
start_jit = timeit.default_timer()

N_atom_1 = 10
pos_1 = init_pos(N_atom_1)

#from Lec. 18 HW this was best minimization method
minimizer_1 = {'method': 'BFGS'}

#Have to take out success rate because it is stopping too soon
result_1 = basinhopping(total_energy, pos_1, 
                        minimizer_kwargs=minimizer_1, 
                        niter=10, T=0.7,stepsize=3.0, 
                        seed=1, disp=True)

#Print out true ground state
ground_state_1 = get_pos_from_url(N=10)

stop_jit = timeit.default_timer()
print('\n Ground State:', total_energy(ground_state_1))
print('\n Time Elapsed', stop_jit - start_jit)
```
```
basinhopping step 0: f -27.4468
basinhopping step 1: f -26.4184 trial_f -26.4184 accepted 1  lowest_f -27.4468
basinhopping step 2: f -27.5452 trial_f -27.5452 accepted 1  lowest_f -27.5452
found new global minimum on step 2 with function value -27.5452
warning: basinhopping: local minimization failure
basinhopping step 3: f -27.5452 trial_f -27.5452 accepted 1  lowest_f -27.5452
basinhopping step 4: f -27.5559 trial_f -27.5559 accepted 1  lowest_f -27.5559
found new global minimum on step 4 with function value -27.5559
warning: basinhopping: local minimization failure
basinhopping step 5: f -28.4225 trial_f -28.4225 accepted 1  lowest_f -28.4225
found new global minimum on step 5 with function value -28.4225
warning: basinhopping: local minimization failure
basinhopping step 6: f -28.4225 trial_f -26.6233 accepted 0  lowest_f -28.4225
basinhopping step 7: f -27.5559 trial_f -27.5559 accepted 1  lowest_f -28.4225
warning: basinhopping: local minimization failure
basinhopping step 8: f -27.5559 trial_f -26.4644 accepted 0  lowest_f -28.4225
warning: basinhopping: local minimization failure
basinhopping step 9: f -27.4468 trial_f -27.4468 accepted 1  lowest_f -28.4225
basinhopping step 10: f -27.5559 trial_f -27.5559 accepted 1  lowest_f -28.4225

 Ground State: -28.422531893437565

 Time Elapsed 4.556169266001234
```
For N=10 it only took 4.5 seconds compared to the 28 seconds it took when we didn't use numba.

Let's see if we can make the code even faster by vectorization techniques.