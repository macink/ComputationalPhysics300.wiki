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