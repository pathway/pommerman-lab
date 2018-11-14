import numpy as np
coords = np.empty([3,3])
for ii in range(coords.shape[0]):
    for jj in range(coords.shape[0]):
        coords[ii,jj] = ii/100.0+jj
print(coords)

