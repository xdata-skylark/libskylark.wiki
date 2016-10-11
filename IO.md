# Elemental

Make sure you have installed in your system:
* Elemental 0.81 with its SWIG python bindings
* HDF5 1.8.11
* h5py 2.2.0b1

For HDF5 and h5py follow the build/install instructions in [http://www.h5py.org/docs/topics/mpi.html]    

## From HDF5 disk data to Elemental distributed matrices

We assume that our matrix data ships as an HDF5 file containing two `datasets`:

* `shape`: a 1-D array of two elements containing the height and width of our dense matrix
* `data`: a 1-D array containing the matrix entries in a column-major traversal ordering

We need a way for each process to index into the `data` array independently and in parallel in order to build its local part of the distributed matrix. This is accomplished by reusing indexing calculations in `Set()` methods in Elemental for each of its distribution schemes. Currently this is implemented in python (to be used in a parallel setting through `mpi4py`). As an example, here is the code snippet for the [MC, MR] distribution:

```py
def indexer_MC_MR(A):    
    vc_rank = A.Grid.VCRank
    col_alignment = A.ColAlignment
    row_alignment = A.RowAlignment
    col_stride = A.ColStride
    row_stride = A.RowStride
    col_shift = A.ColShift
    row_shift = A.RowShift
    height = A.Height
    width = A.Width
    local_height = A.LocalHeight
    local_width = A.LocalWidth
    local_size = local_height * local_width
    
    indices = [0 for i in range(local_size)]
    for j in range(width):
        for i in range(height):
            owner_row = (i + col_alignment) % col_stride;
            owner_col = (j + row_alignment) % row_stride;
            owner_rank = owner_row + owner_col * col_stride;
            if vc_rank == owner_rank:
                i_loc = (i - col_shift) / col_stride;
                j_loc = (j - row_shift) / row_stride;
                global_index = j * height + i
                local_index = j_loc * local_height + i_loc
                indices[local_index] = global_index
    return indices

```

Here the only requirement for the distributed matrix `A` is to be correctly shaped. The `indices` returned by this function will then be used to retrieve the correct entries out of the disk data and populate the local part of our matrix. We collect these steps for reading from a file in parallel in the following routine:

```py
def read(fpath, dist_matrix_type):                     
    constructor = dist_matrix_constructors[dist_matrix_type]
    indexer = dist_matrix_indexers[dist_matrix_type]

    f = h5py.File(fpath, 'r', driver='mpio', comm=MPI.COMM_WORLD)
    height, width = int(f['shape'][0]), int(f['shape'][1])
    
    A = constructor()
    A.ResizeTo(height, width)
    local_height, local_width = A.LocalHeight, A.LocalWidth
    
    indices = indexer(A)
    local_data = f['data'][indices]
    A.Matrix[:] = local_data.reshape(local_height, local_width, order='F')
    f.close()
    return A
```

The `constructor` initializes the Elemental matrix of given matrix type (`dist_matrix_type`) and also ``pairs`` with the corresponding `indexer` function. Constructors are provided by Elemental while the indexers are ports of `Set()` methods as mentioned. Currently `dist_matrix_type` can be any of the following (input as strings):

* DistMatrix_MC_MR
* DistMatrix_VC_STAR
* DistMatrix_VR_STAR
* DistMatrix_STAR_VC
* DistMatrix_STAR_VR 

To quickly test this implementation we dump a 18 x 11 matrix having as entries the consecutive integers 0,1,2,....,197 tiled in column-major order and for all these distribution types we call our parallel `read()` for a number of `MPI` runs for number of processes in 1...8. Each process outputs its local matrix part to a file for later inspection. 

* The code for a single run is in `test_io.py`
* The matrix in HDF5 is dumped in `test_io.h5`
* A file named `<dist_matrix_type>-<number_of_processes>-<rank>.txt` is the matrix part hosted in process of rank `<rank>` for a parallel run of `<number_of_processes>` processes for the distribution type in the name prefix.

We can generate `*.txt` files by 
```
for i in 1 2 3 4 5 6 7 8; do mpirun -np $i python test_io.py; done
```

Please see attachment:test_io.tar.gz for these files.

Also note that the same approach (computing indices - maps) could be used in MPI as detailed
[http://www.sdsc.edu/us/training/workshops/institute2005/docs/Thakur-MPI-IO.ppt  here]  - in the discussion about ''Accessing Irregularly Distributed Arrays''.



## From Elemental distributed matrices to HDF5 disk data

To complete the discussion on this approach, here is the dual routine for writing to disk in the same format as used in reading:

```py
def write(fpath, A):
    for (key, value) in dist_matrix_constructors.iteritems():
        if type(A) == value:
            dist_matrix_type = key
    height, width = A.Height, A.Width
    indexer = dist_matrix_indexers[dist_matrix_type]
    indices = indexer(A)
    local_data = A.Matrix[:].ravel(order='F')

    f = h5py.File(fpath, 'w', driver='mpio', comm=MPI.COMM_WORLD)
    shape = f.create_dataset('shape', (2,), 'i')
    data = f.create_dataset('data', (height * width,))
    shape[0] = height
    shape[1] = width
    data[indices] = local_data
    f.close()
```