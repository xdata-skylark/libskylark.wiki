## Overview

Sketching a dense matrix A typically amounts to multiplying it by a matrix of
random samples R: A * R for modifying the size of its rows (row-wise sketching)
or R * A for modifying the size of its columns (column-wise sketching). In a
distributed setting, this matrix-matrix multiplication primitive (sketching GEMM
operation) is special in the sense that any part of matrix R can be locally
constructed in communication-free mode. In addition, depending on the relative
sizes of A, R and the sketched matrix (output), we can organize the distributed
GEMM so that no part of the largest-size matrix is communicated (SUMMA
approach), thus resulting in communication savings. Further optimizing, we can
perform local computations over blocks of A, R, and also assume transposed views
of the operands for memory and cache use efficiency. 

In particular when both A and R are distributed dense matrices we represent them
as Elemental matrices and support sketching over a rich set of combinations of
vector and matrix-oriented data distributions: in vector distributions different
processes own complete rows of columns of the matrix that are p apart (p is the
number of processes) while in matrix distributions each process owns a strided
view of the matrix with strides along rows and columns being equal to the
dimensions of the process grid. In our sketching GEMM:

* Local R entries are computed independently by indexing into a global stream of
  random values provided by Random123 library. No computed R entries are
  communicated since they can be locally generated instead.

* A can be squarish (aka "matrix") or tall-and-thin or short-and-fat (aka
  "panel"). In multiplying with R, matrix-panel, panel-matrix, inner-panel-panel
  or outer-panel-panel products may arise. We provide separate implementations
  for these cases organized around the principle of communication-avoidance for
  the largest of the matrix terms involved in the GEMM, for each of the
  input/output matrix-data distribution combinations. The user can optionally
  set the relative sizes that differentiate between these cases. 

* Local R entries can be incrementally realized in a distribution format that
  best matches the matrix indices of the local GEMM operation that follows 
  it. Resulting R blocks typically traverse the smallest of matrix sizes in
  increments that can optionally be specified by the user. This has the extra
  benefit of minimizing the communication volume of a collective operation that
  generally follows this local GEMM - essentially to compensate for the
  stride-indexed matrix entries in the factors.


## `sketch_gemm()`


### rowwise sketching

```py

    def sketch_gemm(A, R):
        if   A is short_and_fat and R is tall_and_thin:
            C = inner_panel(A, R)
        elif A is tall_and_thin and R is short_and_fat:
            C = outer_panel(A, R)
        else:
            C = matrix_panel(A, R)
        return C
```

### columnwise sketching

```py
    def sketch_gemm(R, A):
        if   R is short_and_fat and A is tall_and_thin:
            C = inner_panel(R, A)
        elif R is tall_and_thin and A is short_and_fat:
            C = outer_panel(R, A)
        else:
            C = panel_matrix(A, R)
        return C
```

## [MC, MR] -> [MC, MR]

### C[MC, MR] = A[MC, MR] * R (rowwise sketching) 

```py

    def matrix_panel(A[MC, MR], R):
        R[MR, STAR]       = realize(R)
        C_hat[MC, STAR]   = local_gemm(A[MC, MR], R[MR, STAR])
        C[MC, MR]         = reduce_scatter_within_process_rows(C_hat[MC, STAR))
        return C[MC, MR]
```

```py

    def outer_panel(A[MC, MR], R):
        R[STAR, MR]       = realize(R)
        A[MC, STAR]       = all_gather_within_process_rows(A[MC, MR])
        C[MC, MR]         = local_gemm(A[MC, STAR], R[STAR, MR])
        return C[MC, MR]
```

```py

    def inner_panel(A[MC, MR], R):
        R[VR, STAR]       = realize(R)
        A[STAR, VR]       = all_to_all_within_process_columns(A[MC, MR])
        C_hat[STAR, STAR] = local_gemm(A[STAR, VR], R[VR, STAR])
        C[MC, MR]         = reduce_scatter_within_process_grid(C_hat[STAR, STAR])
        return C[MC, MR]
```

### C[MC, MR] = R * A[MC, MR] (columnwise sketching) 

```py

    def panel_matrix(R, A[MC, MR]):
        R[STAR, MC]       = realize(R)
        C_hat[STAR, MR]   = local_gemm(R[STAR, MC], A[MC, MR])
        C[MC, MR]         = reduce_scatter_within_process_columns(C_hat[STAR, MR))
        return C[MC, MR]
```

```py

    def outer_panel(R, A[MC, MR]):
        R[MC, STAR]       = realize(R)
        A[STAR, MR]       = all_gather_within_process_columns(A[MC, MR])
        C[MC, MR]         = local_gemm(R[MC, STAR], A[STAR, MR])
        return C[MC, MR]
```

```py
    def inner_panel(R, A[MC, MR]):
        R[STAR, VC]       = realize(R)
        A[VC, STAR]       = all_to_all_within_process_rows(A[MC, MR])
        C_hat[STAR, STAR] = local_gemm(R[STAR, VC], A[VC, STAR])
        C[MC, MR]         = reduce_scatter_within_process_grid(C_hat[STAR, STAR])
        return C[MC, MR]
```

## [VC/VR, STAR] -> [VC/VR, STAR]

### C[VC/VR, STAR] = A[VC/VR, STAR] * R (rowwise sketching)  

```py

    def matrix_panel(A[VC/VR, STAR], R):
        R[STAR, STAR]     = realize(R)
        C[VC/VR, STAR]    = local_gemm(A[VC/VR, STAR], R[STAR, STAR])
        return C[VC/VR, STAR]
```

```py
    def outer_panel(A[VC/VR, STAR], R):
        R[STAR, STAR]     = realize(R)
        C[VC/VR, STAR]    = local_gemm(A[VC/VR, STAR], R[STAR, STAR])
        return C[VC/VR, STAR]
```

```py
    def inner_panel(A[VC/VR, STAR], R):
        R[STAR, STAR]     = realize(R)
        C[VC/VR, STAR]    = local_gemm(A[VC/VR, STAR], R[STAR, STAR])
        return C[VC/VR, STAR]
```

### C[VC/VR, STAR] = R * A[VC/VR, STAR] (columnwise sketching) 

```py

    def panel_matrix(R, A[VC/VR, STAR]):
        R[STAR, VC/VR]    = realize(R)
        C_hat[STAR, STAR] = local_gemm(R[STAR, VC/VR], A[VC/VR, STAR])
        C[VC/VR, STAR]    = reduce_scatter_within_process_grid(C_hat[STAR, STAR]))
        return C[VC/VR, STAR]
```

```py
    def outer_panel(R, A[VC/VR, STAR]):
        R[VC/VR, STAR]    = realize(R)
        A[STAR, STAR]     = all_gather_within_process_grid(A[VC/VR, STAR])
        C[VC/VR, STAR]    = local_gemm(R[VC/VR, STAR], A[STAR, STAR])
        return C[VC/VR, STAR]
```

```py
    def inner_panel(R, A[VC/VR, STAR]):
        R[STAR, VC/VR]    = realize(R)
        C_hat[STAR, STAR] = local_gemm(R[STAR, VC/VR], A[VC/VR, STAR])
        C[VC/VR, STAR]    = reduce_scatter_within_process_grid(C_hat[STAR, STAR])
        return C[VC/VR, STAR]
```


## [STAR, VC/VR] -> [STAR, VC/VR]


### C[STAR, VC/VR] = A[STAR, VC/VR] * R (rowwise sketching)  

```py
    def matrix_panel(A[STAR, VC/VR], R):
        R[VC/VR, STAR]    = realize(R)
        C_hat[STAR, STAR] = local_gemm(A[STAR, VC/VR], R[VC/VR, STAR])
        C[STAR, VC/VR]    = reduce_scatter_within_process_grid(C_hat[STAR, STAR]))
        return C[STAR, VC/VR]
```

```py
    def outer_panel(A[STAR, VC/VR], R):
        R[STAR, VC/VR]    = realize(R)
        A[STAR, STAR]     = all_gather_within_process_grid(A[STAR, VC/VR])
        C[STAR, VC/VR]    = local_gemm(A[STAR, STAR], R[STAR, VC/VR])
        return C[STAR, VC/VR]
```

```py

    def inner_panel(A[STAR, VC/VR], R):
        R[VC/VR, STAR]    = realize(R)
        C_hat[STAR, STAR] = local_gemm(A[STAR, VC/VR], R[VC/VR, STAR])
        C[STAR, VC/VR]    = reduce_scatter_within_process_grid(C_hat[STAR, STAR])
        return C[STAR, VC/VR]
```

### C[STAR, VC/VR] = R * A[STAR, VC/VR] (columnwise sketching) 

```py

    def panel_matrix(R, A[STAR, VC/VR]):
        R[STAR, STAR]     = realize(R)
        C[STAR, VC/VR]    = local_gemm(R[STAR, STAR], A[STAR, VC/VR])
        return C[STAR, VC/VR]
```

```
    def outer_panel(R, A[STAR, VC/VR]):
        R[STAR, STAR]     = realize(R)
        C[STAR, VC/VR]    = local_gemm(R[STAR, STAR], A[STAR, VC/VR])
        return C[STAR, VC/VR]
```

```py
    def inner_panel(R, A[STAR, VC/VR]):
        R[STAR, STAR]     = realize(R)
        C[STAR, VC/VR]    = local_gemm(R[STAR, STAR], A[STAR, VC/VR])
        return C[STAR, VC/VR]
```

### Extra notes
    
### Sketching a distributed matrix A[] to a local one


* sketch towards a distributed sketched matrix of the same distribution 

* gather locally
    

### Optimizations 

* Block-by-block realization of the smallest matrix dimension in a loop; this
  proceeds along the smallest STAR distributed dimension in the realized matrix
  R of random samples.

* Operate on transposed parts of the input matrix A in columnwise sketches for
  better cache performance when unpacking communication buffers


## Implementation status


### Implementation flavors

* 0: base implementation, from skylark-development with some bug fixes
* 1: high-performance implementation, the matrix of random samples realized upfront
* 2: high-performance implementation, the matrix of random samples is realized block by block; blocksize should be provided by the user (2 can collapse to 1 for specific blocksize choice, 1 corresponds exactly to the wiki detailed descriptions/pseudocodes). 

Further specializations for high-performance implementation flavors depending on input/output relative matrix sizes as tunable by factor.

* ipr = inner_panel_gemm  (rowwise)
* opr = outer_panel_gemm  (rowwise)
* mpr = matrix_panel_gemm (rowwise)
* ipc = inner_panel_gemm  (columnwise)
* opc = outer_panel_gemm  (columnwise)
* pmc = panel_matrix_gemm (columnwise)

### Available dense_transform_Elemental_*.hpp

* format: <implementation flavor number>-<specialization if any>, e.g. 1-ipr, 2-pmc, etc
* 1,2 for distributed source -> target, with target = [STAR, STAR], [CIRC, CIRC] or local inherit underlying source -> source implementation (followed by gather at the end)
* single numbers e.g. 0, imply both rowwise and columnwise implementations

```
local         -> local          0, 1
[MC, MR]      -> [MC, MR]       0, 1-ipr, 1-ipc, 1-opr, 1-opc, 1-mpr, 1-pmc, 2-ipr, 2-ipc, 2-opr, 2-opc, 2-mpr, 2-pmc
[MC, MR]      -> [STAR, STAR]   0, 1, 2
[MC, MR]      -> [CIRC, CIRC]   0, 1, 2
[MC, MR]      -> local          0, 1, 2
[VC/VR, STAR] -> [VC/VR, STAR]  0, 1-ipr, 1-ipc, 1-opr, 1-opc, 1-mpr, 1-pmc, 2-ipr, 2-opr, 2-mpr
[VC/VR, STAR] -> [STAR, STAR]   0, 1, 2
[VC/VR, STAR] -> [CIRC, CIRC]   0, 1, 2
[VC/VR, STAR] -> local          0, 1, 2
[STAR, VC/VR] -> [STAR, VC/VR]  0, 1-ipr, 1-ipc, 1-opr, 1-opc, 1-mpr, 1-pmc, 2-ipc, 2-opc, 2-pmc  
[STAR, VC/VR] -> [STAR, STAR]   0, 1, 2
[STAR, VC/VR] -> [CIRC, CIRC]   0, 1, 2
[STAR, VC/VR] -> local          0, 1, 2
```

## Preliminary experiments

Some quick experiments at azmodan show that our HP implementation also performs better as intended :)
results in #procs -> time(secs) (= real time from unix time command) format...

* [MC, MR] -> [MC, MR], A is 30k x 2k and sketched to 4k columnwise:

 * existing implementation:

   1 -> 138, 2 -> 70, 4 -> 37, 8 -> 27, 16 -> 29

 * hp implementation with fully realizing R upfront:
   
   1 -> 110, 2 -> 58, 4 -> 32, 8 -> 22, 16 ->24


* [MC, MR] -> [MC, MR], A is 30k x 0.5k and sketched to 1k columnwise:

 * existing implementation:
 
   1 -> 14.4, 2 -> 7.8, 4 -> 5.8, 8 -> 7.6, 16 -> 13.6

 * hp implementation with fully realizing R upfront:

   1 -> 7.8,   2 -> 4.3, 4 -> 2.6, 8 -> 2.3, 16 -> 2.4

Using the optimized hp implementation with the very-very small blocksize I had set on purpose (blocksize=3 only!) gives much worse results. I expect that the timing behavior will be a convex function of blocksize (increasing from 1 to the max permissible - the "max-permissible" is obviously the hp implementation with fully realizing R upfront - on which I report). If this is indeed the case then even better accelerations are to be expected while tuning the blocksize.

Note also that:

* in the first experiment set for hp I use panel_matrix and for the second the inner_panel implementation for the respective [MC, MR] -> [MC, MR] sketchings

* I pass -DUSE_HYBRID=ON and -DCMAKE_BUILD_TYPE=HybridRel to cmake