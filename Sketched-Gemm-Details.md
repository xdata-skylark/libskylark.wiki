Matrix objects
==============

matrix
------
height x width object with height ~ width

submatrix
---------
shrink both height and width of matrix

panel
-----
shrink either the height dimension (row-panel) or the width dimension (column-panel) of matrix (but not both since in that case we would get a submatrix)

subpanel
--------
shrink both height and width of a panel



Dense sketches
==============

Represented as implicit matrix multiplications
Right sketches (rowwise)   :  C[distout] <- gemm(A[distin], R)
Left sketches (columnwise) :  C[distout] <- gemm(R, A[distin])


A[distin]  : the input matrix with its data distributed as in distin distribution.
C[distout] : the output (sketched) matrix with its data expected as in distout distribution.
R          : the implicit matrix of random entries.



Dense sketch cases
==================
Cases of matrices in terms of their shapes and and how they map to implementations (modes)

Right
-----
Case: C=column-panel <- gemm(A=matrix, R=column-panel)
Mode: C[distout] <- matrix-panel-gemm(A[distin], R)

Case: C=matrix <- gemm(A=column-panel, R=row-panel)
Mode: C[distout] <- outer-panel-gemm(A[distin], R)

Case: C=submatrix <- gemm(A=row-panel, R=column-panel)
Mode: C[distout] <- inner-panel-gemm(A[distin], R)

Case: C=panel <- gemm(A=column-panel, R=column-subpanel)
Mode: C[distout] <- matrix-panel-gemm(A[distin], R)


Left
----
Case: C=row-panel <- gemm(R=row-panel, A=matrix)
Mode: C[distout] <- panel-matrix-gemm(R, A[distin])

Case: C=submatrix <- gemm(R=row-panel, A=column-panel)
Mode: C[distout] <- inner-panel-gemm(R, A[distin])

Case: C=row-panel <- gemm(R=row-subpanel, A=row-panel)
Mode: C[distout] <- panel-matrix-gemm(R, A[distin])

Case: C=row-panel <- gemm(R=column-panel, A=row-panel)
Mode: C[distout] <- outer-panel-gemm(R, A[distin])


Notes
=====
Data distributions can be one of the following:
local
[MC, MR]
[VC/VR, STAR]
[STAR, VC/VR]  

The following 7 distin -> distout (for C[distout] <- A[distin]) are expected:

1. LOCAL         -> LOCAL
2. [MC, MR]      -> [MC, MR]
3. [VC/VR, STAR] -> [VC/VR, STAR]
4. [STAR, VC/VR] -> [STAR, VC/VR]
5. [MC, MR]      -> LOCAL
6. [VC/VR, STAR] -> LOCAL
7. [STAR, VC/VR] -> LOCAL

 * [1] is straightforward to implement while [5], [6], [7] can be based on [2], [3], [4] followed by a gather at root.
 * [3] and [4] are symmetric: implementing for one of them suggests implementing for the other (its transpose).

It is clear there are only 4 implementation patterns:
 a. matrix-panel-gemm()
 b. panel-matrix-gemm()
 c. inner-panel-gemm()
 d. outer-panel-gemm()

Out of these:
 * Right sketches need to implement 3 modes (out of the 4 patterns): a, c, d
 * Left sketches  need to implement 3 modes (out of the 4 patterns): b, c, d 

So we should ideally implement:
3 (for right)  + 3 (for left) = 6 modes for each distin -> distout case, i.e. 6 x 7 = 42 specializations.

However note the following:
 * Right sketching is not performance-friendly for [STAR, VC/VR] -> [STAR, VC/VR]
 * Left sketching is not performance-friendly for [VC/VR, STAR] -> [VC/VR, STAR]
 * As mentioned, [1] distribution combination is straightforward and [5], [6], [7] can follow from [2], [3], [4].

This means that for reasons of performance we should primarily focus on: 
 * the 3 modes for right sketching and the 3 modes for left sketching for [MC, MR] -> [MC, MR]
 * the 3 modes for right sketching for [VC/VR, STAR] -> [VC/VR, STAR]
 * the 3 modes for left sketching for [STAR, VC/VR] -> [STAR, VC/VR]

This is a total of 12 high-performance specializations and they are described in detail in FLAME notation (which is essentially pseudocode for matrix operations with emphasis on necessary matrix partitioning operations). 

Elemental library is fundamentally an implementation of FLAME notation so our notation should easily translate to a C++ implementation:

 * partition-(right|down), repartition-(right|down), slide-partition-(right|down), local-gemm and *-sum-scatter-update are facilities directly available in Elemental; also redistribution triggered by = operator.
 
 * realize-matrix-view is a facility we implement to realize a view into the implicit matrix of random samples, trying to closely immitate the calling conventions of view facilities in Elemental (albeit there for explicit matrices). 
 
These are the only facilities we need.


Rationale for the selection of the 4 implementation patterns
============================================================

The basic idea is not to communicate around the entries of the largest matrix object involved in the gemm. This has been extensively analyzed within the SUMMA approach. In a generic gemm there are 3 matrix objects: the two factors and their product. In our case we only have 2 matrix objects to care about in terms of communicating their entries or not: A (the input matrix) and C (the sketched matrix); the implicit matrix of samples R can be generated in a communication-free way and this simplifies our task. Additionally because of the operation itself (sketching) not all possible combinations of relative sizes of A and C should be considered.

* In matrix-panel-gemm, and panel-matrix-gemm patterns where A=matrix, C is expected to be smaller and thus our task is to make sure that entries of A are not communicated around.
* In inner-panel-gemm, C is also expected to be smaller than A; A should not be communicated around.
* In outer-panel-gemm, C is larger than A; C should not be communicated around.

To protect against potentially large intermediate matrix structures in realizing matrix R, we generate it in slices: row-slices of some height b or column-slices of some width b. Redundancy in generating R (i.e. the same entry of R realized in more than one processes) is important in order to generate locally -if needed- all those entries that should be reduce-scattered as the next operation in processing this slice in R.

In matrix-panel-gemm, panel-matrix-gemm and inner-panel-gemm C entries are populated while in outer-panel-gemm C entries are updated (at the end of preprocessing each slice in R).


C[VC/VR, STAR] <- inner-panel-gemm(A[VC/VR, STAR], R)
------------------------------------------------------------

```
base <- 0
partition-right(C) -> (CL | CR) where CL has 0 columns

while CL.width > 0:
    determine block size b
    R1[STAR, STAR]   <- realize-matrix-view(R, 0, base,  A.width, b)    
    repartition-right(CL | CR) -> (C0=CL | C1 | C2) where C1 has b columns   

    partition-down(A)  -> (AT  | AB) where AT has 0 rows
    partition-down(C1) -> (C1T | C1B) where C1T has 0 rows    
    
    while AB.height > 0:
        repartition-down(AT  |  AB) -> (A0=AT     | A1  |  A2) where A1  has b rows
        repartition-down(C1T | C1B) -> (C10=C1T   | C11 | C12) where C11 has b rows
                
        C11 <- local-gemm(A1, R1[STAR, STAR])  
        
        continue with:
        (AT  |   AB=A2) <- slide-partition-down(A0  | A1  |  A2)
        (C1T | C1B=C12) <- slide-partition-down(C10 | C11 | C12)
    end while
              
    continue with:           
    base         <- base + b
    (CL | CR=C2) <- slide-partition-right(C0 | C1 | C2)    
end while
```

C[VC/VR, STAR] <- outer-panel-gemm(A[VC/VR, STAR], R)
------------------------------------------------------------

```
base <- 0
partition-right(A) -> (AL  | AR) where AL has 0 columns

while AR.width > 0:
    determine block size b
    R1[STAR, STAR]   <- realize-matrix-view(R, 0, base, A.height, b)
    repartition-right(AL  | AR) -> (A0=AL | A1 | A2) where A1 has b columns

    C  <- C + local-gemm(A1[VC/VR, STAR], R1[STAR, STAR])    

    continue with: 
    base         <- base + b
    (AL | AR=A2) <- slide-partition-right(A0  | A1 | A2)
end while
```


------------------------------------------------------------
C[VC/VR, STAR] <- matrix-panel-gemm(A[VC/VR, STAR], R)
------------------------------------------------------------

```
base <- 0
partition-right(C) -> (CL | CR) where CL has 0 columns

while CR.width > 0:
    determine block size b
    R[STAR, STAR]   <- realize-matrix-view(R, 0, base, A.width, b)   
    repartition-right(CL | CR) -> (C0=CL | C1 | C2) where C1 has b columns

    C1   <- local-gemm(A, R[STAR, STAR])

    continue with:
    base         <- base + b
    (CL | CR=C2) <- slide-partition-right(C0 | C1 | C2)
end while
```

C[STAR, VC/VR] <- inner-panel-gemm(R, A[STAR, VC/VR])
------------------------------------------------------------

```
base <- 0
partition-down(C) -> (CT | CB) where CT has 0 rows

while CB.height > 0:
    determine block size b
    R1[STAR, STAR]   <- realize-matrix-view(R, base, 0,  b, A.width)    
    repartition-down(CT | CB) -> (C0=CT | C1 | C2) where C1 has b rows   

    partition-right(A)  -> (AL  | AR) where AL has 0 columns
    partition-right(C1) -> (C1L | C1R) where C1L has 0 columns    
    
    while AR.width > 0:
        repartition-right(AL  |  AR) -> (A0=AL     | A1  |  A2) where A1  has b columns
        repartition-right(C1L | C1R) -> (C10=C1L   | C11 | C12) where C11 has b columns
                
        C11 <- local-gemm(R1[STAR, STAR], A1)  
        
        continue with:
        (AL  |   AR=A2) <- slide-partition-right(A0  | A1  |  A2)
        (C1L | C1R=C12) <- slide-partition-right(C10 | C11 | C12)
    end while
              
    continue with:           
    base         <- base + b
    (CT | CB=C2) <- slide-partition-down(C0 | C1 | C2)    
end while
```

C[STAR, VC/VR] <- outer-panel-gemm(R, A[STAR, VC/VR])
------------------------------------------------------------

```
base <- 0
partition-down(A) -> (AT  | AB) where AT has 0 rows

while AB.height > 0:
    determine block size b
    R1[STAR, STAR]   <- realize-matrix-view(R, 0, base, A.height, b)
    repartition-down(AT  | AB) -> (A0=AT | A1 | A2) where A1 has b rows

    C <- C + local-gemm(R1[STAR, STAR], A1)    

    continue with: 
    base         <- base + b
    (AT | AB=A2) <- slide-partition-down(A0  | A1 | A2)
end while
```

C[STAR, VC/VR] <- panel-matrix-gemm(R, A[STAR, VC/VR])
------------------------------------------------------------

```
base <- 0
partition-down(C) -> (CT | CB) where CT has 0 rows

while CB.height > 0:
    determine block size b    
    R1[STAR, STAR]   <- realize-matrix-view(R, base, 0, b, A.width)   
    repartition-down(CT | CB) -> (C0=CT | C1 | C2) where C1 has b rows
    
    C1 <- local-gemm(R1[STAR, STAR], A)  
    
    continue with:
    base         <- base + b    
    (CT | CB=C2) <- slide-partition-down(C0 | C1 | C2)
end while
```

C[MC, MR] <- inner-panel-gemm(R, A[MC, MR])
------------------------------------------------------------

```
base <- 0
partition-down(C) -> (CT | CB) where CT has 0 rows

while CB.height > 0:
    determine block size b
    R1[STAR, VC]   <- realize-matrix-view(R, base, 0,  b, A.width)    
    repartition-down(CT | CB) -> (C0=CT | C1 | C2) where C1 has b rows   

    partition-right(A)  -> (AL  | AR) where AL has 0 columns
    partition-right(C1) -> (C1L | C1R) where C1L has 0 columns    
    
    while AR.width > 0:
        repartition-right(AL  |  AR) -> (A0=AL     | A1  |  A2) where A1  has b columns
        repartition-right(C1L | C1R) -> (C10=C1L   | C11 | C12) where C11 has b columns
                
        A1[VC, STAR]    <- A1
        C11[STAR, STAR] <- local-gemm(R1[STAR, VC], A1[VC, STAR])  
        C11             <- sum-scatter-update(C11[STAR, STAR])
        
        continue with:
        (AL  |   AR=A2) <- slide-partition-right(A0  | A1  |  A2)
        (C1L | C1R=C12) <- slide-partition-right(C10 | C11 | C12)
    end while
              
    continue with:           
    base         <- base + b
    (CT | CB=C2) <- slide-partition-down(C0 | C1 | C2)    
end while
```

C[MC, MR] <- inner-panel-gemm(A[MC, MR], R)
------------------------------------------------------------

```
base <- 0
partition-right(C) -> (CL | CR) where CL has 0 columns

while CL.width > 0:
    determine block size b
    R1[VR, STAR]   <- realize-matrix-view(R, 0, base,  A.width, b)    
    repartition-right(CL | CR) -> (C0=CL | C1 | C2) where C1 has b columns   

    partition-down(A)  -> (AT  | AB) where AT has 0 rows
    partition-down(C1) -> (C1T | C1B) where C1T has 0 rows    
    
    while AB.height > 0:
        repartition-down(AT  |  AB) -> (A0=AT     | A1  |  A2) where A1  has b rows
        repartition-down(C1T | C1B) -> (C10=C1T   | C11 | C12) where C11 has b rows
                
        A1[STAR, VR]    <- A1
        C11[STAR, STAR] <- local-gemm(A1[STAR, VR], R1[VR, STAR])  
        C11             <- sum-scatter-update(C11[STAR, STAR])
        
        continue with:
        (AT  |   AB=A2) <- slide-partition-down(A0  | A1  |  A2)
        (C1T | C1B=C12) <- slide-partition-down(C10 | C11 | C12)
    end while
              
    continue with:           
    base         <- base + b
    (CL | CR=C2) <- slide-partition-right(C0 | C1 | C2)    
end while
```

C[MC, MR] <- outer-panel-gemm(A[MC, MR], R)
------------------------------------------------------------

```
base <- 0
partition-right(A) -> (AL  | AR) where AL has 0 columns

while AR.width > 0:
    determine block size b
    R1[MC, STAR]   <- realize-matrix-view(R, 0, base, A.height, b)
    repartition-right(AL  | AR) -> (A0=AL | A1 | A2) where A1 has b columns
    
    A1[MC, STAR] <- A1 
    C            <- C + local-gemm(A1[MC, STAR], R1[STAR, MR])    

    continue with: 
    base         <- base + b
    (AL | AR=A2) <- slide-partition-right(A0  | A1 | A2)
end while
```

C[MC, MR] <- outer-panel-gemm(R, A[MC, MR])
------------------------------------------------------------

```
base <- 0
partition-down(A) -> (AT  | AB) where AT has 0 rows

while AB.height > 0:
    determine block size b
    R1[MC, STAR]   <- realize-matrix-view(R, 0, base, A.height, b)
    repartition-down(AT  | AB) -> (A0=AT | A1 | A2) where A1 has b rows

    A1^T[MR, STAR] <- A1^T
    C              <- C + local-gemm(R1[MC, STAR], (A1^T[MR, STAR])^T)    

    continue with: 
    base         <- base + b
    (AT | AB=A2) <- slide-partition-down(A0  | A1 | A2)
end while
```

C[MC, MR] <- matrix-panel-gemm(A[MC, MR], R)
------------------------------------------------------------

```
base <- 0
partition-right(C) -> (CL | CR) where CL has 0 columns

while CR.width > 0:
    determine block size b
    R1[MR, STAR]   <- realize-matrix-view(R, 0, base, A.height, b)   
    repartition-right(CL | CR) -> (C0=CL | C1 | C2) where C1 has b columns

    D1[MC, STAR]   <- local-gemm(A, (R1[MR, STAR])
    C1             <- sum-scatter-update(D1[MC, STAR])    

    continue with:
    base         <- base + b
    (CL | CR=C2) <- slide-partition-right(C0 | C1 | C2)
end while
```

C[MC, MR] <- panel-matrix-gemm(R, A[MC, MR])
------------------------------------------------------------

```
base <- 0
partition-down(C) -> (CT | CB) where CT has 0 rows

while CB.height > 0:
    determine block size b    
    R1[STAR, MC]   <- realize-matrix-view(R, base, 0, b, A.width)   
    repartition-down(CT | CB) -> (C0=CT | C1 | C2) where C1 has b rows
    
    D1^T[MR, STAR] <- local-gemm(A^T[MR, MC], R1^T[MC, STAR])  
    C1             <- transpose-sum-scatter-update(D1^T[MR, STAR])        
    
    continue with:
    base         <- base + b    
    (CT | CB=C2) <- slide-partition-down(C0 | C1 | C2)
end while
```