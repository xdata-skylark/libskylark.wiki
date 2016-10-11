This software stack provides sketching-based NLA kernels for more general data analysis and optimization applications; such tasks have significantly different input matrices and performance criteria than arise in the more traditional scientific computing applications. The crucial NLA kernels to be implemented include regression and low-rank approximations of matrices, akin to the Singular Value Decomposition (SVD).

Additionally this library provides a simple distributed Python interface.

----

## Elemental

Skylark uses Elemental for a dense matrix functionality. Elemental is a framework for distributed-memory dense linear algebra that strives to be both fast and convenient. It combines ideas including: element-wise matrix distributions ([Hedrickson et al.](http://www.sandia.gov/~bahendr/lin_alg.html)), object-oriented submatrix tracking ([FLAME](http://z.cs.utexas.edu/wiki/flame.wiki/FrontPage), van de Geijn et al.), and first-class matrix distributions ([PLAPACK](http://www.cs.utexas.edu/users/plapack/Guide/), van de Geijn et al.). Many algorithms use techniques from [LAPACK](http://www.netlib.org/lapack/) (Anderson et al.) in order to improve numerical stability.

* [Elemental](http://libelemental.org)
* [A tutorial on the design and usage of Elemental](http://www.stanford.edu/~poulson/ics13/)
* [TOMS paper](http://dl.acm.org/citation.cfm?doid=2427023.2427030)
* [Elemental Distributions & Matrix Multiplication Overview paper](http://www.cs.utexas.edu/users/flame/pubs/SUMMA2d3dTOMS.pdf)

## CombBLAS

Skylark uses CombBLAS for sparse matrix functionality. CombBLAS is a distributed memory reference implementation that implements scalable sparse (and some dense) matrix operations that is used to implement graph algorithms such as betweenness centrality and Markov clustering, see:

* [CombBLAS](http://gauss.cs.ucsb.edu/~aydin/CombBLAS/html/) (Doxygen)
* [Presentation](http://gauss.cs.ucsb.edu/~aydin/talks/CombBLAS_Nov11.pdf)
* [KDT](http://kdt.sourceforge.net/wiki/index.php/Main_Page) (contains SWIG bindings for CombBLAS)
* [KDT Installation Guide](http://kdt.sourceforge.net/wiki/index.php/Installation)
