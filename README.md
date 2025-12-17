# MPI Parallel Computing Projects with Python

This repository contains parallel computing projects implemented using Python's `mpi4py` library. The projects demonstrate the use of MPI (Message Passing Interface) concepts such as **Broadcast**, **Scatter**, **Gather**, and **Reduce** to solve computational problems efficiently.

**Author:** Chihyen Hsieh  
**Course:** PHY 388  

---

## Project 1: Parallel Matrix Multiplication
Located in `hw3_matrix_multiplication/`

### Overview
This program performs parallel matrix multiplication ($C = A \times B$) using a **Master-Worker** pattern. It handles arbitrary matrix sizes by dynamically partitioning rows among available processors.

### Methodology
As detailed in the project report:
1.  **Setup:** The Master rank (Rank 0) initializes Matrix A and B.
2.  [cite_start]**Broadcast:** Matrix B is broadcasted to all worker nodes[cite: 17, 36].
3.  **Scatter:** Matrix A is sliced into chunks and scattered to workers. [cite_start]The code handles remainders to ensure all rows are processed[cite: 18, 37].
4.  [cite_start]**Local Computation:** Each worker computes its portion of Matrix C[cite: 38].
5.  [cite_start]**Gather:** The Master gathers all local parts of C to reconstruct the final result[cite: 21, 39].

### Performance Analysis
The project analyzes speedup across different processor counts (1, 2, 4, 10, 50). [cite_start]Observations from the report indicate that while speedup increases with more processors, it may not perfectly follow Amdahl's Law due to the scale of N being relatively small for the overhead involved[cite: 97, 100].

### Usage
Run the script with MPI:
```bash
mpiexec -n 4 python hw3_matrix_multiplication/matrix_mult.py