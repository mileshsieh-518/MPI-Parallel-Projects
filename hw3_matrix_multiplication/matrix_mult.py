from mpi4py import MPI

comm = MPI.COMM_WORLD
rank = comm.Get_rank()
size = comm.Get_size()

# root: set up A and B
if rank==0:
    n=500
    A = [[i*j for
    j in range(n)]for i in range(n)]
    B = [[i-j for j in range(n)]for i in range(n)]
else:
    A=None 
    B=None

# start timing before broadcast
comm.Barrier()          # ensure everyone starts together
start = MPI.Wtime()
# broadcast B, every core get a same B
B = comm.bcast(B,root=0)
n = len(B)

# cut A into several parts, and then scatter
if rank==0:
    base,rem = divmod(n,size)  # if n=5, size=2 then base=2 rem=1
    row_per = [base +(1 if r<rem else 0) for r in range(size)]  
    # Give the rem part to the very first one (rank=0)
    # so it will return [3,2]
    disp = [sum(row_per[:r])for r in range(size)]
    # disp: the startpoint list, telling where should cut in A
    # [0,3]
    A_chunk = [A[d:d+row_per[r]]for r,d in enumerate(disp)]
    # enumerate(disp): [[0,0],[1,3]]
    # so A_chunk will return [A[0,3],A[3,5]]
else:
    A_chunk = None

# scattering A_chunk
local_A = comm.scatter(A_chunk,root=0)
local_nrow = len(local_A)

# Built up local C in each core
local_C = [[0]*n for _ in range(local_nrow)]
for i in range(local_nrow):
    for j in range(n):
        s=0
        for k in range(n):
            s += local_A[i][k]*B[k][j]
        local_C[i][j] = s
# Gathering all part back to root to get complete C
gathered = comm.gather(local_C, root=0)

comm.Barrier()          # ensure all done
end = MPI.Wtime()


if rank == 0:
    print(f"Total parallel time: {end - start:.6f} s")

if rank == 0:
    C = [row for chunk in gathered for row in chunk]
    with open("matrixC.txt", "w") as f:
        for row in C:
            f.write(" ".join(str(x) for x in row) + "\n")

    print("Matrix C written to matrixC.txt")
    if n <= 8:
        for row in C:
            print(row)
    else:
        checksum = sum(sum(row) for row in C)
        print("checksum =", checksum)
