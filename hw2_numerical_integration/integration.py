from mpi4py import MPI
comm = MPI.COMM_WORLD
size = comm.Get_size()
rank = comm.Get_rank()
n= 100000
h=1/n
local_sum=0

for j in range(rank,n,size):
    x = (j+0.5)*h
    local_sum = local_sum+4*((1-x**2)**(0.5))*h
total_sum = comm.reduce(local_sum, op=MPI.SUM, root=0)
if rank == 0:
    print(total_sum)
