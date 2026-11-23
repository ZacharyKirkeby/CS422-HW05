#include "broadcast.h"

/* TODO: implement with MPI_Isend / MPI_Irecv / MPI_Waitall 
 * for specifics see allgather.c xchg). 
 */


int bcast_binary_tree(void *buf, size_t bytes, int root, MPI_Comm comm)
{
    (void)buf; (void)bytes; (void)root; (void)comm;
    return -1;   /* stubbed for your gooning pleasure */
}

int bcast_binomial_tree(void *buf, size_t bytes, int root, MPI_Comm comm)
{
    (void)buf; (void)bytes; (void)root; (void)comm;
    return -1;   /* stubbed */
}