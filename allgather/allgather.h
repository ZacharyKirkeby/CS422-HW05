#ifndef ALLGATHER_H
#define ALLGATHER_H

#include <mpi.h>
#include <stddef.h>

/*
 * AllGather: every rank contributes `bytes` bytes in `send`; on return,
 * `recv` (size * bytes) holds rank r's contribution at offset r * bytes.
 * All functions return 0 on success, non-zero on error.
 */
int allgather_ring  (const void *send, void *recv, size_t bytes, MPI_Comm comm);
int allgather_recdbl(const void *send, void *recv, size_t bytes, MPI_Comm comm); /* size must be 2^k */
int allgather_swing (const void *send, void *recv, size_t bytes, MPI_Comm comm); /* size must be 2^k */

#endif