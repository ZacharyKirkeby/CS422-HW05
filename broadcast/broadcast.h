#ifndef BROADCAST_H
#define BROADCAST_H

#include <mpi.h>
#include <stddef.h>

/*
 * Broadcast takes in parameter `buf` holds `bytes` bytes on `root`; on return every rank's
 * `buf` holds that data. Return 0 on success, non-zero on error.
 */

/*
 * add bullshit as needed
 */
int bcast_binary_tree  (void *buf, size_t bytes, int root, MPI_Comm comm);
int bcast_binomial_tree(void *buf, size_t bytes, int root, MPI_Comm comm);

#endif