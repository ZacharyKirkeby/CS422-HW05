#include "broadcast.h"
#include <limits.h>

// #slopped

/*
 * Both trees work on virtual ranks v = (r - root) mod p, so the root is always
 * v = 0 and any root and any rank count work.
 */
static int vrank(int r, int root, int p) { return (r - root + p) % p; }
static int real(int v, int root, int p)  { return (v + root) % p; }

/*
 * Binary tree, pipelined.
 * Parent of v is (v-1)/2, children are 2v+1 and 2v+2.
 *
 * Sending the whole message down a binary tree would cost about
 * 2 * log2(p) * bytes / bandwidth, since every inner node sends it twice.
 * Splitting it into SEG-byte segments lets a node forward segment i while
 * segment i+1 is still arriving, so large messages cost about
 * 2 * bytes / bandwidth plus the time to fill the pipe.
 */
#define SEG ((size_t)64 << 10)

int bcast_binary_tree(void *buf, size_t bytes, int root, MPI_Comm comm)
{
    int p, r;
    MPI_Comm_size(comm, &p);
    MPI_Comm_rank(comm, &r);
    if (root < 0 || root >= p) return 1;
    if (p == 1 || bytes == 0) return 0;

    int v = vrank(r, root, p);
    int parent = v ? real((v - 1) / 2, root, p) : -1;
    int kids[2], nk = 0;
    for (int c = 2 * v + 1; c <= 2 * v + 2 && c < p; c++) kids[nk++] = real(c, root, p);

    char *b = buf;
    size_t nseg = (bytes + SEG - 1) / SEG;
#define SEGLEN(i) ((int)((i) == nseg - 1 ? bytes - (i) * SEG : SEG))

    /* One receive in flight ahead of the segment being forwarded. */
    MPI_Request rq = MPI_REQUEST_NULL, sq[2] = {MPI_REQUEST_NULL, MPI_REQUEST_NULL};
    if (parent >= 0) MPI_Irecv(b, SEGLEN(0), MPI_BYTE, parent, 0, comm, &rq);

    for (size_t i = 0; i < nseg; i++) {
        if (parent >= 0) {
            if (MPI_Wait(&rq, MPI_STATUS_IGNORE) != MPI_SUCCESS) return 1;
            if (i + 1 < nseg)
                MPI_Irecv(b + (i + 1) * SEG, SEGLEN(i + 1), MPI_BYTE, parent, 0, comm, &rq);
        }
        /* Finish sending segment i-1 before starting segment i, so at most one segment per child is queued. */
        if (MPI_Waitall(nk, sq, MPI_STATUSES_IGNORE) != MPI_SUCCESS) return 1;
        for (int k = 0; k < nk; k++)
            MPI_Isend(b + i * SEG, SEGLEN(i), MPI_BYTE, kids[k], 0, comm, &sq[k]);
    }
#undef SEGLEN
    return MPI_Waitall(nk, sq, MPI_STATUSES_IGNORE) != MPI_SUCCESS;
}

/*
 * Binomial tree: ceil(log2(p)) rounds, whole message per send.
 * In round k (mask = 2^k) every v < mask that already has the data sends it
 * to v + mask. So v receives from v minus its lowest set bit, then sends to
 * v + 2^j for every 2^j below that bit, largest subtree first.
 */
int bcast_binomial_tree(void *buf, size_t bytes, int root, MPI_Comm comm)
{
    int p, r;
    MPI_Comm_size(comm, &p);
    MPI_Comm_rank(comm, &r);
    if (root < 0 || root >= p || bytes > INT_MAX) return 1;
    if (p == 1 || bytes == 0) return 0;

    int v = vrank(r, root, p);
    int mask = 1;
    while (mask < p && !(v & mask)) mask <<= 1;

    if (v) {
        MPI_Request rq;
        MPI_Irecv(buf, (int)bytes, MPI_BYTE, real(v - mask, root, p), 0, comm, &rq);
        if (MPI_Wait(&rq, MPI_STATUS_IGNORE) != MPI_SUCCESS) return 1;
    }

    MPI_Request sq[32];
    int ns = 0;
    for (mask >>= 1; mask > 0; mask >>= 1)
        if (v + mask < p)
            MPI_Isend(buf, (int)bytes, MPI_BYTE, real(v + mask, root, p), 0, comm, &sq[ns++]);
    return MPI_Waitall(ns, sq, MPI_STATUSES_IGNORE) != MPI_SUCCESS;
}
