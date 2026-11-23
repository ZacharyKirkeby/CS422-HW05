
#include "allgather.h"
#include <limits.h>
#include <stdlib.h>
#include <string.h>

/* send to `to`, receive from `from`. naming vars is my passion */
static int xchg(MPI_Comm comm, int to, const void *sbuf, int from, void *rbuf, size_t n)
{
    MPI_Request rq[2];
    if (n > INT_MAX) return 1;
    MPI_Irecv(rbuf, (int)n, MPI_BYTE, from, 0, comm, &rq[0]);
    MPI_Isend(sbuf, (int)n, MPI_BYTE, to,   0, comm, &rq[1]);
    return MPI_Waitall(2, rq, MPI_STATUSES_IGNORE) != MPI_SUCCESS;
}

static int is_pow2(int p)
{
    return p > 0 && (p & (p - 1)) == 0;
}

/*
 * Ring: p-1 rounds, O(p) latency and (p-1)*bytes sent per rank.
 * Each rank forwards the block it received last round to its right neighbor.
 */
int allgather_ring(const void *send, void *recv, size_t bytes, MPI_Comm comm)
{
    int p, r;
    MPI_Comm_size(comm, &p);
    MPI_Comm_rank(comm, &r);
    char *out = recv;
    memcpy(out + r * bytes, send, bytes);

    int right = (r + 1) % p, left = (r + p - 1) % p;
    for (int s = 0; s < p - 1; s++) {
        int sblk = (r + p - s) % p;
        int rblk = (r + p - s - 1) % p;
        if (xchg(comm, right, out + sblk * bytes, left, out + rblk * bytes, bytes)) return 1;
    }
    return 0;
}

/*
 * Recursive doubling: log2(p) rounds, requires p = 2^k.
 * At round k, exchange 2^k blocks with rank r XOR 2^k.
 * Each exchange doubles the amount of data we have.
 */
int allgather_recdbl(const void *send, void *recv, size_t bytes, MPI_Comm comm)
{
    int p, r;
    MPI_Comm_size(comm, &p);
    MPI_Comm_rank(comm, &r);
    if (!is_pow2(p)) return 1;
    char *out = recv;
    memcpy(out + r * bytes, send, bytes);

    for (int d = 1; d < p; d <<= 1) {
        int peer = r ^ d;
        int mine = r & ~(d - 1);       /* align to our d-block group */
        int theirs = peer & ~(d - 1);
        if (xchg(comm, peer, out + mine * bytes, peer, out + theirs * bytes, d * bytes)) return 1;
    }
    return 0;
}

/*
 * Swing
 * Same log2(p) rounds as recursive doubling, but uses a different peer selection.
 *
 * rho(s) = sum_{i=0}^s (-2)^i = (1 - (-2)^(s+1)) / 3
 * peer(r,s) = r + (-1)^r * rho(s) (mod p)
 *
 * Alternating the direction of communication helps reduce hop distances
 * on ring/torus topologies compared to recursive doubling.
 */
static int swing_peer(int r, int s, int p)
{
    int pw  = 1 << (s + 1);
    int rho = (1 - ((s + 1) & 1 ? -pw : pw)) / 3;
    int q   = (r & 1) ? r - rho : r + rho;
    return ((q % p) + p) % p;
}

/*
 * Reconstruct which blocks rank r owns before round s.
 * H(r,s) = H(r,s-1) U H(peer(r,s-1),s-1)
 * Each round doubles the set, so |H(r,s)| = 2^s.
 */
static int held(int r, int s, int p, int *out)
{
    if (s == 0) { out[0] = r; return 1; }
    int n = held(r, s - 1, p, out);
    return n + held(swing_peer(r, s - 1, p), s - 1, p, out + n);
}

int allgather_swing(const void *send, void *recv, size_t bytes, MPI_Comm comm)
{
    static char  *sbuf, *rbuf;   /* staging buffers, kept across calls so timed runs don't re-allocate */
    static size_t cap;

    int p, r, rc = 0;
    MPI_Comm_size(comm, &p);
    MPI_Comm_rank(comm, &r);
    if (!is_pow2(p)) return 1;
    char *out = recv;
    memcpy(out + r * bytes, send, bytes);

    /* Held blocks are non-contiguous, so pack them into staging buffers (at most p/2 blocks). */
    size_t need = (size_t)(p / 2 + 1) * bytes;
    if (need > cap) {
        free(sbuf); free(rbuf);
        sbuf = malloc(need);
        rbuf = malloc(need);
        cap  = (sbuf && rbuf) ? need : 0;
    }
    int *mine = malloc(p * sizeof(int)), *theirs = malloc(p * sizeof(int));
    if (!cap || !mine || !theirs) rc = 1;

    for (int s = 0; !rc && (1 << s) < p; s++) {
        int peer = swing_peer(r, s, p);
        int nm = held(r, s, p, mine), nt = held(peer, s, p, theirs);   /* both == 2^s */
        for (int i = 0; i < nm; i++) memcpy(sbuf + i * bytes, out + mine[i] * bytes, bytes);
        rc = xchg(comm, peer, sbuf, peer, rbuf, (size_t)nm * bytes);
        for (int i = 0; !rc && i < nt; i++) memcpy(out + theirs[i] * bytes, rbuf + i * bytes, bytes);
    }
    free(mine); free(theirs);
    return rc;
}
