/*
 * bench <allgather|broadcast> <algo> <bytes> [iters=20] [warmup=3]
 *
 * allgather: bytes per rank, total received = p * bytes
 * broadcast: total message size, root is always rank 0
 *
 * Check correctness first, then benchmark using the slowest rank per run.
 * Output CSV: collective,algo,ranks,bytes,median_s,min_s
 */
#include <mpi.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "allgather.h"
#include "broadcast.h"

typedef int (*ag_fn)(const void *, void *, size_t, MPI_Comm);
typedef int (*bc_fn)(void *, size_t, int, MPI_Comm);

static const struct { const char *name; ag_fn fn; } AG[] = {
    {"ring", allgather_ring}, {"recdbl", allgather_recdbl}, {"swing", allgather_swing}};
static const struct { const char *name; bc_fn fn; } BC[] = {
    {"binary_tree", bcast_binary_tree}, {"binomial_tree", bcast_binomial_tree}};

/* each rank gets distinct data so we can verify who sent what */
static unsigned char pat(int owner, size_t i) { return (unsigned char)(owner * 31 + i * 7 + 1); }

static int cmp(const void *a, const void *b)
{
    double x = *(const double *)a, y = *(const double *)b;
    return (x > y) - (x < y);
}

int main(int argc, char **argv)
{
    MPI_Init(&argc, &argv);
    int p, r, rc = 0;
    MPI_Comm_size(MPI_COMM_WORLD, &p);
    MPI_Comm_rank(MPI_COMM_WORLD, &r);
    if (argc < 4) {
        if (!r) fprintf(stderr, "usage: %s <allgather|broadcast> <algo> <bytes> [iters] [warmup]\n", argv[0]);
        MPI_Finalize();
        return 1;
    }

    const char *coll = argv[1], *algo = argv[2];
    size_t bytes = strtoull(argv[3], NULL, 10);
    int iters  = argc > 4 ? atoi(argv[4]) : 20;
    int warmup = argc > 5 ? atoi(argv[5]) : 3;

    // look up the algorithm instead of having a massive switch statement
    int is_ag = !strcmp(coll, "allgather");
    ag_fn ag = NULL;
    bc_fn bc = NULL;
    for (size_t i = 0; is_ag && i < sizeof AG / sizeof *AG; i++) 
        if (!strcmp(algo, AG[i].name)) 
            ag = AG[i].fn;
    for (size_t i = 0; !is_ag && i < sizeof BC / sizeof *BC; i++) 
        if (!strcmp(algo, BC[i].name)) 
            bc = BC[i].fn;
    if ((is_ag && !ag) || (!is_ag && (strcmp(coll, "broadcast") || !bc))) {
        if (!r) fprintf(stderr, "unknown collective/algo: %s %s\n", coll, algo);
        MPI_Finalize();
        return 1;
    }

    size_t rlen = is_ag ? bytes * p : bytes;
    unsigned char *send = malloc(bytes), *recv = calloc(rlen, 1);
    if (!send || !recv) { fprintf(stderr, "rank %d: out of memory\n", r); MPI_Abort(MPI_COMM_WORLD, 1); }
    for (size_t i = 0; i < bytes; i++) send[i] = pat(r, i);
    if (!is_ag && r == 0) memcpy(recv, send, bytes);

#define RUN() (is_ag ? ag(send, recv, bytes, MPI_COMM_WORLD) : bc(recv, bytes, 0, MPI_COMM_WORLD))

    /*
     * Verify before timing. For allgather, block k should contain rank k's
     * pattern. For broadcast, everything should match rank 0.
     * Allreduce propagates failures so every rank exits together.
     */
    rc = RUN();
    for (size_t i = 0; !rc && i < rlen; i++) {
        size_t blk = is_ag ? i / bytes : 0, off = is_ag ? i % bytes : i;
        if (recv[i] != pat((int)blk, off)) rc = 2;
    }
    int bad;
    MPI_Allreduce(&rc, &bad, 1, MPI_INT, MPI_MAX, MPI_COMM_WORLD);
    if (bad) {
        if (!r) fprintf(stderr, "%s/%s failed (code %d%s)\n", coll, algo, bad, bad == 2 ? ": wrong result" : ": not implemented or unsupported rank count");
        MPI_Finalize();
        return 2;
    }

    /*
     * T_run = max(T_0, T_1, ..., T_{p-1})
     *
     * A collective only finishes when the slowest rank finishes, so using
     * average rank time would make the algorithm look faster than it is.
     * Barrier before each run, and discard warmups to avoid startup noise.
     */
    double *ts = malloc(iters * sizeof *ts);
    for (int i = 0; i < warmup + iters; i++) {
        MPI_Barrier(MPI_COMM_WORLD);
        double t = MPI_Wtime();
        RUN();
        t = MPI_Wtime() - t;
        double tmax;
        MPI_Reduce(&t, &tmax, 1, MPI_DOUBLE, MPI_MAX, 0, MPI_COMM_WORLD);
        if (i >= warmup && !r) ts[i - warmup] = tmax;
    }

    // median is less sensitive to outliers, min shows the best observed run
    if (!r) {
        qsort(ts, iters, sizeof *ts, cmp);
        printf("%s,%s,%d,%zu,%.9f,%.9f\n", coll, algo, p, bytes, ts[iters / 2], ts[0]);
    }
    free(ts); free(send); free(recv);
    MPI_Finalize();
    return 0;
}