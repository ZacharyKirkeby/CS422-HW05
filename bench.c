/*
 * bench <allgather|broadcast> <algo> <bytes> [iters=20] [warmup=3] [root=0]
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

    size_t bytes = argc > 3 ? strtoull(argv[3], NULL, 10) : 0;
    int iters  = argc > 4 ? atoi(argv[4]) : 20;
    int warmup = argc > 5 ? atoi(argv[5]) : 3;
    int root   = argc > 6 ? atoi(argv[6]) : 0;
    if (argc < 4 || bytes == 0 || iters < 1 || root < 0 || root >= p) {
        if (!r) fprintf(stderr, "usage: %s <allgather|broadcast> <algo> <bytes> [iters] [warmup] [root]\n", argv[0]);
        MPI_Finalize();
        return 1;
    }

    const char *coll = argv[1], *algo = argv[2];
    int is_ag = !strcmp(coll, "allgather");
    ag_fn ag = NULL;
    bc_fn bc = NULL;
    for (size_t i = 0; is_ag && i < sizeof AG / sizeof *AG; i++) if (!strcmp(algo, AG[i].name)) ag = AG[i].fn;
    for (size_t i = 0; !is_ag && i < sizeof BC / sizeof *BC; i++) if (!strcmp(algo, BC[i].name)) bc = BC[i].fn;
    if ((is_ag && !ag) || (!is_ag && (strcmp(coll, "broadcast") || !bc))) {
        if (!r) fprintf(stderr, "unknown collective/algo: %s %s\n", coll, algo);
        MPI_Finalize();
        return 1;
    }

    /* allgather: send block + full result. broadcast: one buffer, in/out. */
    size_t rlen = is_ag ? bytes * p : bytes;
    unsigned char *send = is_ag ? malloc(bytes) : NULL, *recv = malloc(rlen);
    if ((is_ag && !send) || !recv) { fprintf(stderr, "rank %d: out of memory\n", r); MPI_Abort(MPI_COMM_WORLD, 1); }
    if (is_ag) {
        for (size_t i = 0; i < bytes; i++) send[i] = pat(r, i);
        memset(recv, 0, rlen);
    } else {
        /* Root holds the data; others start with its bitwise inverse so an untouched buffer can't pass the check. */
        for (size_t i = 0; i < bytes; i++) recv[i] = r == root ? pat(root, i) : (unsigned char)~pat(root, i);
    }

#define RUN() (is_ag ? ag(send, recv, bytes, MPI_COMM_WORLD) : bc(recv, bytes, root, MPI_COMM_WORLD))

    /* Correctness check (first run). */
    rc = RUN();
    for (int b = 0; !rc && b < (is_ag ? p : 1); b++)
        for (size_t i = 0; i < bytes; i++)
            if (recv[b * bytes + i] != pat(is_ag ? b : root, i)) { rc = 2; break; }
    int bad;
    MPI_Allreduce(&rc, &bad, 1, MPI_INT, MPI_MAX, MPI_COMM_WORLD);
    if (bad) {
        if (!r) fprintf(stderr, "%s/%s failed (code %d: %s)\n", coll, algo, bad,
                        bad == 2 ? "wrong result" : "error or unsupported rank count");
        MPI_Finalize();
        return 2;
    }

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
    if (!r) {
        qsort(ts, iters, sizeof *ts, cmp);
        printf("%s,%s,%d,%zu,%.9f,%.9f\n", coll, algo, p, bytes, ts[iters / 2], ts[0]);
    }
    free(ts); free(send); free(recv);
    MPI_Finalize();
    return 0;
}