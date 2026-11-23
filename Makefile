CC     = mpicc
CFLAGS = -O2 -Wall -Wextra -std=c11 -Iallgather -Ibroadcast
SRC    = bench.c allgather/allgather.c broadcast/broadcast.c
HDR    = allgather/allgather.h broadcast/broadcast.h

all: build/bench

build/bench: $(SRC) $(HDR)
	@mkdir -p build
	$(CC) $(CFLAGS) -o $@ $(SRC)

clean:
	rm -rf build

.PHONY: all clean
