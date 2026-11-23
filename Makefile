CC     = mpicc
CFLAGS = -O2 -Wall -Wextra -std=c11
SRC    = bench.c allgather/allgather.c broadcast/broadcast.c

all: build/bench

build/bench: $(SRC) allgather/allgather.h broadcast/broadcast.h
	@mkdir -p build
	$(CC) $(CFLAGS) -o $@ $(SRC)

clean:
	rm -rf build

.PHONY: all clean