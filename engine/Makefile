ifeq ($(origin CC), default)
CC := $(shell command -v clang >/dev/null 2>&1 && echo clang || echo gcc)
endif
CFLAGS  = -O3 -march=native -fno-math-errno -fno-trapping-math -fopenmp -Wall -Wextra -std=c11
LDFLAGS = -fopenmp -lm

.PHONY: all clean

all: libwar_engine.so war_bench

libwar_engine.so: war_engine.c war_engine.h
	$(CC) $(CFLAGS) -fPIC -shared war_engine.c -o libwar_engine.so $(LDFLAGS)

war_bench: war_bench.c war_engine.c war_engine.h
	$(CC) $(CFLAGS) war_bench.c war_engine.c -o war_bench $(LDFLAGS)

clean:
	rm -f libwar_engine.so war_bench
