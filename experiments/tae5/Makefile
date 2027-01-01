NEUROCORE ?= /tmp/nc-latest
CXXFLAGS ?= -O3 -march=native -Wall -Wextra
.PHONY: all test
all:
	$(CXX) -std=c++17 $(CXXFLAGS) -pthread -I$(NEUROCORE)/include main.cpp -o tae5
test: all
	./tae5 test
