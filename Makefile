# Dolus 3 — Linux / Colab / VPS 빌드
# Cxxdroid에서는 src/main.cpp 를 직접 열어 빌드한다 (단일 TU).
CXX      ?= g++
CXXFLAGS ?= -std=c++17 -O3 -fno-math-errno -pthread -DNDEBUG -Wall -Wextra
ARCH     ?= native
TARGET   := dolus3
SRC      := src/main.cpp
HEADERS  := $(shell find src -name '*.h')

all: $(TARGET)

$(TARGET): $(SRC) $(HEADERS)
	$(CXX) $(CXXFLAGS) -march=$(ARCH) -o $@ $(SRC)

debug: $(SRC) $(HEADERS)
	$(CXX) -std=c++17 -O1 -g -pthread -fsanitize=address,undefined -Wall -Wextra -o $(TARGET)-debug $(SRC)

check: $(SRC) $(HEADERS)
	$(CXX) -std=c++17 -fsyntax-only -Wall -Wextra $(SRC)

test: $(TARGET)
	echo "test all" | ./$(TARGET)

clean:
	rm -f $(TARGET) $(TARGET)-debug

.PHONY: all debug check test clean
