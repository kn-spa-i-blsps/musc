CXX ?= g++
CXXFLAGS ?= -O3 -mcpu=native -std=c++17 -Wall -Wextra
JPEG_PREFIX ?= $(shell brew --prefix jpeg-turbo 2>/dev/null)
ifneq ($(JPEG_PREFIX),)
CPPFLAGS += -I$(JPEG_PREFIX)/include
LDFLAGS += -L$(JPEG_PREFIX)/lib
endif

CORE = src/decoder.cpp src/receiver.cpp
BUILD = build

PYTHON ?= python3
PY_SUFFIX = $(shell $(PYTHON)-config --extension-suffix)
PY_INCLUDES = $(shell $(PYTHON) -m pybind11 --includes 2>/dev/null || $(PYTHON)-config --includes)

all: $(BUILD)/ledrx_rec

python: $(BUILD)/ledrx$(PY_SUFFIX)

$(BUILD)/ledrx$(PY_SUFFIX): $(CORE) src/pyledrx.cpp src/*.hpp src/codebook.h
	@mkdir -p $(BUILD)
	$(CXX) $(CXXFLAGS) -shared -fPIC -fvisibility=hidden $(PY_INCLUDES) -o $@ $(CORE) src/pyledrx.cpp

$(BUILD)/ledrx_rec: $(CORE) src/recording.cpp src/ledrx_rec.cpp src/*.hpp src/codebook.h
	@mkdir -p $(BUILD)
	$(CXX) $(CXXFLAGS) $(CPPFLAGS) -o $@ $(CORE) src/recording.cpp src/ledrx_rec.cpp $(LDFLAGS) -lturbojpeg -lpthread

clean:
	rm -rf $(BUILD)

.PHONY: all python clean
