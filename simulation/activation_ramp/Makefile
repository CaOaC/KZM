# ====== Compilers ======
NVCC      ?= nvcc
CXX       ?= g++

ARCH_SM   ?= 80
NVCC_ARCH  = -gencode arch=compute_$(ARCH_SM),code=sm_$(ARCH_SM) \
             -gencode arch=compute_$(ARCH_SM),code=compute_$(ARCH_SM)

# ====== Flags ======
CXXFLAGS  = -O3 -Wall -std=c++17 $(INCLUDES) -MMD -MP
NVCCFLAGS = -O3 -std=c++17 -Xcompiler -Wall -rdc=true $(NVCC_ARCH) $(INCLUDES) -MMD -MP

# CXXFLAGS  += -g
# NVCCFLAGS += -G -lineinfo

LDFLAGS   = -lcurand -lz
TARGET    = kickModel

# ====== Sources / Objects ======
OBJS = main.o Interract.o Cell.o Box.o InputOutput.o Particle.o var.o System.o PullMethod.o

CU_SRCS   = $(patsubst %.o,%.cu,$(OBJS))
CPP_SRCS  = $(patsubst %.o,%.cpp,$(OBJS))

DEPS      = $(OBJS:.o=.d)

# ====== Default ======
.PHONY: all clean
all: $(TARGET)

# ====== Link ======
$(TARGET): $(OBJS)
	$(NVCC) $(NVCCFLAGS) -o $@ $^ $(LDFLAGS)

# ====== Compile rules ======
%.o: %.cu
	$(NVCC) $(NVCCFLAGS) -c -o $@ $<

%.o: %.cpp
	$(CXX) $(CXXFLAGS) -c -o $@ $<

-include $(DEPS)

# ====== Clean ======
clean:
	rm -f $(TARGET) $(OBJS) $(DEPS)
