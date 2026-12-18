#include "CudaCheck.h"
#pragma once
#define DIMSIZE 3
#define MAX_BONDS 15
#define THREADS_PERBLOCK 512
#define SMCOUNT 68
#define PI 3.1415926
#define SHORTDIS ((i - j > 4) && (i - j < 20))
#define LONGDIS ((i - j > 100) && (i - j < 250))
#define SHORTDIS_ ((i_ - j_ > 4) && (i_ - j_ < 20))
#define LONGDIS_ ((i_ - j_ > 100) && (i_ - j_ < 250))