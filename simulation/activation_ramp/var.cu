#include "CudaCheck.h"
#include "var.h"

namespace media {
	float beta = 3.0;
	float mu = 0.01;
}

namespace rouse {
	float b = 1.0;
	float k = 3 / (media::beta * b * b);
}

namespace lj {
	float sigma = 1.0;
	float epi = 1.0/(media::beta);
	float cutoff = 1.12 * sigma;

	float Ecut = 100.0 * epi;
	float ro = 0.792 * sigma;

	//another part
	float rc = 0.8 * sigma;
	float rb = 0.4 * sigma;
	float barrier = 100.0/(media::beta);
}

namespace bend {
	float ka = 10 * lj::epi;
}

namespace fene {
	float kb = 30 / (media::beta * lj::sigma * lj::sigma);
	float R0 =  2.0 * lj::sigma;
}

namespace kick {
	float kappa_short1 = 0.025f;
	float kappa_short2 = 0.025f;
	float kappa_long = 0.005f;
	float ksb = 0;
	float klb = 0;
	float ks = 0;
	float l = 0.005*lj::sigma;
	float s0 = 1.0;
	float p10 = 1;
	float p_slide = 0;
}

namespace var {
	//Particle
	unsigned int seed = 114514 + sim::ensembleID; // random number
	//Box
	float boxlength = 200 * lj::sigma;
	//host rand engine
	std::default_random_engine e;
	std::uniform_real_distribution<float> u(0, 1.0);
}

namespace sim {
	int kickTime = 5e5;
	int warm_cycles = 100;
	float dt = 1.0e-4 / (media::mu);
	int totalnumber = 3000;
	int activenumber = 3000;
	int ensembleID = 1;
	int stepsPersecond = int(1.0/dt);
	bool isRandConfig = true;
	bool isCofRij = false;
	bool isInputFile = false;
	double kb_start = 0.0;
	double kb_end = 1.0;
	int kb_updates = 0;
	int ramp_delay_cycles = 5000;
	int ramp_interval_cycles = 1000;
	__device__ __constant__ int totalnumber_;
	__device__ __constant__ int activenumber_; 
}
