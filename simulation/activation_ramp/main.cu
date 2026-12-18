#include "CudaCheck.h"

#include "cuda_runtime.h"
#include "device_launch_parameters.h"
#include <stdio.h>

#include "Particle.h"
#include "var.h"
#include "InputOutput.h"
#include "Interract.h"
#include "Cell.h"
#include "System.h"
#include <iostream>
#include <string>
#include <cmath>
#include <algorithm>
#include "PullMethod.h"

void ParaProcess(int argc, char* argv[]);
void setTemperature(Particle& p, HARMONIC& bond, LJ& nobond1, SC& nobond, Kratky_Porod& angle);


__global__ void CheckState(const Prop* prop, int n, int* bad) {
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i>=n) return;
    for(int k=0;k<3;++k) {
        if(!isfinite(prop[i].pos[k]) || !isfinite(prop[i].force[k])) atomicCAS(bad,-1,i);
    }
}
void validateState(Particle& p, const char* stage, long step) {
    static int* badGPU=nullptr;
    if(!badGPU) CUDA_CHECK(cudaMalloc((void**)&badGPU,sizeof(int)));
    int bad=-1;
    CUDA_CHECK(cudaMemcpy(badGPU,&bad,sizeof(int),cudaMemcpyHostToDevice));
    CheckState<<<calc_blocks(sim::totalnumber),THREADS_PERBLOCK>>>(p.prop_,sim::totalnumber,badGPU);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaMemcpy(&bad,badGPU,sizeof(int),cudaMemcpyDeviceToHost));
    if(bad>=0) {
        fprintf(stderr,"[FATAL] Non-finite particle %d at %s step %ld\n",bad+1,stage,step);
        exit(23);
    }
}

#define KICK
#define WARM 1
int main(int argc, char* argv[]) {
	
	setvbuf(stdout, nullptr, _IONBF, 0);
    ParaProcess(argc, argv);
    if(sim::totalnumber<100 || sim::activenumber!=sim::totalnumber || var::boxlength<=0 || sim::warm_cycles<0 || sim::kickTime<0) {
        fprintf(stderr,"[FATAL] Invalid N/an/L\n"); return 24;
    }
    if(!std::isfinite(kick::kappa_short1) || kick::kappa_short1 < 0
            || !std::isfinite(kick::kappa_long) || kick::kappa_long < 0
            || !std::isfinite(sim::kb_start) || sim::kb_start < 0
            || !std::isfinite((float)sim::kb_end) || sim::kb_end < sim::kb_start
            || sim::kb_updates <= 0 || sim::ramp_delay_cycles < 0
            || sim::ramp_interval_cycles <= 0 || sim::warm_cycles != 0
            || sim::kickTime % 1000 != 0
            || sim::kickTime / 10 <= sim::ramp_delay_cycles
                  + (long long)sim::kb_updates * sim::ramp_interval_cycles) {
        fprintf(stderr,"[FATAL] Invalid kb schedule. Set --kb-updates, --warm-cycles 0 and a full trajectory time.\n"); return 24;
    }
    kick::ksb = kick::klb = (float)sim::kb_start;
    int deviceCount=0;
    CUDA_CHECK(cudaGetDeviceCount(&deviceCount));
    if(deviceCount<1) { fprintf(stderr,"[FATAL] No CUDA GPU\n"); return 20; }
	CUDA_CHECK(cudaMemcpyToSymbol(sim::totalnumber_, &sim::totalnumber, sizeof(int)));
	CUDA_CHECK(cudaMemcpyToSymbol(sim::activenumber_, &sim::activenumber, sizeof(int)));

	Box box;
	Box* box_;
	CUDA_CHECK(cudaMalloc((void**)&box_, sizeof(Box)));
	TOGPU(&box, box_);

	InputOutput inout;
	inout.outPara();

	//nobond
	//SC nobond = SC(lj::sigma, lj::epi, lj::Ecut, lj::ro, lj::cutoff);
	SC nobond = SC(lj::sigma, lj::epi, lj::Ecut, lj::ro, lj::cutoff, lj::rc, lj::rb, lj::barrier);

	//bond
	//FENE bond = FENE(fene::kb, fene::R0);
	HARMONIC bond = HARMONIC(rouse::k, 0);
	//LJ bond1 = LJ(lj::epi, lj::sigma, lj::cutoff);
	SC bond1 = SC(lj::sigma, lj::epi, lj::Ecut, lj::ro, lj::cutoff, lj::rc, lj::rb, lj::barrier);

	Kratky_Porod angle = Kratky_Porod(bend::ka);

	//SPHRERCONFIE sphere = SPHRERCONFIE(1.0, 0.5*box.d[0]);

	Cell c = Cell(1.12 * lj::cutoff, box);
	c.memory();
	c.initial();

	std::random_device seed;

	var::e.seed(var::seed);
	//std::cout << var::e() << std::endl;

	Particle p;
	p.init(box);
    validateState(p,"initial",0);

	PullMethod pull;
	pull.memory();

	System s = System();
	s.memory();
	cudaEvent_t start, stop;
	float elapsedTime = 0.0;

	CUDA_CHECK(cudaEventCreate(&start));
	CUDA_CHECK(cudaEventCreate(&stop));
	CUDA_CHECK(cudaEventRecord(start, 0));

	//rouse relaxation 1000 s
	//sim::warm_cycles = 1e10;
	//inout.readAdj(p, "adj_153300.txt");
	inout.outTopo(p, box, true);
	CUDA_CHECK(cudaMemcpy(p.prop, p.prop_, sizeof(Prop) * sim::totalnumber, cudaMemcpyDeviceToHost));
	inout.appendXyzTrajectory(DIMSIZE, p, true);
    inout.appendXyzTrajectory(DIMSIZE,p,false);
	inout.appendKickFrequency(p, true);
	int cnt = 0;
	printf("warmstep is %d\n", sim::warm_cycles * sim::stepsPersecond);
#if WARM
	for (int i = 0; i < sim::warm_cycles * sim::stepsPersecond; i++) {
		//c.buildcelllist(p);
		s.runMD(p, c, box_, bond, bond1, nobond, pull);
        CUDA_CHECK(cudaPeekAtLastError());
        if(i%100==0) validateState(p,"MD",i);
		//if (i % (100*sim::stepsPersecond) == 0) {
		//	printf("it have been warmed %d s\n", 100 * cnt++);
		//	cudaMemcpy(p.prop, p.prop_, sizeof(Prop) * sim::totalnumber, cudaMemcpyDeviceToHost);
		//	inout.appendXyzTrajectory(DIMSIZE, p, false);
		//}
	}
	CUDA_CHECK(cudaMemcpy(p.prop, p.prop_, sizeof(Prop) * sim::totalnumber, cudaMemcpyDeviceToHost));
	if(sim::warm_cycles>0) inout.appendXyzTrajectory(DIMSIZE, p, false);
	validateState(p,"post-warm",sim::warm_cycles*sim::stepsPersecond);
	printf("[VALID] Warm-up complete, finite coordinates\n");

#endif 

	int cycles = 0;
	float t = 0;
	int MD_CYCLE;

	float dt = sim::dt;
	int lastTotalKicktime = 0;

#ifdef KICK
	int countkick = 0;
	int count = 0;
	s.tau = 1e3 *dt;
	if(s.tau != 10.0f) { fprintf(stderr,"[FATAL] Expected tau=10\n"); return 24; }
	FILE* rampLog = fopen("./Output/kb_vs_time.txt", "w");
	if(!rampLog) { perror("kb_vs_time.txt"); return 25; }
	fprintf(rampLog, "# cycle time kI kII ksb klb event\n");
	auto logRates = [&](const char* event) {
	    KMC gpu;
	    CUDA_CHECK(cudaMemcpy(&gpu, p.kmc_, sizeof(KMC), cudaMemcpyDeviceToHost));
	    if(gpu.kappa != kick::kappa_short1 || gpu.kappa_long != kick::kappa_long
	            || gpu.ksb != p.kmc->ksb || gpu.klb != p.kmc->klb || gpu.ksb != gpu.klb) {
	        fprintf(stderr,"[FATAL] Device rate mismatch at cycle %d\n",countkick); exit(26);
	    }
	    if(fprintf(rampLog, "%d %.17g %.9g %.9g %.9g %.9g %s\n", countkick,
	            p.kmc->totalKmcTime, gpu.kappa, gpu.kappa_long, gpu.ksb, gpu.klb, event)<0
	            || fflush(rampLog)!=0) { perror("kb log"); exit(25); }
	};
	logRates("initial");
	while (p.kmc->totalKmcTime < sim::kickTime) {

		//cudaMemcpy(p.prop, p.prop_, sizeof(Prop) * sim::totalnumber, cudaMemcpyDeviceToHost);
		//inout.appendXyzTrajectory(DIMSIZE, p, false);

		//cudaMemcpy(p.prop, p.prop_, sizeof(Prop) * sim::totalnumber, cudaMemcpyDeviceToHost);
		//inout.appendXyzTrajectory(DIMSIZE, p, false);


		//MD_CYCLE = s.tau/dt;
		MD_CYCLE = 100;
		for (int i = 0; i < MD_CYCLE; i++) {
			s.runMD(p, c, box_, bond, bond1, nobond, pull);
        CUDA_CHECK(cudaPeekAtLastError());
        if(i%100==0) validateState(p,"MD",i);
		}

		// At a shared time, the saved frame precedes the next KMC update.
		const int elapsed = countkick - sim::ramp_delay_cycles;
		if(elapsed > 0 && elapsed % sim::ramp_interval_cycles == 0) {
		    const int j = elapsed / sim::ramp_interval_cycles;
		    if(j <= sim::kb_updates) {
		        const double fraction = (double)j / sim::kb_updates;
		        const double kb = sim::kb_start + (sim::kb_end - sim::kb_start) * fraction;
		        p.kmc->ksb = p.kmc->klb = (float)kb;
		        CUDA_CHECK(cudaMemcpy(p.kmc_, p.kmc, sizeof(KMC), cudaMemcpyHostToDevice));
		        logRates("update");
		    }
		}
		validateState(p,"pre-KMC",countkick);
		s.runKMC(p, c, bond, bond1, nobond, angle, box_);
        validateState(p,"post-KMC",countkick);

		countkick++;
        p.kmc->totalKmcTime += s.tau;

		if ( countkick % 100 == 0) {
			CUDA_CHECK(cudaMemcpy(p.prop, p.prop_, sizeof(Prop) * sim::totalnumber, cudaMemcpyDeviceToHost));
			inout.appendXyzTrajectory(DIMSIZE, p, false);
			inout.appendKickFrequency(p, false);
			//inout.outAdj(p, countkick);
			printf("have done %f s!\n", p.kmc->totalKmcTime);
			logRates("frame");
		}


		/*
		if (1 / media::beta < 0.2) {
			if (cnt % 200 == 0) {
				media::beta = 1.0 / (1.0/media::beta - 0.1);

				setTemperature(p, bond, bond1, nobond, angle);

				printf("beta: %f\n", 1 / media::beta);
			}
		}
		*/

			//inout.appendCorrelationTrajectory(p, false);
			/*
			if (cnt % 100 == 0) {
				inout.appendXyzTrajectory(DIMSIZE, p, false);
				//inout.appendCenterPosition(p, false);
				//inout.outDistanceMap(p, count);
				printf("have done %d s and totoalKicktime is %f!\n", cnt, p.kmc.totalKmcTime);
			}
			*/
	}
	if(fclose(rampLog)!=0) { perror("kb_vs_time close"); return 25; }
#else
	int count = 0;
	int countstep = 0;
	int countct = 0;
	for (int i = 0; i < sim::kickTime; i++) {
		for (int j = 0; j < sim::stepsPersecond; j++) {
			p.runMD(box_, bond, nobond);
			countstep++;
		}
		cnt++;

		p.distanceMap(box_);

		count++;

		CUDA_CHECK(cudaMemcpy(p.prop, p.prop_, sizeof(Prop) * sim::totalnumber, cudaMemcpyDeviceToHost));
		inout.appendCorrelationTrajectory(p, false);

		if (cnt % 100 == 0) {
			inout.appendXyzTrajectory(DIMSIZE, p, false);
			inout.appendCenterPosition(p, false);
			inout.outDistanceMap(p, count);
			printf("have done %d s and totoalKicktime is %f!\n", cnt, p.kmc.totalKmcTime);
		}
		
	}
#endif // DEBUG
    validateState(p,"final",0);
    CUDA_CHECK(cudaMemcpy(p.prop,p.prop_,sizeof(Prop)*sim::totalnumber,cudaMemcpyDeviceToHost));
    if(sim::kickTime==0 || countkick%100!=0) inout.appendXyzTrajectory(DIMSIZE,p,false);
    inout.finishTrajectory();
    printf("[VALID] Completed requested simulation time %.0f\n",p.kmc->totalKmcTime);
}

void ParaProcess(int argc, char* argv[]) {
	for (int i = 1; i < argc; ++i) {
		std::string arg = argv[i];
		if ((arg == "-kI" || arg == "--kI") && i + 1 < argc) {
			kick::kappa_short1 = std::stof(argv[++i]);
			kick::kappa_short2 = kick::kappa_short1;
		}
		else if ((arg == "-kII" || arg == "--kII") && i + 1 < argc) {
			kick::kappa_long = std::stof(argv[++i]);
		}
		else if ((arg == "-t" || arg == "--t") && i + 1 < argc) {
			sim::kickTime = std::stoi(argv[++i]);
		}
		else if ((arg == "-l" || arg == "--l") && i + 1 < argc) {
			kick::l = std::stof(argv[++i]);
		}
		else if ((arg == "-s" || arg == "--s") && i + 1 < argc) {
			kick::s0 = std::stof(argv[++i]);
		}
		else if ((arg == "-N" || arg == "--N") && i + 1 < argc) {
			sim::totalnumber = std::stoi(argv[++i]);
		}
		else if ((arg == "-an" || arg == "--an") && i + 1 < argc) {
			sim::activenumber = std::stoi(argv[++i]);
		}
		else if ((arg == "-e" || arg == "--e") && i + 1 < argc) {
			sim::ensembleID = std::stoi(argv[++i]);
		}
		else if ((arg == "-L" || arg == "--L") && i + 1 < argc) {
			var::boxlength = std::stof(argv[++i]);
		}
		else if ((arg == "-seed" || arg == "--seed") && i + 1 < argc) {
			var::seed = std::stoi(argv[++i]);
		}
		else if (arg == "--kb-start" && i+1<argc) { sim::kb_start=std::stod(argv[++i]); }
		else if (arg == "--kb-end" && i+1<argc) { sim::kb_end=std::stod(argv[++i]); }
		else if (arg == "--kb-updates" && i+1<argc) { sim::kb_updates=std::stoi(argv[++i]); }
		else if (arg == "--ramp-delay" && i+1<argc) { sim::ramp_delay_cycles=std::stoi(argv[++i]); }
		else if (arg == "--ramp-interval" && i+1<argc) { sim::ramp_interval_cycles=std::stoi(argv[++i]); }
		else if (arg == "--input") { sim::isInputFile=true; sim::isRandConfig=false; }
		else if (arg == "--warm-cycles" && i+1<argc) { sim::warm_cycles=std::stoi(argv[++i]); }
		else if ((arg == "-p10" || arg == "--p10") && i + 1 < argc) {
			kick::p10 = std::stof(argv[++i]);
		}
		else if ((arg == "-p_slide" || arg == "--p_slide") && i + 1 < argc) {
			kick::p_slide = std::stof(argv[++i]);
		}
		else {
			std::cerr << "[FATAL] Unknown/incomplete argument " << arg << std::endl; exit(24);
		}
	}
}

/*
void setTemperature(Particle& p, FENE& bond, LJ& bond1, SC& nobond, Kratky_Porod& angle) {
	p.para.beta = media::beta;
	bond.kb = 30 / (media::beta * lj::sigma * lj::sigma);
	bond1.epsion = 1.0/(media::beta);
	nobond.epsion = 1.0 / (media::beta);
	nobond.Ecut = 4 * nobond.epsion;
	angle.ka = 2 / (media::beta);
}
*/

void setTemperature(Particle& p, HARMONIC& bond, LJ& bond1, SC& nobond, Kratky_Porod& angle) {
	p.para.beta = media::beta;
	bond.k = 3 / (media::beta * rouse::b * rouse::b);
	bond1.epsion = 1.0 / (media::beta);
	nobond.epsion = 1.0 / (media::beta);
	nobond.Ecut = 4 * nobond.epsion;
	angle.ka = 2 / (media::beta);
}
