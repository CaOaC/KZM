#include "CudaCheck.h"
#include "InputOutput.h"
#include <string>
#include <zlib.h>
#include <stdlib.h>
#include <errno.h>
#ifdef _WIN32
#include <filesystem>
#else
#include <sys/statvfs.h>
#include <unistd.h>
#endif

namespace {
long savedFrames=0;
const long FRAMES_PER_PART=500;
void trajectoryPath(char* path,long part) {
 snprintf(path,256,"./Output/trajectory_kI%.8g_kII%.8g_ems%d.part%04ld.dump.gz",kick::kappa_short1,kick::kappa_long,sim::ensembleID,part);
}
void markReady(long part) {
char path[256],ready[300]; trajectoryPath(path,part);
snprintf(ready,sizeof(ready),"%s.ready",path); FILE* fp=fopen(ready,"w");
if(!fp){perror("ready marker");exit(25);} fprintf(fp,"sealed\n");if(fclose(fp)!=0){perror("ready close");exit(25);}
}
}


InputOutput::InputOutput()
{
}

void InputOutput::outPara()
{
    FILE* pFile;

    char FPATH[100] = "";
    sprintf(FPATH, "./Output/para_kappa%.1f_%.1f.txt", kick::kappa_short1, kick::kappa_long);

    pFile = fopen(FPATH, "w");

    fprintf(pFile, "ACTIVENUMBER: %d\n", sim::activenumber);
    fprintf(pFile, "PASSIVENUMBER: %d\n", sim::totalnumber - sim::activenumber);
    fprintf(pFile, "kappa: %f\n", kick::kappa_short1);
    fprintf(pFile, "kappa_long:%f\n", kick::kappa_long);
    fprintf(pFile, "kb_start: %.17g\nkb_end: %.17g\nkb_updates: %d\n",
            sim::kb_start, sim::kb_end, sim::kb_updates);
    fprintf(pFile, "ramp_delay_cycles: %d\nramp_interval_cycles: %d\n",
            sim::ramp_delay_cycles, sim::ramp_interval_cycles);
    fprintf(pFile, "l: %f\n", kick::l);
    fprintf(pFile, "s0: %f\n", kick::s0);
    fprintf(pFile, "beta: %f\n", media::beta);
    fprintf(pFile, "mu: %f\n", media::mu);
    fprintf(pFile, "boxLength: %f\n", var::boxlength);
    fprintf(pFile, "totalCycles: %d\n", sim::kickTime);

    fclose(pFile);

}

void InputOutput::appendXyzTrajectory(unsigned int dimension, const Particle& particles, bool clearFile)
{
    if(clearFile){savedFrames=0; return;}
    if(savedFrames%FRAMES_PER_PART==0){
#ifdef _WIN32
        if(std::filesystem::space(".").available < 16ULL*1024*1024*1024) {
            fprintf(stderr,"[FATAL] Less than 16 GiB free\n"); exit(25);
        }
#else
        struct statvfs fs;
        while(statvfs(".",&fs)==0 && (double)fs.f_bavail*fs.f_frsize<16.0*1024*1024*1024){
            fprintf(stderr,"[WAIT] Disk below 16 GiB; waiting for verified transfer\n");
            sleep(60);
        }
#endif
    }
    char path[256]; trajectoryPath(path,savedFrames/FRAMES_PER_PART);
    gzFile fp=gzopen(path,savedFrames%FRAMES_PER_PART==0?"wb3":"ab3");
    if(!fp){perror("trajectory open");exit(25);}
    bool ok=gzprintf(fp,"ITEM: TIMESTEP\n%f\n",particles.kmc->totalKmcTime)>0;
    ok=ok && gzprintf(fp,"ITEM: BOX BOUNDS pp pp pp\n0 %f\n0 %f\n0 %f\n",var::boxlength,var::boxlength,var::boxlength)>0;
    ok=ok && gzprintf(fp,"ITEM: NUMBER OF ATOMS\n%d\n",sim::totalnumber)>0;
    ok=ok && gzprintf(fp,"ITEM: ATOMS id type x y z con_I con_II ix iy iz\n")>0;
    for(unsigned int i=0;i<sim::totalnumber;++i){
        ok=ok && gzprintf(fp,"%d %d %5.4f %5.4f %5.4f %d %d %d %d %d\n",i+1,
          i<sim::activenumber?1:2,particles.prop[i].pos[0],particles.prop[i].pos[1],
          dimension==3?particles.prop[i].pos[2]:0,particles.prop[i].kickNumber,
          particles.prop[i].kickNumber1,particles.prop[i].periodic[0],
          particles.prop[i].periodic[1],particles.prop[i].periodic[2])>0;
    }
    int status=gzclose(fp);
    if(!ok || status!=Z_OK){fprintf(stderr,"[FATAL] trajectory write failed\n");exit(25);}
    ++savedFrames;
    if(savedFrames%FRAMES_PER_PART==0)markReady(savedFrames/FRAMES_PER_PART-1);
}

void InputOutput::finishTrajectory(){if(savedFrames>0)markReady((savedFrames-1)/FRAMES_PER_PART);}

void InputOutput::appendKickFrequency(Particle&, bool)
{
    // All per-particle kick counters are retained in the compressed trajectory.
}

void InputOutput::appendCenterPosition(const Particle& particles, bool clearFile)
{
    FILE* fp;
    // Wipe existing trajectory file.
    char FPATH[100] = "";
    sprintf(FPATH, "./Output/CenterPOS_ems_%d.txt", sim::ensembleID);
    if (clearFile)
    {
        fp = fopen(FPATH, "w");
        fclose(fp);
    }
    else {
        fp = fopen(FPATH, "a");

        float x = 0; float y = 0; float z = 0;

        for (int i = 0; i < sim::totalnumber; i++) {
            x += (particles.prop[i].pos[0] + particles.prop[i].periodic[0] * var::boxlength);
            y += (particles.prop[i].pos[1] + particles.prop[i].periodic[1] * var::boxlength);
            z += (particles.prop[i].pos[2] + particles.prop[i].periodic[2] * var::boxlength);
        }

        fprintf(fp, "%f %f %f\n", x / sim::totalnumber, y / sim::totalnumber, z / sim::totalnumber);

        fclose(fp);
    }
}

void InputOutput::outContactMap(Particle& p)
{
    p.cm->deviceToHost();
    FILE* pFile;
    char FPATH[100] = "";
    sprintf(FPATH, "./Output/contactmap_ems_%d.txt", sim::ensembleID);
    pFile = fopen(FPATH, "w");
    for (int i = 0; i < sim::totalnumber; i++) {
        for (int j = 0; j < sim::totalnumber; j++) {
            fprintf(pFile, "%d ", p.cm->CM[i * sim::totalnumber + j]);
        }
        fprintf(pFile, "\n");
    }
    fclose(pFile);
}

void InputOutput::outDistanceMap(Particle& p, int cnt)
{
    p.cm->deviceToHost();
    FILE* pFile;
    char FPATH[100] = "";
    sprintf(FPATH, "./Output/distancemap_ems_%d.txt", sim::ensembleID);
    pFile = fopen(FPATH, "w");
    for (int i = 0; i < sim::totalnumber; i++) {
        for (int j = 0; j < sim::totalnumber; j++) {
            fprintf(pFile, "%f ", p.cm->dis[i * sim::totalnumber + j]/cnt);
        }
        fprintf(pFile, "\n");
    }
    fclose(pFile);
}

void InputOutput::appendCorrelationTrajectory(const Particle& particles, bool clearFile)
{
    FILE* fp;
    //Wipe existing trajectory file.
    char FPATH[100] = "";
    sprintf(FPATH, "./Output/trajForCorrelation_ems_%d.txt", sim::ensembleID);

    if (clearFile) {
        fp = fopen(FPATH, "w");
        fclose(fp);
        return;
    }

    fp = fopen(FPATH, "a");

    float x = 0; float y = 0; float z = 0;

    for (int i = 0; i < sim::totalnumber; i++) {
        x = particles.prop[i].pos[0] + particles.prop[i].periodic[0] * var::boxlength;
        y = particles.prop[i].pos[1] + particles.prop[i].periodic[1] * var::boxlength;
        z = particles.prop[i].pos[2] + particles.prop[i].periodic[2] * var::boxlength;
        fprintf(fp, "%f %f %f\n", x, y, z);
    }
    fclose(fp);
}

void InputOutput::readTopo(Particle& p)
{
    FILE* fp;
    char FPATH[100] = "";
    sprintf(FPATH, "./Input/input.txt");

    fp = fopen(FPATH, "r");

    for (int i = 0; i < sim::totalnumber; i++) {
        //read atomid atomtype
        int atominfo[2] = {0, 0};
        for (int j = 0; j < 2; j++) {
            fscanf(fp, "%d", &atominfo[j]);
        }
        //read atom position
        for (int j = 0; j < DIMSIZE; j++) {
            fscanf(fp, "%f", &p.prop[i].pos[j]);
        }
        //read periodic number
        for (int j = 0; j < DIMSIZE; j++) {
            fscanf(fp, "%d", &p.prop[i].periodic[j]);
        }
    }
    fclose(fp);
    CUDA_CHECK(cudaMemcpy(p.prop_, p.prop, sizeof(Prop) * sim::totalnumber, cudaMemcpyHostToDevice));
}

void InputOutput::outTopo(Particle& p, Box& box, bool clearFile)
{
    FILE* pFile;

    char FPATH[100] = "";
    sprintf(FPATH, "./Output/TOPO_kappa_%.1f_%.1f.data", kick::kappa_short1, kick::kappa_long);

    //Wipe existing trajectory file.
    if (clearFile) {
        pFile = fopen(FPATH, "w");
        fclose(pFile);
    }

    int total_number = p.get_bondnumber();

    pFile = fopen(FPATH, "a");
    fprintf(pFile, "LAMMPS data file for Rousechain generated by c++\n");
    fprintf(pFile, "\n\n");
    fprintf(pFile, "%d atoms\n", sim::totalnumber);
    fprintf(pFile, "3 atom types\n");
    fprintf(pFile, "1 bond types\n");
    fprintf(pFile, "%d bonds\n", total_number);
    fprintf(pFile, "\n\n");
    fprintf(pFile, "0 %f xlo xhi\n", box.d[0]);
    fprintf(pFile, "0 %f ylo yhi\n", box.d[1]);
    fprintf(pFile, "0 %f zlo zhi\n", box.d[2]);
    fprintf(pFile, "\n\n");
    fprintf(pFile, "Masses\n");
    fprintf(pFile, "\n");
    fprintf(pFile, "1 1.0\n");
    fprintf(pFile, "2 1.0\n");
    fprintf(pFile, "3 1.0\n");
    fprintf(pFile, "\n");
    fprintf(pFile, "Atoms\n\n");

    for (int i = 0; i < sim::totalnumber; i++) {
        if (i < sim::activenumber) {
            if (p.prop[i].IsActive) {
                fprintf(pFile, "%d %d %f %f %f\n", i + 1, 1, p.prop[i].pos[0], p.prop[i].pos[1], p.prop[i].pos[2]);
            }
            else {
                fprintf(pFile, "%d %d %f %f %f\n", i + 1, 1, p.prop[i].pos[0], p.prop[i].pos[1], p.prop[i].pos[2]);
            }
        }
        else
            fprintf(pFile, "%d %d %f %f %f\n", i + 1, 2, p.prop[i].pos[0], p.prop[i].pos[1], p.prop[i].pos[2]);
    }
    fprintf(pFile, "\n\nBonds\n\n");
    int cnt = 0;
    for (int i = 0; i < sim::totalnumber-1; i++) {   
        bool output = true;
        if (output) {
            fprintf(pFile, "%d %d %d %d\n", ++cnt, 1, i + 1, i+2);
        }
    }
    fclose(pFile);
}

void InputOutput::outAdj(Particle& p, int t)
{
    CUDA_CHECK(cudaMemcpy(p.kmc->flag, p.kmc->flag_, sizeof(int) * sim::activenumber * sim::activenumber, cudaMemcpyDeviceToHost));
    FILE* fp;
    char FPATH[100] = "";
    snprintf(FPATH, sizeof(FPATH), "./Output/adj/adj_%d.txt", t);
    fp = fopen(FPATH, "w");
    for (int i = 0; i < sim::activenumber * sim::activenumber; i++) {
        fprintf(fp, "%d\n", p.kmc->flag[i]);
    }
    fclose(fp);
}

void InputOutput::readAdj(Particle& p, const char* filename) {
    FILE* fp;
    char FPATH[100] = "";
    sprintf(FPATH, "./Input/%s", filename);
    fp = fopen(FPATH, "r");
    for (int i = 0; i < sim::activenumber * sim::activenumber; i++) {
        fscanf(fp, "%d", &p.kmc->flag[i]);
    }
    fclose(fp);
    CUDA_CHECK(cudaMemcpy(p.kmc->flag_, p.kmc->flag, sizeof(int) * sim::activenumber * sim::activenumber, cudaMemcpyHostToDevice));
}
