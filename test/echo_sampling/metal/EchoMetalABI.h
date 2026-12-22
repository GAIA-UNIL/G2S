// G2S Echo Sampling. GNU GPL v3 or later.
// Shared declarations for the Objective-C++ compiler check and Metal shader.
#ifndef G2S_ECHO_METAL_ABI_H
#define G2S_ECHO_METAL_ABI_H

enum : unsigned {
    esThreads = 64, esKeep = 8, esMaxNeighbors = 32,
    esMaxCandidates = (esMaxNeighbors + 1) * esKeep + 32,
    esMissing = 0xffffffffu
};

struct EsBatch {
    unsigned events, candidates, observations, trainingCells;
};

struct EsEvent {
    unsigned firstCandidate, candidateCount;
    unsigned firstObservation, observationCount;
    unsigned salt;
};

struct EsObservation {
    int offset;          // Signed x-fastest TI lag in cells
    unsigned category;   // Same encoding as the training grid
};

struct EsResult {
    unsigned index[esKeep];
};

static_assert(sizeof(EsBatch) == 16 && sizeof(EsEvent) == 20 &&
              sizeof(EsObservation) == 8 && sizeof(EsResult) == 32, "ES Metal ABI mismatch");

#endif
