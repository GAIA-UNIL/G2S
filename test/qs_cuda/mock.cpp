extern "C" {
#ifndef LEGACY_PLUGIN
int g2s_cudaQsScoreVersion() { return 2; }
#endif
void g2s_cudaGetDeviceCount(int* count) { *count = 2; }
void c_NvidiaGPUAcceleratorDevice() {}

int g2s_cudaGetDeviceUUID(int ordinal, unsigned char* bytes) {
	for(int i = 0; i < 16; ++i) bytes[i] = i * 17;
	bytes[0] = ordinal == 1 ? 0xab : 0;
	return 1;
}
}
