/* extract_test.cpp — extract.so as SpatialHub calls it: dlopen, dlsym, the ABI number, then check or extract.
     extract_test PLUGIN_FOLDER check DLL
     extract_test PLUGIN_FOLDER extract DLL OUT_DIR
   Prints what the library says and exits with its status (tests/run_extract_test.sh runs it). */
#include <dlfcn.h>
#include <stdio.h>
#include <string.h>

#include "spatialhub/neural_extract.h"

int main(int argc, char **argv) {
  if (argc < 4) {
    fprintf(stderr, "usage: extract_test PLUGIN_FOLDER check DLL | extract DLL OUT_DIR\n");
    return 2;
  }
  char path[4096];
  snprintf(path, sizeof path, "%s/extract.so", argv[1]);
  void *so = dlopen(path, RTLD_NOW | RTLD_LOCAL);
  if (!so) {
    fprintf(stderr, "cannot open %s: %s\n", path, dlerror());
    return 2;
  }
  int (*abi)(void) = (int (*)(void))dlsym(so, "shn_extract_abi");
  int (*check)(const char *, char *, size_t) = (int (*)(const char *, char *, size_t))dlsym(so, "shn_check_dlssnr");
  int (*extract)(const char *, const char *, int, char *, size_t) = (int (*)(const char *, const char *, int, char *, size_t))dlsym(so, "shn_extract_dlssnr");
  if (!abi || !check || !extract || abi() != SHN_EXTRACT_ABI) {
    fprintf(stderr, "extract.so does not have the entry points of ABI %d\n", SHN_EXTRACT_ABI);
    return 2;
  }
  char message[1024];
  int status;
  if (strcmp(argv[2], "check") == 0) status = check(argv[3], message, sizeof message);
  else status = extract(argv[3], argc > 4 ? argv[4] : NULL, 0, message, sizeof message);
  fputs(message, stdout);
  dlclose(so);
  return status;
}
