/* neural_extract.h — SpatialHub Neural's extractor of the official model, as a C entry point (plugin 0.4.3).

   The plugin folder (~/.local/share/spatialhub/plugins/neural/ or <prefix>/lib/spatialhub/plugins/neural/) carries
   `extract.so`, which exports only these functions. SpatialHub opens it with dlopen, looks them up with dlsym, and
   never links against it; the same extraction is `neural-models extract <dll> [--out DIR] [--replace]`.

   What it does: reads the user's own nvngx_dlssnr.dll (checked: a PE32+ x86-64 DLL with NVIDIA's NGX exports, a DLSSNR
   version resource of build 310.x, its WEIGHTS_HT resource whole and every record the size the network has) and writes
   the official extraction (manifest.json and model/<stage>.e4m3) into `out_dir`, byte for byte what Neural Forge's
   `extract-model` writes from the same file. Nothing is downloaded and nothing of the DLL is kept besides the extraction:
   once this returns 0, the DLL can be deleted. */
#ifndef SPATIALHUB_NEURAL_EXTRACT_H
#define SPATIALHUB_NEURAL_EXTRACT_H

#include <stddef.h>

#ifdef __cplusplus
extern "C" {
#endif

#define SHN_EXTRACT_ABI 1

/* SHN_EXTRACT_ABI of the library: a caller that knows another number does not call the rest */
int shn_extract_abi(void);

/* Checks `dll_path` and extracts it into `out_dir` (NULL or "": the plugin's own place, $XDG_DATA_HOME or
   ~/.local/share, then spatialhub/plugins/neural/model/full, which the plugin looks in first). The folder is written
   under another name and renamed when whole. An extraction already there is left alone unless `replace` is nonzero;
   if it is the same extraction, that is a success.
   Returns 0 extracted (or already there, the same), 1 refused or failed. `message` (may be NULL) receives `key = value`
   lines, NUL-terminated and cut to `message_size`: on success `folder`, `build`, `verified` (1: a build whose extraction
   this plugin knows by its SHA-256), `bytes`, `state` (extracted | unchanged); on failure `error`. */
int shn_extract_dlssnr(const char *dll_path, const char *out_dir, int replace, char *message, size_t message_size);

/* The same checks without writing anything: 0 the file can be extracted, 1 not. `message` as above (`build`,
   `verified`, `sha256`, or `error`). */
int shn_check_dlssnr(const char *dll_path, char *message, size_t message_size);

#ifdef __cplusplus
}
#endif

#endif
