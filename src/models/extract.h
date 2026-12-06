/* extract.h — the extractor of the official model (src/models/extract.cpp), for `neural-models extract` and extract.so */
#pragma once

#include <cstdint>
#include <string>

#define SHN_EXTRACT_EXPORT __attribute__((visibility("default")))

namespace shn::extract {

struct Result {
  std::string build, sha256, folder, state;   /* state: extracted | unchanged */
  bool verified = false;                      /* a build whose extraction is known by the DLL's SHA-256 */
  uint64_t bytes = 0;
};
/* where the plugin looks first for the official extraction: <data>/spatialhub/plugins/neural/model/full */
std::string defaultOut();
/* the checks alone; throws std::runtime_error with the reason it is refused */
Result check(const std::string &dll);
/* the checks, then the extraction into `out` (empty: defaultOut()); throws with the reason on failure */
Result extract(const std::string &dll, const std::string &out, bool replace);

}  // namespace shn::extract
