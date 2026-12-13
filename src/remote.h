/* remote.h — (0.5.0) the network on the OTHER card: «ida y vuelta», the round trip (src/offload.h has the modes, and
   docs/DESIGN.md section 20 the whole design with what was measured).

   Two halves, in one process:

     THE CARD THAT SHOWS THE FRAME (the game's, in a hold; the viewer's module does not use it yet). Each hold it records, into the
     command buffer it is handed, five small passes and no network: nr_choose.comp (does an answer of the other card land
     now?), nr_fetch.comp (it lands: its edit on the proxy kept from its hold), nr_cache.comp with SHN_OFFLOAD (the edit
     carried to this frame along its motion; every hold, from the landed answer or from the last hold's), nr_post.comp (the
     picture, as always), and nr_send.comp (this hold's proxy and carried answer, written straight into the shared ring).
     Its command buffer never waits for the other card: an answer that is not there yet simply lands in a later hold.

     THIS FILE: THE OTHER CARD. A Vulkan device of the module's own on it, made through NVIDIA's driver directly (no layer
     of the game's sees it: SpatialHub's own, gamescope's, Neural Forge's or an overlay would otherwise wrap it), a thread
     that watches the ring, and for each hold that has finished sending: a copy of its input from the computer's memory
     (the transfer queue), the network's own two passes compiled for it (nr_pre.comp and nr_blend.comp with SHN_REMOTE)
     and the network between them (the compute queue), and its answer's edit written back into the ring with the hold's
     number last. The next input's copy runs while the network runs on the one before it.

   THE RING: page-aligned pages of the computer's memory that both devices import (VK_EXT_external_memory_host), kRing
   slots of input (three words a pixel of the network's field) and of answers (one word a pixel), each slot with a small
   head. The card that shows the frame writes an input slot's head `begin` = the hold's number, then the input, then `end`
   = the number; this thread takes the newest slot whose two numbers agree, copies it, and checks `begin` again after the
   copy (a slot written over meanwhile is dropped: «torn»). Answers' heads say the hold they answer, written after the
   answer. Nothing else is shared: the parameters of each hold come by post(), in this process.

   THREADS. The module's thread calls everything here but the worker's own loop; the network's host (src/nr/nr_host.h)
   serves one device at a time, so while this card has the network the game's card has none (the module retires its own
   before startNetwork(), and stopNetwork() returns once this card's is gone). */
#pragma once

#include <atomic>
#include <condition_variable>
#include <cstdint>
#include <map>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

#include "nr/network.h"
#include "offload.h"

namespace remote {

constexpr uint32_t kRing = 4;        /* slots of input and of answers */
constexpr uint32_t kSentWords = 3;   /* a pixel's input (nr_send.comp) */
constexpr uint32_t kBackWords = 1;   /* a pixel's answer (packEdit) */
constexpr uint32_t kProxyWords = 2;  /* a pixel's proxy kept on the card that shows the frame */

/* where things are in the ring, in bytes from its start */
struct Layout {
  uint32_t width = 0, height = 0;
  uint64_t inputHeads = 0;    /* kRing × 16 bytes: begin, end, width, height */
  uint64_t resultHeads = 0;   /* kRing × 16 bytes: the hold answered, width, height, 0 */
  uint64_t input = 0, inputStride = 0;
  uint64_t result = 0, resultStride = 0;
  uint64_t size = 0;
};
Layout layoutFor(uint32_t width, uint32_t height, uint64_t align);

/* a card's link as /sys says it (its lanes now, the lesser generation of the card and its slot), at the share of PCIe's
   arithmetic measured here (offload.h). The generation and lanes stay 0 when /sys is not readable */
offload::Link readLink(const std::string &pci);

/* the block both modules' parameters end with (nr_frame.glsl, `remoteSeq` on), in 32-bit words of the ring */
struct Params {
  uint32_t seq = 0, slot = 0, lag = 2, ring = kRing;
  uint32_t input = 0, inputStride = 0, result = 0, resultStride = 0;
  uint32_t resultHeads = 0, proxyStride = 0;
  /* (0.5.11) not the offload's: Ray Reconstruction's input in this hold (plugin.cpp, kGuided*; shaders/nr_frame.glsl). Here
     because these words were free at the end of the block both modules share */
  uint32_t guided = 0;
  float retainPassInput = 0.0f;   /* shared shader parameter for an intermediate pass */
};
inline Params paramsFor(const Layout &l, uint32_t seq, uint32_t lag) {
  Params p;
  p.seq = seq, p.slot = seq % kRing, p.lag = lag, p.ring = kRing;
  p.input = (uint32_t)(l.input / 4), p.inputStride = (uint32_t)(l.inputStride / 4);
  p.result = (uint32_t)(l.result / 4), p.resultStride = (uint32_t)(l.resultStride / 4);
  p.resultHeads = (uint32_t)(l.resultHeads / 4), p.proxyStride = l.width * l.height * kProxyWords;
  return p;
}
/* the offload's state on the card that shows the frame (nr_frame.glsl, OffloadState): host-visible, read once a second */
struct State {
  uint32_t applied, fresh, landedSeq, landedSlot, prevOn;
  float prev[8];
  uint32_t historyValid;
  uint32_t lagCounts[6];
  uint32_t pad[2];
  float zones[8 * 9];
};

/* the shared pages of one field size: zeroed, freed when the last holder lets go (each device frees its import first) */
struct Ring {
  Layout layout;
  void *pages = nullptr;
  uint64_t serial = 0;
  ~Ring();
  uint32_t word(uint64_t byteOffset) const { return __atomic_load_n((const uint32_t *)((const char *)pages + byteOffset), __ATOMIC_ACQUIRE); }
};
std::shared_ptr<Ring> makeRing(uint32_t width, uint32_t height, uint64_t align);

struct Options {
  /* the module's log (lines get «[remote] » in front) */
  void *logContext = nullptr;
  void (*log)(void *context, const char *line) = nullptr;
  uint8_t homeUuid[16] = {};   /* the card that shows the frame: never this one */
  std::string wantPci;         /* «0000:05:00.0»: this card; empty: the first other NVIDIA card */
  /* the two passes around the network, compiled with SHN_REMOTE (and SHN_VIEWER for the viewer's module) */
  const uint32_t *preSpv = nullptr;
  size_t preBytes = 0;
  const uint32_t *blendSpv = nullptr;
  size_t blendBytes = 0;
  /* the module's parameter block: its size and where its padded field's width and height are (this card fills them) */
  size_t paramsBytes = 0, fullWidthAt = 0, fullHeightAt = 0;
  size_t blendScaleAt = SIZE_MAX;   /* and the model's own cap on the history, which this card's model knows */
};

/* what happened since the last take(), for the status file */
struct Numbers {
  long done = 0, skipped = 0, torn = 0, loading = 0;
  double inMs = 0.0, netMs = 0.0, outMs = 0.0;   /* means, on this card's own timestamps */
  double latencyMs = 0.0;                         /* mean: from seeing an input whole to its answer written */
  double upRate = 0.0, downRate = 0.0;            /* this card's link as its copies went, bytes a second (0: none yet) */
};

class Remote {
 public:
  /* nullptr and why when there is no other card that can run the network, or its device cannot be made */
  static std::unique_ptr<Remote> open(const Options &options, std::string *why);
  ~Remote();

  const std::string &name() const { return name_; }   /* «NVIDIA GeForce RTX 5080» */
  const std::string &pci() const { return pci_; }     /* «0000:05:00.0» */
  uint64_t hostAlign() const { return hostAlign_; }

  /* the network on this card, with the model to start with; false and why when it cannot be. The game's card has none */
  bool startNetwork(const nrnet::Where &where, std::string *why);
  void stopNetwork();   /* returns once the network is gone and the device idle */
  bool hasNetwork() const { return started_.load(); }
  /* «idle», «loading», «ready», or «failed: …» */
  std::string networkState();
  void setModel(const std::string &model, int chain);

  /* the ring the next inputs come in (the old one is let go once nothing of this card uses it) */
  void attach(std::shared_ptr<Ring> ring);
  /* a hold's parameters, at its record: kept for the 16 newest holds */
  void post(uint32_t seq, const void *params, size_t bytes);
  Numbers take();
  std::string said();   /* what this card has run, in a line */

  struct Impl;   /* remote.cpp's */

 private:
  Remote() = default;
  std::unique_ptr<Impl> impl_;
  std::string name_, pci_;
  uint64_t hostAlign_ = 4096;
  std::atomic<bool> started_{false};
};

}  // namespace remote
