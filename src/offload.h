/* offload.h — (0.5.0) the network on the other card: the modes, what crosses the links and what Automatic decides.
   Pure: no Vulkan, no files. Both modules use it, and SpatialHub's menu has the same arithmetic for its estimate
   (src/neural_offload.h there). docs/DESIGN.md, section 20, has the design and the numbers measured on Rodolfo's machine.

   THE MODES, with Neural Forge's names in SpatialHub's menu:
     game        «la tarjeta del juego»: everything on the card that draws (today's behaviour, and what any doubt falls to).
     roundtrip   «ida y vuelta»: the network on the other card. What crosses is at the NETWORK's size, never the picture's:
                 out, three words a pixel of its field (the display proxy and the previous answer carried here, as halves);
                 back, one word a pixel (the answer's edit on that proxy). The edit lands one or two holds later and is
                 carried to the frame it lands on along the motion, as the edit cache carries its own; nothing is shown
                 later and the game never waits for the other card.
     second      «la muestra ella»: the other card shows the frame and runs the network there, in SpatialHub's viewer
                 (viewer.so). In a game's hold this module then stands aside: the frame is not edited twice.
     auto        «Automática»: the game's card, unless what was measured says the round trip saves the game's card time and
                 its answers come back in time (decide(), below). Never «second» by itself: which card shows a game is
                 decided when it starts, not in a hold.

   THE LINKS. Two GeForce cards cannot copy peer to peer (MEASURED: `nvidia-smi topo -p2p` says NS both ways, no Vulkan device
   group holds both, and a dma-buf of one card's memory is refused by the other) so a crossing is a write into the computer's
   memory over one card's link and a read from it over the other's. Each card's link is measured where it can be (the
   module's own timestamps around its copies) and otherwise taken from its PCIe generation and lanes at the efficiency
   measured on Rodolfo's machine (`tests/offload_bench`). */
#pragma once

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <string>

namespace offload {

enum Mode { kAuto = 0, kGame = 1, kRoundTrip = 2, kSecond = 3 };
inline const char *const kModeNames[] = {"auto", "game", "roundtrip", "second"};
inline Mode modeNamed(const std::string &v) {
  if (v == "game" || v == "off" || v == "0") return kGame;
  if (v == "roundtrip" || v == "round-trip" || v == "round_trip") return kRoundTrip;
  if (v == "second" || v == "second-shows" || v == "shows") return kSecond;
  return kAuto;
}

/* bytes per pixel of the network's field: out (nr_send.comp) and back (packEdit in nr_frame.glsl) */
constexpr double kBytesOut = 12.0, kBytesBack = 4.0;

/* a card's link: what it carries each way, in bytes a second. 0: not known */
struct Link {
  int gen = 0, width = 0;
  double down = 0.0;   /* the card writing into the computer's memory */
  double up = 0.0;     /* the card reading from it */
  bool measured = false;
};
/* PCIe's own arithmetic (8b/10b up to 2.0, 128b/130b after): the raw rate one way */
inline double rawBytesPerSecond(int gen, int width) {
  static const double kGts[] = {0.0, 2.5, 5.0, 8.0, 16.0, 32.0, 64.0};
  if (gen < 1 || gen > 6 || width < 1) return 0.0;
  const double code = gen <= 2 ? 0.8 : 128.0 / 130.0;
  return kGts[gen] * 1e9 * (double)width * code / 8.0;
}
/* the share of the raw rate a copy got, MEASURED with tests/offload_bench on 6 Dec 2026 (docs/DESIGN.md 20.3): the RTX 4090
   on PCIe 4.0 x16 (26.3 GB/s both ways, 83 % of 31.5) and the RTX 5080 on 4.0 x4 (6.8 down, 6.4 up: 86 and 81 % of 7.9). Used until a card's own copies have been timed */
constexpr double kDownShare = 0.84, kUpShare = 0.81;
inline Link linkOf(int gen, int width) {
  Link l;
  l.gen = gen, l.width = width;
  l.down = rawBytesPerSecond(gen, width) * kDownShare;
  l.up = rawBytesPerSecond(gen, width) * kUpShare;
  return l;
}
/* x4 or narrower: SpatialHub's warning (offload.h there) */
inline bool narrow(const Link &l) { return l.width > 0 && l.width <= 4; }

inline double ms(double bytes, double rate) { return rate > 0.0 ? bytes / rate * 1000.0 : 0.0; }

/* what the round trip costs at one field size */
struct Estimate {
  double outMb = 0.0, backMb = 0.0;   /* per hold */
  double homeMs = 0.0;      /* the card that shows the frame: its write of what goes, its read of what comes back, the carry */
  double remoteMs = 0.0;    /* the other card: its read, the network, its write */
  double latencyMs = 0.0;   /* from the hold that sends to the answer in the computer's memory */
  double linkShare = 0.0;   /* of the busier link, at the frame rate given */
  int lagHolds = 0;         /* how many holds later the answer lands, at that frame rate (1 at best) */
  bool known = false;
};
/* `pixels` of the network's field; `netMs`: the network on the other card (0: not known, a guess is used); `fps` the game's.
   The carry on the card that shows the frame is MEASURED at about 0.13 ms per million pixels (the edit cache's pass) */
inline Estimate estimate(double pixels, const Link &home, const Link &other, double netMs, double fps) {
  Estimate e;
  if (pixels <= 0.0 || home.down <= 0.0 || home.up <= 0.0 || other.down <= 0.0 || other.up <= 0.0) return e;
  const double out = pixels * kBytesOut, back = pixels * kBytesBack;
  e.outMb = out / 1e6, e.backMb = back / 1e6;
  e.homeMs = ms(out, home.down) + ms(back, home.up) + 0.13 * pixels / 1e6 + 0.10;
  /* without a measure: the network's floor (about 2.6 ms, the 224 launches) and 6.6 ms at 1920x1080 on an RTX 5080 */
  const double net = netMs > 0.0 ? netMs : std::max(2.6, 6.6 * pixels / (1920.0 * 1080.0));
  e.remoteMs = ms(out, other.up) + net + ms(back, other.down);
  /* the hold's own write ends with the hold; then the other card's part, and the waiting for it to see the input (0.25 ms) */
  e.latencyMs = ms(out, home.down) + e.remoteMs + 0.25;
  if (fps > 0.0) {
    const double frame = 1000.0 / fps;
    e.lagHolds = std::max(1, (int)std::ceil(e.latencyMs / frame));
    const double perSecond = (out + back) * fps;
    e.linkShare = std::max(perSecond / std::min(home.down, home.up), perSecond / std::min(other.down, other.up));
  }
  e.known = true;
  return e;
}

/* ---- Automatic ----
   Rodolfo: «que la automática sea la default» (for Neural Forge's; the same here). It keeps the network on the game's card
   unless all of these hold, each said as the reason when it does not:
     - there is another card that can run it (an RTX 40 or newer), and the frame has motion vectors (the edit is carried
       along them) and one pass without the compare line (the round trip carries one model's one pass);
     - the network has been timed on the game's card (a second of it there first: «game» until then);
     - the answers come back within `maxLag` holds at the game's frame rate, and use under 70 % of either link;
     - and the game's card saves at least a millisecond and a quarter of the network's time: what the round trip costs it
       (its write, its read, the carry) against the network it no longer runs.
   Then it is tried, as Neural Forge's trial is: if the game's frames a second fall more than 3 % below what they were on the
   game's card, or under half the holds get an answer in time, it goes back to the game's card for this size until the size
   or the settings change. */
struct Inputs {
  bool otherCard = false, capable = false;
  bool motion = false, onePass = false, compare = false;
  double pixels = 0.0;
  double gameNetMs = 0.0;   /* the network measured on the game's card; 0 not yet */
  double otherNetMs = 0.0;  /* on the other card; 0 not yet */
  double fps = 0.0;
  Link home, other;
  int maxLag = 2;
};
struct Decision {
  bool roundTrip = false;
  std::string why;   /* in English, for the log and the status file */
  Estimate est;
};
inline Decision decide(const Inputs &in) {
  Decision d;
  d.est = estimate(in.pixels, in.home, in.other, in.otherNetMs, in.fps);
  const auto no = [&](const char *why) {
    d.why = why;
    return d;
  };
  if (!in.otherCard) return no("there is no other card");
  if (!in.capable) return no("the other card cannot run the network (an RTX 40 or newer is needed)");
  if (!in.motion) return no("the frame has no motion vectors to carry the edit along");
  if (!in.onePass) return no("more than one pass: the round trip carries one");
  if (in.compare) return no("the compare line runs two models: both stay on the game's card");
  if (in.gameNetMs <= 0.0) return no("timing the network on the game's card first");
  if (!d.est.known) return no("the links are not known");
  const double frame = in.fps > 0.0 ? 1000.0 / in.fps : 16.7;
  if (d.est.latencyMs > in.maxLag * frame) return no("its answers would come back too late at this frame rate");
  if (d.est.linkShare > 0.70) return no("it would fill a link");
  const double saved = in.gameNetMs - d.est.homeMs;
  if (saved < 1.0 || saved < 0.25 * in.gameNetMs) return no("the game's card would save too little");
  d.roundTrip = true;
  d.why = "the game's card saves the network's time and the answers come back in time";
  return d;
}

}  // namespace offload
