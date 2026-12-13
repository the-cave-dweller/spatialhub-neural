/* steer_test.cpp — (0.5.10) the area following the head (src/fovea.h, Steer), on the CPU: a head written to a headshare of
   the test's own, and the centre read sixty times a second. It says how far the centre moves in one frame at most (no
   jumps), how long it takes to reach 80 % of a turn, and that it rests where the head rests.
     c++ -std=c++17 -O1 -Isrc tests/steer_test.cpp -o /tmp/steer_test && /tmp/steer_test */
#include "fovea.h"

#include <atomic>
#include <cstdio>
#include <string>
#include <thread>

namespace share = fovea::share;

static int bad = 0;
static void check(bool ok, const char *what, double v = NAN) {
  if (std::isnan(v)) std::printf("%s %s\n", ok ? "ok  " : "BAD ", what);
  else std::printf("%s %s (%.3f)\n", ok ? "ok  " : "BAD ", what, v);
  bad += !ok;
}

/* the writer: SpatialHub's layout (share::Shared), the look point in centimetres from the panel's middle */
struct Writer {
  share::Shared *s = nullptr;
  explicit Writer(const std::string &name) {
    const int fd = shm_open(name.c_str(), O_RDWR | O_CREAT, 0600);
    if (fd < 0 || ftruncate(fd, sizeof(share::Shared)) != 0) return;
    s = (share::Shared *)mmap(nullptr, sizeof(share::Shared), PROT_READ | PROT_WRITE, MAP_SHARED, fd, 0);
    close(fd);
  }
  double distance = 60.0;
  void put(double x, double y, bool seen = true) {
    const uint32_t q = s->seq;
    s->seq = q | 1u;
    __atomic_thread_fence(__ATOMIC_RELEASE);
    s->magic = share::kMagic, s->pid = getpid(), s->seen = seen ? 1 : 0, s->at = fovea::clockNow();
    s->cm[0] = x, s->cm[1] = y, s->cm[2] = distance;
    s->more = share::kMoreMagic, s->lookKind = 2, s->look[0] = x, s->look[1] = y, s->panelCm[0] = 59.7, s->panelCm[1] = 33.6;
    __atomic_store_n(&s->seq, (q | 1u) + 1u, __ATOMIC_RELEASE);
  }
};

int main() {
  const std::string name = "/spatialhub-steer-test-" + std::to_string(getpid());
  setenv("SPATIALHUB_HEADSHARE", name.c_str(), 1);
  Writer w(name);
  if (!w.s) return 2;
  fovea::Options o;
  o.on = true, o.follow = fovea::kHead;
  fovea::Steer steer;
  auto frame = [&](double x, double y) {
    w.put(x, y);
    std::this_thread::sleep_for(std::chrono::microseconds(16667));
    return steer.update(o, 3840, 2160);
  };
  fovea::Zone z{};
  for (int k = 0; k < 90; k++) z = frame(0.0, 0.0);   /* the reader opens within a second */
  check(std::fabs(z.x.c - 0.5) < 0.01 && std::fabs(z.y.c - 0.5) < 0.01, "at rest in the middle");
  /* a turn: the head's point 15 cm right (a quarter of the width) at once */
  double worst = 0.0, last = z.x.c, reached = -1.0;
  const double goal = 0.5 + 15.0 / 59.7;
  for (int k = 0; k < 60; k++) {
    z = frame(15.0, 0.0);
    worst = std::max(worst, std::fabs(z.x.c - last)), last = z.x.c;
    if (reached < 0.0 && z.x.c - 0.5 > 0.8 * (goal - 0.5)) reached = (k + 1) / 60.0;
  }
  check(reached > 0.0 && reached <= 0.25, "80 % of a quarter-width turn within a quarter of a second (s)", reached);
  check(worst < 0.06, "never more than 6 % of the width in one frame (largest step)", worst);
  check(std::fabs(z.x.c - goal) < 0.005, "rests where the head points", z.x.c);
  /* a slow sway of 2 cm follows smoothly, a little at a time, and does not overshoot */
  double over = 0.0, lo = 1.0, hi = 0.0;
  for (int k = 0; k < 120; k++) {
    const double x = 15.0 + 2.0 * std::sin(k / 60.0 * 2.0 * M_PI * 0.5);
    z = frame(x, 0.0);
    over = std::max(over, (double)z.x.c - (0.5 + 17.0 / 59.7));
    if (k >= 5) lo = std::min(lo, (double)z.x.c), hi = std::max(hi, (double)z.x.c);
  }
  check((hi - lo) * 59.7 > 0.75 * 4.0, "a 2 cm sway is followed, no dead zone (cm of the 4 swung)", (hi - lo) * 59.7);
  check(over < 0.002, "a sway never overshoots (beyond its edge)", over);
  /* (0.5.10) the distance: a new step is a new graph. The head 90 cm away for three seconds is one step; then the tracker
     loses it for four seconds (the headshare says not seen, as when nobody writes it) and finds it again: no step back to
     60 cm and none forward again (before, two new graphs) */
  w.distance = 90.0;
  for (int k = 0; k < 180; k++) frame(15.0, 0.0);
  const long steps = steer.distanceSteps;
  const double width = steer.centred.x.b;
  check(steps == 1, "the head 90 cm away is one distance step", (double)steps);
  for (int k = 0; k < 240; k++) {
    w.put(15.0, 0.0, false);
    std::this_thread::sleep_for(std::chrono::microseconds(16667));
    z = steer.update(o, 3840, 2160);
  }
  check(steer.kind == 0 && std::string(steer.sourceName(o.follow)) == "middle" &&
        std::fabs(z.x.c - 0.5) < 0.005 && std::fabs(z.y.c - 0.5) < 0.005,
        "after losing the face the area returns to the middle");
  for (int k = 0; k < 120; k++) frame(15.0, 0.0);
  check(steer.distanceSteps == steps, "a head lost for four seconds and found again builds no new grid (new steps)", (double)(steer.distanceSteps - steps));
  check(std::fabs(steer.centred.x.b - width) < 1e-6, "the grid's zones keep their size through the loss");
  shm_unlink(name.c_str());
  std::printf("%s\n", bad ? "FAILED" : "all ok");
  return bad != 0;
}
