/* fovea.h — (0.4.0) foveated neural rendering, steered by the head: the network runs at its full size where the viewer
   looks and on fewer pixels towards the sides, and not at all at the far edges, which keep the picture as it came.

   Rodolfo (6 Dec 2026): «sí, hazlo, y en usuarios con ultrawide que se use su cámara».

   THE WARP. After FoveatedDLSS5's foveation (https://github.com/maximedgoulet/FoveatedDLSS5, MIT, Copyright (c) 2025
   Carlos Lopez Jr.; its src/addons/dlss5/FOVEATION.md; the notice is in third_party/FoveatedDLSS5/). Ported as an
   algorithm, none of its code: per axis and separable, the network's grid has density 1 (the pass's own size) in a centre
   zone, falls off with a smoothstep to the contour density (`contour`, 0.5 by default) over half the contour's width, keeps
   that out to the contour's outer edge, and beyond it there is no grid at all: the picture keeps its own pixels there,
   with a soft fade (a quarter of the contour's width, at least 2 % of the axis). The grid is the integral of the density;
   the picture's pixels go to the grid in closed form (nr_post.comp: «stretch»), the grid's pixels to the picture by
   Newton on the fall-off band only (nr_pre.comp: «squeeze»). The motion vectors, the flow and the depth are read through
   the same warp, so they land on the same grid.

   WHAT IS OURS.
   - The zones are VISUAL ANGLES, not parts of the screen: a cone around where the head points, turned into parts of
     the screen by the panel's size (its EDID, from SpatialHub) and the distance the camera measures. Generous: this is
     the head's direction, not the eyes'.
   - The centre FOLLOWS THE HEAD (SpatialHub's headshare: the monitor's stereo camera, or any webcam), with hysteresis:
     it moves only on a clear turn of the head and then glides, and it goes back to the middle when the head is lost.
   - THE HISTORY SURVIVES A MOVE. FoveatedDLSS5 resets the network's history whenever the centre moves. Here the history
     is carried through BOTH warps: a grid pixel goes to the picture with this frame's warp, back along the motion, and
     to the previous grid with the previous frame's warp (nr_frame.glsl, previousUv). Only a new grid SIZE (another zone
     size, a distance far from the last) starts the history again.
   - The grid's size is that of the zones centred, which is the largest they can need (the density is symmetric and
     falls away from the centre): moving the centre never changes the size, so it never builds a new graph.

   The same file in both modules (plugin.cpp, viewer.cpp). */
#pragma once

#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <time.h>
#include <unistd.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <string>

namespace fovea {

/* one axis, in parts of it (0..1): centre, the full zone's half width, the fall-off's width, the contour's outer half width */
struct Axis {
  float c = 0.5f, a = 0.5f, t = 0.0f, b = 0.5f;
};
struct Zone {
  bool on = false;
  Axis x, y;
  float ratio = 0.5f;   /* the contour's density */
};

/* the density's integral from the centre out to `x` (>= 0) */
inline double integral(double x, double a, double t, double r) {
  if (x <= a) return x;
  const double u = t > 1e-6 ? std::min((x - a) / t, 1.0) : 1.0;
  return a + r * (x - a) + (1.0 - r) * t * (u - u * u * u + 0.5 * u * u * u * u);
}
inline double signedIntegral(double s, const Axis &ax, double r) {
  const double d = s - ax.c;
  return d < 0.0 ? -integral(-d, ax.a, ax.t, r) : integral(d, ax.a, ax.t, r);
}
/* the grid's width over the axis, in parts of the pass's own size */
inline double span(const Axis &ax, double r) {
  const double lo = std::max(0.0, (double)ax.c - ax.b), hi = std::min(1.0, (double)ax.c + ax.b);
  return signedIntegral(hi, ax, r) - signedIntegral(lo, ax, r);
}

/* what the user chose (the settings' `foveated*` lines) */
struct Options {
  bool on = false;
  bool followHead = true;
  bool overlay = false;
  int size = 1;              /* 0 small · 1 medium · 2 large */
  float contour = 0.5f;      /* the contour's density: 0.25..0.9 */
  float scale = 1.0f;        /* the user's own size for the area, times the size's angles: 1 is the one recommended */
  float panelCm[2] = {0, 0}; /* the screen's size, as SpatialHub read it from its EDID; 0: not said */
  float distanceCm = 0.0f;   /* fixed distance; 0: the camera's, or 60 cm */
  /* for measuring only: the history starts again whenever the centre moves, as FoveatedDLSS5 does (viewer module) */
  bool resetOnMove = false;
};

inline bool parse(const std::string &k, const std::string &v, Options &o) {
  const auto yes = [](const std::string &s) { return !(s == "0" || s == "no" || s == "off" || s.empty()); };
  if (k == "foveated") o.on = yes(v);
  else if (k == "foveated_follow_head") o.followHead = yes(v);
  else if (k == "foveated_overlay") o.overlay = yes(v);
  else if (k == "foveated_size") o.size = v == "small" ? 0 : v == "large" ? 2 : 1;
  else if (k == "foveated_scale") o.scale = std::min(2.0f, std::max(0.5f, (float)std::atof(v.c_str())));
  else if (k == "foveated_reset_on_move") o.resetOnMove = yes(v);
  else if (k == "foveated_contour") o.contour = std::min(0.9f, std::max(0.25f, (float)std::atof(v.c_str())));
  else if (k == "foveated_panel_cm") {
    float w = 0, h = 0;
    if (std::sscanf(v.c_str(), "%f %f", &w, &h) == 2 && w > 5 && h > 5 && w < 400 && h < 300) o.panelCm[0] = w, o.panelCm[1] = h;
  } else if (k == "foveated_distance_cm") o.distanceCm = std::min(200.0f, std::max(0.0f, (float)std::atof(v.c_str())));
  else return false;
  return true;
}

/* the cones, half angles in degrees: the full zone and the contour's outer edge. Generous, for the head is not the eyes */
constexpr double kFullDeg[3] = {10.0, 12.5, 15.0};
constexpr double kContourDeg[3] = {18.0, 22.5, 28.0};
const char *const kSizeNames[3] = {"small", "medium", "large"};

/* a screen of this shape when SpatialHub did not say its size: 32" at 16:9, 34" at 21:9, 49" at 32:9 */
inline void panelGuess(double aspect, double cm[2]) {
  if (aspect > 3.0) cm[0] = 119.5, cm[1] = 33.6;
  else if (aspect > 2.1) cm[0] = 79.7, cm[1] = 33.4;
  else cm[0] = 70.8, cm[1] = 39.8;
  /* another shape: the 16:9's height, its own width */
  if (aspect <= 2.1 && std::fabs(aspect - 16.0 / 9.0) > 0.05) cm[0] = cm[1] * aspect;
}

/* the zones for a centre, a distance and a screen */
inline Zone zoneAt(const Options &o, double cx, double cy, double distanceCm, const double panelCm[2]) {
  Zone z;
  z.ratio = o.contour;
  const int i = std::min(2, std::max(0, o.size));
  /* the user's scale widens or narrows both cones; tan of at most 80 degrees */
  const double k = std::min(2.0, std::max(0.5, (double)o.scale));
  const double full = distanceCm * std::tan(std::min(80.0, kFullDeg[i] * k) * M_PI / 180.0),
               outer = distanceCm * std::tan(std::min(80.0, kContourDeg[i] * k) * M_PI / 180.0);
  const auto axis = [&](double c, double cm) {
    Axis ax;
    /* the centre is at least a tenth of the screen, and the contour at least as wide as it */
    ax.a = (float)std::min(0.5, std::max(0.05, full / cm));
    ax.b = (float)std::max((double)ax.a, outer / cm);
    ax.t = 0.5f * (ax.b - ax.a);
    /* the full zone stays on the screen: held flush with its edge */
    ax.c = (float)(ax.a >= 0.5f ? 0.5 : std::min(1.0 - ax.a, std::max((double)ax.a, c)));
    return ax;
  };
  z.x = axis(cx, panelCm[0]), z.y = axis(cy, panelCm[1]);
  z.on = true;
  return z;
}

/* the grid's size for a pass of `valid` pixels, with the zones of this size and distance centred (the largest it can be) */
inline uint32_t gridSize(uint32_t valid, const Axis &centred, double r) {
  Axis ax = centred;
  ax.c = 0.5f;
  return std::max(64u, std::min(valid, (uint32_t)std::ceil((double)valid * span(ax, r))));
}

/* ---- the head: SpatialHub's headshare (src/headshare.h there), read here without SpatialHub's code ----
   Version 1 is the head's place; SpatialHub 2.7.9 adds after it where the head points on the panel and the panel's size.
   A file of version 1 is read as one: the head's place is then where it points */
namespace share {
constexpr uint32_t kMagic = 0x53484431;   /* "SHD1" */
constexpr uint32_t kMoreMagic = 0x53485832;   /* "SHX2": the second part is there */
struct Shared {
  uint32_t magic;
  uint32_t seq;
  int32_t pid;
  int32_t seen;
  double at;
  double cm[3];
  /* (2.7.9) */
  uint32_t more;
  int32_t lookKind;    /* 0 none · 1 the head's place only · 2 the head's direction */
  double look[2];      /* where it points on the panel: centimetres from its middle, x to the right, y upwards */
  double panelCm[2];   /* the panel the pose is measured on; 0: not known */
};
constexpr size_t kFirstPart = offsetof(Shared, more);
}  // namespace share

struct Head {
  bool seen = false;
  int kind = 0;               /* 1 the head's place · 2 its direction */
  double look[2] = {0, 0};    /* cm from the panel's middle, y upwards */
  double distanceCm = 60.0;
  double panelCm[2] = {0, 0};
};

inline double clockNow() {
  timespec t{};
  clock_gettime(CLOCK_MONOTONIC, &t);
  return (double)t.tv_sec + 1e-9 * (double)t.tv_nsec;
}

class HeadReader {
 public:
  ~HeadReader() {
    if (map_) munmap(map_, mapped_);
  }
  /* the last pose younger than half a second. No wait, no lock: the writer's sequence number says whether it is whole.
     The writer's pid is not looked at: inside Steam's container it is another process space; the age says enough */
  bool read(Head &out) {
    const double t = clockNow();
    if (!map_ && t - lookedAt_ > 1.0) open(t);
    if (!map_) return false;
    share::Shared copy{};
    bool whole = false;
    for (int k = 0; k < 4 && !whole; k++) {
      const uint32_t a = __atomic_load_n(&map_->seq, __ATOMIC_ACQUIRE);
      if (a & 1u) continue;
      std::memcpy(&copy, (const void *)map_, mapped_);
      __atomic_thread_fence(__ATOMIC_ACQUIRE);
      whole = __atomic_load_n(&map_->seq, __ATOMIC_RELAXED) == a;
    }
    if (!whole || copy.magic != share::kMagic || t - copy.at > 0.5 || copy.at > t + 1.0) {
      /* a writer that is gone may come back with a new file: look again now and then */
      if (t - lookedAt_ > 5.0) munmap(map_, mapped_), map_ = nullptr;
      return false;
    }
    out.seen = copy.seen != 0;
    out.distanceCm = copy.cm[2] > 20.0 && copy.cm[2] < 200.0 ? copy.cm[2] : 60.0;
    if (mapped_ >= sizeof(share::Shared) && copy.more == share::kMoreMagic && copy.lookKind > 0) {
      out.kind = copy.lookKind, out.look[0] = copy.look[0], out.look[1] = copy.look[1];
      out.panelCm[0] = copy.panelCm[0], out.panelCm[1] = copy.panelCm[1];
    } else {
      out.kind = 1, out.look[0] = copy.cm[0], out.look[1] = copy.cm[1];
    }
    return out.seen;
  }

 private:
  void open(double t) {
    lookedAt_ = t;
    std::string name = "/spatialhub-head-" + std::to_string((unsigned)getuid());
    if (const char *e = std::getenv("SPATIALHUB_HEADSHARE")) name = e;
    else if (const char *e2 = std::getenv("ODYSSEYVK_HEADSHARE")) name = e2;
    const int fd = shm_open(name.c_str(), O_RDONLY, 0);
    if (fd < 0) return;
    struct stat st{};
    if (fstat(fd, &st) != 0 || (size_t)st.st_size < share::kFirstPart) {
      close(fd);
      return;
    }
    /* never past the file's end: a file of version 1 is mapped as one */
    mapped_ = (size_t)st.st_size >= sizeof(share::Shared) ? sizeof(share::Shared) : share::kFirstPart;
    void *p = mmap(nullptr, mapped_, PROT_READ, MAP_SHARED, fd, 0);
    close(fd);
    map_ = p == MAP_FAILED ? nullptr : (share::Shared *)p;
  }
  share::Shared *map_ = nullptr;
  size_t mapped_ = 0;
  double lookedAt_ = -10.0;
};

/* ---- the centre, steered ---- */
class Steer {
 public:
  /* this frame's zones for a picture of this shape. Never null: without a head, the middle */
  Zone update(const Options &o, uint32_t width, uint32_t height) {
    const double t = clockNow();
    const double dt = last_ > 0.0 ? std::min(0.1, std::max(0.0, t - last_)) : 0.0;
    last_ = t;
    const double aspect = height ? (double)width / (double)height : 16.0 / 9.0;
    Head h;
    const bool have = o.followHead && reader_.read(h);
    /* the screen's size: SpatialHub's word in the settings, else the head's writer's, else a guess by the shape */
    double panel[2];
    if (o.panelCm[0] > 0) panel[0] = o.panelCm[0], panel[1] = o.panelCm[1];
    else if (have && h.panelCm[0] > 5.0 && h.panelCm[1] > 5.0) panel[0] = h.panelCm[0], panel[1] = h.panelCm[1];
    else panelGuess(aspect, panel);
    /* the picture fills the screen (a game full screen; the viewer's frame): a picture of another shape is fitted in */
    const double screenAspect = panel[0] / panel[1];
    if (std::fabs(aspect - screenAspect) > 0.02) {
      if (aspect > screenAspect) panel[1] = panel[0] / aspect;
      else panel[0] = panel[1] * aspect;
    }
    /* the distance, in steps: a new step is a new grid (a new graph and a fresh history), so only when the head has been
       well away from the last one for two seconds */
    const double measured = o.distanceCm > 0.0f ? o.distanceCm : have ? h.distanceCm : 60.0;
    if (bucket_ <= 0.0) bucket_ = measured;
    if (std::fabs(measured - bucket_) > 0.15 * bucket_) {
      if (awaySince_ < 0.0) awaySince_ = t;
      else if (t - awaySince_ > 2.0) bucket_ = measured, awaySince_ = -1.0, distanceSteps++;
    } else {
      awaySince_ = -1.0;
    }
    /* where the head points, in parts of the picture (y down) */
    double tx = 0.5, ty = 0.5;
    if (have) {
      tx = 0.5 + h.look[0] / panel[0], ty = 0.5 - h.look[1] / panel[1];
      lostAt_ = -1.0, kind = h.kind;
    } else {
      if (lostAt_ < 0.0) lostAt_ = t;
      /* held where it was for a second (a blink of the tracker), then back to the middle */
      if (t - lostAt_ < 1.0) tx = cx_, ty = cy_;
      kind = 0;
    }
    tx = std::min(1.0, std::max(0.0, tx)), ty = std::min(1.0, std::max(0.0, ty));
    const Zone probe = zoneAt(o, 0.5, 0.5, bucket_, panel);
    /* hysteresis: still until the head points well off the centre (a third of the full zone), then a glide of ~0.12 s
       until it is close (a twentieth), then still again */
    const double ox = (tx - cx_) / probe.x.a, oy = (ty - cy_) / probe.y.a;
    const double off = std::sqrt(ox * ox + oy * oy);
    if (!gliding_ && off > 0.33) gliding_ = true, moves++;
    if (gliding_) {
      const double k = 1.0 - std::exp(-dt / 0.12);
      cx_ += (tx - cx_) * k, cy_ += (ty - cy_) * k;
      if (off < 0.05) gliding_ = false;
    }
    Zone z = zoneAt(o, cx_, cy_, bucket_, panel);
    centred = probe;
    return z;
  }
  int kind = 0;            /* where this frame's centre came from: 0 the middle (no head) · 1 the head's place · 2 its direction */
  long moves = 0;          /* glides started: each a clear turn of the head */
  long distanceSteps = 0;  /* new distance steps: each a new grid */
  Zone centred;            /* the same zones in the middle: what the grid's size is made from */

 private:
  HeadReader reader_;
  double cx_ = 0.5, cy_ = 0.5, last_ = -1.0, lostAt_ = -1.0, bucket_ = 0.0, awaySince_ = -1.0;
  bool gliding_ = false;
};

/* the shaders' foveation parameters (nr_frame.glsl), after the rest of Params: this frame's warp and the previous one's */
struct Params {
  uint32_t on = 0;
  float ratio = 0.5f;
  uint32_t overlay = 0;
  uint32_t prevOn = 0;
  float now[8] = {0, 0, 0, 0, 0, 0, 0, 0};    /* cx, cy, ax, ay, tx, ty, bx, by */
  float prev[8] = {0, 0, 0, 0, 0, 0, 0, 0};
};
inline void pack(const Zone &z, float out[8]) {
  out[0] = z.x.c, out[1] = z.y.c, out[2] = z.x.a, out[3] = z.y.a, out[4] = z.x.t, out[5] = z.y.t, out[6] = z.x.b, out[7] = z.y.b;
}

}  // namespace fovea
