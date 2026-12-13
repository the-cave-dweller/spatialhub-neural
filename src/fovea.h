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
   - The centre FOLLOWS THE HEAD (SpatialHub's headshare: the monitor's stereo camera, or any webcam) on a critically
     damped spring (0.5.10; before, with hysteresis and a glide), and it goes back to the middle when the head is lost.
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
#include <cstdio>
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
enum Follow { kHead = 0, kMotion = 1, kMiddle = 2, kDepth = 3 };
const char *const kFollowNames[] = {"head", "motion", "middle", "depth"};

struct Options {
  bool on = false;
  Follow follow = kMotion;   /* the game layer's default; the viewer starts with kDepth */
  bool overlay = false;
  int size = 1;              /* 0 small · 1 medium · 2 large */
  float contour = 0.5f;      /* the contour's density: 0.25..0.9 */
  float scale = 1.0f;        /* the user's own size for the area, times the size's angles: 1 is the one recommended */
  float panelCm[2] = {0, 0}; /* the screen's size, as SpatialHub read it from its EDID; 0: not said */
  float distanceCm = 0.0f;   /* fixed distance; 0: the camera's, or 60 cm */
  /* for measuring only: the history starts again whenever the centre moves, as FoveatedDLSS5 does (viewer module) */
  bool resetOnMove = false;
  bool faces = true;         /* (0.4.1) `foveated_faces`: a full-detail box on every face SpatialHub sees (see «faces» below); (0.5.11) on unless said otherwise */

  bool depthSelective() const { return on && follow == kDepth; }
};

inline bool parse(const std::string &k, const std::string &v, Options &o) {
  const auto yes = [](const std::string &s) { return !(s == "0" || s == "no" || s == "off" || s.empty()); };
  if (k == "foveated") o.on = yes(v);
  else if (k == "foveated_follow") {
    if (v == "depth") o.follow = kDepth;
    else if (v == "middle") o.follow = kMiddle;
    else if (v == "head") o.follow = kHead;
    else o.follow = kMotion;
  } else if (k == "foveated_near") {
    // The host appends sections in priority order. Apply the prototype flag at its position in that stream.
    if (v == "1") o.follow = kDepth;
    else if (v == "0" && o.follow == kDepth) o.follow = kMotion;
  } else if (k == "foveated_overlay") o.overlay = yes(v);
  else if (k == "foveated_size") o.size = v == "small" ? 0 : v == "large" ? 2 : 1;
  else if (k == "foveated_scale") o.scale = std::min(2.0f, std::max(0.5f, (float)std::atof(v.c_str())));
  else if (k == "foveated_reset_on_move") o.resetOnMove = yes(v);
  else if (k == "foveated_faces") o.faces = yes(v);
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

/* ---- (0.4.7) the area of the passes after the first ----
   Rodolfo: «se ve muy clara el área que se aplica cuando se excede 1». With every pass on the first one's area, two or three
   passes put two or three edits inside it and none outside, over the same narrow fade (8 % of the axis at least): the
   area's edge was two to three times as marked as with one pass, in strength and in tone (MEASURED, docs/DESIGN.md 19).
   A later pass keeps the same centre and the same full zone (density 1 where the first pass has it), and from there its
   grid's density falls off over half of the rest of the axis to `ratio` and its edit fades by the same quintic step all the
   way to the picture's farther edge: its grid is the whole picture, and the fade it adds to the first pass's is spread over
   the whole half of the screen, so it has no edge of its own anywhere inside the picture. Its size is that of the zones
   centred (the density falls away from the centre: centred is the largest), so the area's moves never build a new graph */
inline Axis wideAxis(const Axis &ax) {
  Axis w = ax;
  if (ax.a >= 0.5f) return w;
  w.t = std::max(ax.t, 0.5f * (0.5f - ax.a));
  w.b = std::max(std::max(ax.c, 1.0f - ax.c), w.a + w.t);
  return w;
}
inline Zone wideZone(const Zone &z, float ratio) {
  Zone w = z;
  if (!z.on) return w;
  w.x = wideAxis(z.x), w.y = wideAxis(z.y), w.ratio = ratio;
  return w;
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

/* ---- where the picture moves (shaders/fov_saliency.comp): 32x18 cells, each its mean motion in parts of the picture ---- */
constexpr int kCellsX = 32, kCellsY = 18;
struct Cell {
  float x, y, n, unused;
};
/* the point things move to against the camera's own motion (the cells' median), and how sure: 0 nothing moves on its own,
   1 plenty does. `cells` may be a frame or two old and half written: it is only a hint */
inline double movingPoint(const Cell *cells, double out[2]) {
  float xs[kCellsX * kCellsY], ys[kCellsX * kCellsY];
  int n = 0;
  for (int i = 0; i < kCellsX * kCellsY; i++)
    if (cells[i].n > 0.0f && std::isfinite(cells[i].x) && std::isfinite(cells[i].y)) xs[n] = cells[i].x, ys[n] = cells[i].y, n++;
  if (n < kCellsX * kCellsY / 4) return 0.0;
  std::nth_element(xs, xs + n / 2, xs + n), std::nth_element(ys, ys + n / 2, ys + n);
  const double mx = xs[n / 2], my = ys[n / 2];
  double sum = 0.0, sx = 0.0, sy = 0.0;
  for (int j = 0; j < kCellsY; j++)
    for (int i = 0; i < kCellsX; i++) {
      const Cell &c = cells[j * kCellsX + i];
      if (!(c.n > 0.0f) || !std::isfinite(c.x) || !std::isfinite(c.y)) continue;
      /* what moves on its own, past a floor of about a pixel and a half a frame at 4K (the noise of the vectors) */
      const double w = std::max(0.0, std::hypot((double)c.x - mx, (double)c.y - my) - 0.0004);
      sum += w, sx += w * (i + 0.5) / kCellsX, sy += w * (j + 0.5) / kCellsY;
    }
  if (sum <= 0.0) return 0.0;
  out[0] = sx / sum, out[1] = sy / sum;
  /* sure when the moving part adds up to ten cells (a sixtieth of the picture) moving 1 % of it a frame */
  return std::min(1.0, sum / 0.1);
}

/* ---- the centre, steered ---- */
class Steer {
 public:
  /* this frame's zones for a picture of this shape. Never null: without a head or motion, the middle. `cells`: where the
     picture moves (null: not known) */
  Zone update(const Options &o, uint32_t width, uint32_t height, const Cell *cells = nullptr) {
    const double t = clockNow();
    const double dt = last_ > 0.0 ? std::min(0.1, std::max(0.0, t - last_)) : 0.0;
    last_ = t;
    const double aspect = height ? (double)width / (double)height : 16.0 / 9.0;
    Head h;
    const bool have = o.follow == kHead && reader_.read(h);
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
    /* (0.5.10) no head (the headshare not written, as in a gamescope session, or the tracker lost the face): the distance
       stays where it was. Falling back to 60 cm built a new graph two seconds after each loss and another when the head came
       back, each a moment with the uniform graph. Only SpatialHub's headshare is read here: the plugin never opens a camera
       and never starts a tracker of its own, so the viewer's parallax keeps the camera whatever the foveation does */
    const double measured = o.distanceCm > 0.0f ? o.distanceCm : have ? h.distanceCm : bucket_ > 0.0 ? bucket_ : 60.0;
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
    } else if (o.follow == kHead && t - (lostAt_ < 0.0 ? (lostAt_ = t) : lostAt_) < 1.0) {
      tx = cx_, ty = cy_;   /* a head that was there a moment ago: held where it was for a second (a blink of the tracker) */
      kind = 0;
    } else {
      /* no head (none asked for, or lost for a second): where the picture moves, smoothed over half a second, and the middle
         when nothing moves on its own */
      kind = 0;
      double at[2] = {0.5, 0.5};
      const double sure = o.follow != kMiddle && cells ? movingPoint(cells, at) : 0.0;
      const double k = 1.0 - std::exp(-dt / 0.5);
      mx_ += (0.5 + (at[0] - 0.5) * sure - mx_) * k, my_ += (0.5 + (at[1] - 0.5) * sure - my_) * k;
      tx = mx_, ty = my_;
      if (sure > 0.0) kind = 3;
    }
    tx = std::min(1.0, std::max(0.0, tx)), ty = std::min(1.0, std::max(0.0, ty));
    target[0] = tx, target[1] = ty;
    const Zone probe = zoneAt(o, 0.5, 0.5, bucket_, panel);
    /* (0.5.10) Rodolfo: «que el área siga de forma natural y suave, sin saltos». Before, the centre stood still until the
       head pointed a third of the full zone away and then glided over 0.12 s: a step at a time. Now it follows all the
       time on a critically damped spring (time constant kFollow): it starts and stops without a kink and never
       overshoots. SpatialHub 3.0.22 filters the head's point before writing it (its headlook.h: One Euro), so the jitter
       is gone before it gets here; from an older writer the spring smooths it. The history is carried through every move
       (17.3), so a moving centre costs nothing. `moves` still counts each clear turn: the target a third of the full zone
       away from where the last one ended */
    const double ox = (tx - restX_) / probe.x.a, oy = (ty - restY_) / probe.y.a;
    if (std::sqrt(ox * ox + oy * oy) > 0.33) moves++, restX_ = tx, restY_ = ty;
    if (dt > 0.0) {
      const double w = 1.0 / kFollow, e = std::exp(-w * dt);
      for (int axis = 0; axis < 2; axis++) {
        double &x = axis ? cy_ : cx_, &v = axis ? vy_ : vx_;
        const double goal = axis ? ty : tx, d = x - goal;
        /* the exact step of x'' = -w²(x - goal) - 2w x' over dt */
        const double c = v + w * d;
        x = goal + (d + c * dt) * e;
        v = (c - w * (d + c * dt)) * e;
      }
    }
    Zone z = zoneAt(o, cx_, cy_, bucket_, panel);
    centred = probe;
    return z;
  }
  // Settings can change before the next frame supplies a steering sample.
  const char *sourceName(Follow follow) const {
    if (follow == kDepth) return "none";
    if (follow == kHead && kind == 1) return "position";
    if (follow == kHead && kind == 2) return "direction";
    if (follow != kMiddle && kind == 3) return "motion";
    return "middle";
  }
  int kind = 0;            /* where this frame's centre came from: 0 the middle · 1 the head's place · 2 its direction · 3 motion */
  long moves = 0;          /* glides started: each a clear turn of the head */
  long distanceSteps = 0;  /* new distance steps: each a new grid */
  Zone centred;            /* the same zones in the middle: what the grid's size is made from */
  double target[2] = {0.5, 0.5};   /* (0.4.1) where the area is going: what it follows, in parts of the picture */

 private:
  HeadReader reader_;
  double mx_ = 0.5, my_ = 0.5;
  double cx_ = 0.5, cy_ = 0.5, last_ = -1.0, lostAt_ = -1.0, bucket_ = 0.0, awaySince_ = -1.0;
  double vx_ = 0.0, vy_ = 0.0, restX_ = 0.5, restY_ = 0.5;
  static constexpr double kFollow = 0.06;   /* the spring's time constant: 80 % of a step in 0.18 s */
};

/* the shaders' foveation parameters (nr_frame.glsl), after the rest of Params: this frame's warp and the previous one's */
struct Params {
  uint32_t on = 0;
  float ratio = 0.5f;
  uint32_t overlay = 0;
  uint32_t prevOn = 0;
  float now[8] = {0, 0, 0, 0, 0, 0, 0, 0};    /* cx, cy, ax, ay, tx, ty, bx, by */
  float prev[8] = {0, 0, 0, 0, 0, 0, 0, 0};
  /* (0.4.1) the faces' tiles (see «faces» below); faceSlots 0: none, the whole field is the warp's grid */
  uint32_t faceSlots = 0;
  uint32_t faceMainWidth = 0;   /* the warp's grid: the field's first columns */
  uint32_t faceTileX = 0;       /* where the tiles' column starts (a mirrored gutter between) */
  uint32_t faceTileWidth = 0, faceTileHeight = 0;
  float faceGutter = 0.0f;      /* each tile's edge that is context only, a part of its width/height on each side */
  struct Slot {
    float rect[4] = {0, 0, 0, 0};   /* the part of the picture the tile holds: centre and half size, in parts of the picture */
    float box[4] = {0, 0, 0, 0};    /* the face's full-detail box, the same */
    float alpha = 0.0f;             /* how much of it shows: fades in and out */
    float prevOn = 0.0f;            /* 1: the tile's history was written by the same face, with `prev` */
    float prev[4] = {0, 0, 0, 0};
  } slot[3];
};
inline void pack(const Zone &z, float out[8]) {
  out[0] = z.x.c, out[1] = z.y.c, out[2] = z.x.a, out[3] = z.y.a, out[4] = z.x.t, out[5] = z.y.t, out[6] = z.x.b, out[7] = z.y.b;
}

/* ---- (0.4.1) faces: «Caras con detalle» ----
   Rodolfo: whenever a face is seen, a full-detail box on it, besides the area, with a soft edge, followed smoothly, faded out
   when it is gone, at most three, with a camera or without.

   WHO SEES THEM. Not this plugin: a game's container has no OpenCV, and the network's own skin mask is internal to it.
   SpatialHub's viewer has the captured frame already (its small copy, the one its depth and its bar detectors use): it runs
   YuNet on it a few times a second and writes the boxes to /spatialhub-faces-UID (SpatialHub's src/faceshare.h), a file of
   its own beside the headshare (another writer: the headshare's is the camera's owner). Read here without SpatialHub's code.

   HOW THEY GET DETAIL: tiles in the same run. MEASURED (viewer_test, RTX 5080): the network costs at least 2.6 ms a run,
   whatever its size (128² 2.60, 256² 2.60, 512² 2.76, 768² 2.94 ms; 1114x980 4.44, 1920x1080 6.62): a second run per face
   would cost more than the area's saving. So the field the network runs on is the warp's grid plus one column of three
   tiles on its right, each a crop of the picture around a face at the pass's own density (density 1), with a mirrored gutter
   between the grid and the column. The tiles' outer edge is context only (`faceGutter`), and the face's edit fades from its
   box to that edge by a quintic step, the same as the area's. Each tile has its own history: a grid pixel there goes to the
   picture by this frame's crop, back along the motion, and onto the previous frame's crop of the same face; a new face in a
   tile starts with none. The warp is never touched by the faces, so the area's history is as it was (docs/DESIGN.md 18).
   The column is there while the option is on, faces or not: one size, one graph, no new graph when a face comes. */
namespace faceshare {
constexpr uint32_t kMagic = 0x53484631;   /* "SHF1" */
constexpr int kMax = 8;
struct Face {
  float x, y, w, h;   /* the face's box in parts of the frame: its top left corner and its size, y down */
  float score;
  uint32_t id;        /* the same face from one detection to the next */
};
struct Shared {
  uint32_t magic;
  uint32_t seq;       /* odd while it is being written */
  int32_t pid;
  uint32_t count;
  double at;          /* when the frame was analysed (CLOCK_MONOTONIC) */
  uint32_t content;   /* 0 desktop · 1 video · 2 game */
  uint32_t width, height;
  uint32_t serial;    /* detections so far */
  char app[32];       /* the game's id when it is a game; empty when not known */
  Face faces[kMax];
};
static_assert(sizeof(Shared) == 264, "faceshare: the file's layout is SpatialHub's");
}  // namespace faceshare

struct Faces {
  double at = 0.0;
  uint32_t serial = 0, content = 0;
  std::string app;
  int count = 0;
  faceshare::Face face[faceshare::kMax];
};

class FaceReader {
 public:
  ~FaceReader() {
    if (map_) munmap(map_, sizeof(faceshare::Shared));
  }
  /* the last detections younger than a second */
  bool read(Faces &out, int32_t writer = 0) {
    const double t = clockNow();
    if (!map_ && t - lookedAt_ > 1.0) open(t);
    if (!map_) return false;
    faceshare::Shared copy{};
    bool whole = false;
    for (int k = 0; k < 4 && !whole; k++) {
      const uint32_t a = __atomic_load_n(&map_->seq, __ATOMIC_ACQUIRE);
      if (a & 1u) continue;
      std::memcpy(&copy, (const void *)map_, sizeof copy);
      __atomic_thread_fence(__ATOMIC_ACQUIRE);
      whole = __atomic_load_n(&map_->seq, __ATOMIC_RELAXED) == a;
    }
    if (!whole || copy.magic != faceshare::kMagic || (writer && copy.pid != writer) || t - copy.at > 1.0 || copy.at > t + 1.0) {
      if (t - lookedAt_ > 5.0) munmap(map_, sizeof(faceshare::Shared)), map_ = nullptr;
      return false;
    }
    out.at = copy.at, out.serial = copy.serial, out.content = copy.content;
    copy.app[sizeof copy.app - 1] = 0;
    out.app = copy.app;
    out.count = (int)std::min<uint32_t>(copy.count, faceshare::kMax);
    for (int i = 0; i < out.count; i++) out.face[i] = copy.faces[i];
    return true;
  }

 private:
  void open(double t) {
    lookedAt_ = t;
    std::string name = "/spatialhub-faces-" + std::to_string((unsigned)getuid());
    if (const char *e = std::getenv("SPATIALHUB_FACESHARE")) name = e;
    const int fd = shm_open(name.c_str(), O_RDONLY, 0);
    if (fd < 0) return;
    struct stat st{};
    if (fstat(fd, &st) != 0 || (size_t)st.st_size < sizeof(faceshare::Shared)) {
      close(fd);
      return;
    }
    void *p = mmap(nullptr, sizeof(faceshare::Shared), PROT_READ, MAP_SHARED, fd, 0);
    close(fd);
    map_ = p == MAP_FAILED ? nullptr : (faceshare::Shared *)p;
  }
  faceshare::Shared *map_ = nullptr;
  double lookedAt_ = -10.0;
};

constexpr int kFaceSlots = 3;

/* where the tiles go in the field, for a warp's grid of vw x vh and the uniform pass's uw x uh (the density 1) */
struct FaceLayout {
  uint32_t width = 0;   /* the whole field's width: grid, gutter, column */
  uint32_t mainWidth = 0, tileX = 0, tileWidth = 0, tileHeight = 0;
  double rectH[2] = {0, 0};   /* a tile's half size at density 1, in parts of the picture */
};
constexpr double kFaceGutter = 0.08;   /* a tile's context-only edge, a part of it on each side */
inline FaceLayout faceLayout(uint32_t vw, uint32_t vh, uint32_t uw, uint32_t uh) {
  FaceLayout l;
  /* a tile a fifth of the picture's shorter side wide (at density 1: 432 px of a 4K picture), a third of the grid high */
  l.tileHeight = std::max(16u, vh / 3);
  l.tileWidth = std::min(l.tileHeight, std::max(32u, (uint32_t)std::lround(0.2 * std::min(uw, uh))));
  const uint32_t gutter = std::max(8u, l.tileWidth / 12);
  l.mainWidth = vw, l.tileX = vw + gutter, l.width = l.tileX + l.tileWidth;
  l.rectH[0] = 0.5 * l.tileWidth / std::max(1u, uw), l.rectH[1] = 0.5 * l.tileHeight / std::max(1u, uh);
  return l;
}

/* the faces followed: up to three, each in a tile of its own, smoothed and faded */
class FaceSteer {
 public:
  struct Slot {
    bool used = false;
    uint32_t id = 0;
    long generation = 0;          /* a new face in this tile: its history starts again */
    double box[4] = {0, 0, 0, 0}; /* centre, half size (parts of the picture), smoothed */
    double rect[4] = {0, 0, 0, 0};
    double alpha = 0.0;
    double seenAt = -10.0;
    double target[4] = {0, 0, 0, 0}, velocity[2] = {0, 0};
    double detectedAt = 0.0;
    bool covered = false;         /* inside the area's full zone: it has the detail already */
  } slot[kFaceSlots];
  int seen = 0;                   /* faces in the last detections */
  long tracked = 0;               /* faces that got a tile */
  bool fresh = false;             /* the detections are recent */

  /* `game`: the layer's module (only a game's detections, and only this game's when both say which) */
  void update(bool game, const std::string &app, const Zone &mainZone, const FaceLayout &layout) {
    const double t = clockNow();
    const double dt = last_ > 0.0 ? std::min(0.1, std::max(0.0, t - last_)) : 0.0;
    last_ = t;
    Faces f;
    fresh = reader_.read(f) && (!game || (f.content == 2 && (f.app.empty() || app.empty() || f.app == app)));
    if (!fresh) f.count = 0;
    seen = f.count;
    if (fresh && f.serial != serial_) {
      serial_ = f.serial;
      take(f, t);
    }
    for (Slot &s : slot) {
      if (!s.used) continue;
      /* the target, carried along its own velocity for the detection's age (at most a fifth of a second) */
      const double age = std::min(0.2, std::max(0.0, t - s.detectedAt));
      const double tx = s.target[0] + s.velocity[0] * age, ty = s.target[1] + s.velocity[1] * age;
      const double kp = 1.0 - std::exp(-dt / 0.08), ks = 1.0 - std::exp(-dt / 0.25);
      s.box[0] += (tx - s.box[0]) * kp, s.box[1] += (ty - s.box[1]) * kp;
      s.box[2] += (s.target[2] - s.box[2]) * ks, s.box[3] += (s.target[3] - s.box[3]) * ks;
      /* covered by the area's full zone: nothing to add there */
      s.covered = mainZone.on && std::fabs(s.box[0] - mainZone.x.c) + s.box[2] <= mainZone.x.a && std::fabs(s.box[1] - mainZone.y.c) + s.box[3] <= mainZone.y.a;
      const bool gone = t - s.seenAt > 0.35;
      const double want = gone || s.covered ? 0.0 : 1.0;
      /* in over a quarter of a second, out over half of one */
      s.alpha = want > s.alpha ? std::min(want, s.alpha + dt / 0.25) : std::max(want, s.alpha - dt / 0.5);
      if (gone && s.alpha <= 0.0) s.used = false;
      /* the tile: the box, a fade as wide as half of it, and the context edge; at density 1 when it fits, else lower */
      const double need = 1.5 / (1.0 - 2.0 * kFaceGutter);
      const double k = std::max(1.0, std::max(s.box[2] * need / layout.rectH[0], s.box[3] * need / layout.rectH[1]));
      s.rect[2] = layout.rectH[0] * k, s.rect[3] = layout.rectH[1] * k;
      for (int a = 0; a < 2; a++) {
        const double h = s.rect[2 + a];
        s.rect[a] = h >= 0.5 ? 0.5 : std::min(1.0 - h, std::max(h, s.box[a]));
      }
    }
  }

 private:
  void take(const Faces &f, double t) {
    bool claimed[faceshare::kMax] = {};
    /* the same face keeps its tile */
    for (Slot &s : slot) {
      if (!s.used) continue;
      for (int i = 0; i < f.count; i++)
        if (!claimed[i] && f.face[i].id == s.id) {
          claimed[i] = true, aim(s, f.face[i], f.at);
          break;
        }
    }
    /* the rest by size and score, into free tiles */
    int order[faceshare::kMax];
    for (int i = 0; i < f.count; i++) order[i] = i;
    std::sort(order, order + f.count, [&](int a, int b) {
      return f.face[a].w * f.face[a].h * f.face[a].score > f.face[b].w * f.face[b].h * f.face[b].score;
    });
    for (int o = 0; o < f.count; o++) {
      const int i = order[o];
      if (claimed[i]) continue;
      for (Slot &s : slot)
        if (!s.used) {
          s = Slot{};
          s.used = true, s.id = f.face[i].id, s.generation = ++generations_, tracked++;
          aim(s, f.face[i], f.at);
          for (int a = 0; a < 4; a++) s.box[a] = s.target[a];
          s.velocity[0] = s.velocity[1] = 0.0;
          claimed[i] = true;
          break;
        }
    }
    (void)t;
  }
  static void aim(Slot &s, const faceshare::Face &face, double at) {
    /* the box a little larger than the detector's: the hair, the chin and the ears */
    const double cx = face.x + 0.5 * face.w, cy = face.y + 0.5 * face.h;
    if (s.detectedAt > 0.0 && at > s.detectedAt + 1e-3) {
      const double dt = at - s.detectedAt;
      const double vx = (cx - s.target[0]) / dt, vy = (cy - s.target[1]) / dt;
      /* a jump (another face took the id, a cut) is no velocity */
      const bool jump = std::fabs(cx - s.target[0]) > 2.0 * s.target[2] || std::fabs(cy - s.target[1]) > 2.0 * s.target[3];
      s.velocity[0] = jump ? 0.0 : 0.5 * s.velocity[0] + 0.5 * vx, s.velocity[1] = jump ? 0.0 : 0.5 * s.velocity[1] + 0.5 * vy;
    }
    s.target[0] = cx, s.target[1] = cy, s.target[2] = 0.5 * face.w * 1.3, s.target[3] = 0.5 * face.h * 1.3;
    s.detectedAt = at, s.seenAt = clockNow();
  }
  FaceReader reader_;
  uint32_t serial_ = 0;
  long generations_ = 0;
  double last_ = -1.0;
};

/* what a pass's history was written with, per tile */
struct FaceHistory {
  bool on = false;
  long generation[kFaceSlots] = {0, 0, 0};
  float rect[kFaceSlots][4] = {};
};

/* the tiles' parameters for one pass, and what to remember for the next frame's history */
inline void packFaces(const FaceSteer &steer, const FaceLayout &l, const FaceHistory &before, Params &out, FaceHistory &after) {
  out.faceSlots = kFaceSlots, out.faceMainWidth = l.mainWidth, out.faceTileX = l.tileX;
  out.faceTileWidth = l.tileWidth, out.faceTileHeight = l.tileHeight, out.faceGutter = (float)kFaceGutter;
  after = FaceHistory{};
  after.on = true;
  for (int k = 0; k < kFaceSlots; k++) {
    const FaceSteer::Slot &s = steer.slot[k];
    Params::Slot &o = out.slot[k];
    if (!s.used) {
      /* an idle tile: the middle of the picture, never shown */
      o = Params::Slot{};
      o.rect[0] = 0.5f, o.rect[1] = 0.5f, o.rect[2] = (float)l.rectH[0], o.rect[3] = (float)l.rectH[1];
      after.generation[k] = 0;
    } else {
      for (int a = 0; a < 4; a++) o.rect[a] = (float)s.rect[a], o.box[a] = (float)s.box[a];
      o.alpha = (float)s.alpha;
      after.generation[k] = s.generation;
    }
    for (int a = 0; a < 4; a++) after.rect[k][a] = o.rect[a];
    o.prevOn = before.on && s.used && before.generation[k] == s.generation ? 1.0f : 0.0f;
    for (int a = 0; a < 4; a++) o.prev[a] = before.rect[k][a];
  }
}

/* (0.4.1) the faces, for SpatialHub's menu and the measurements; and the zones as they are now, for SpatialHub's debug view
   (centre and half size in parts of the picture: the full area, where the fade ends, each face's box and how much it shows,
   and the point the area follows) */
inline void writeFaces(FILE *out, bool option, bool active, const FaceSteer &f, const Zone *zone = nullptr, const Steer *steer = nullptr) {
  int shown = 0;
  for (const FaceSteer::Slot &s : f.slot) shown += s.used && s.alpha > 0.0 ? 1 : 0;
  fprintf(out, "foveated_faces = %s\nfaces_seen = %d\nfaces_shown = %d\nfaces_tracked = %ld\nfaces_source = %s\n", !option ? "off" : active ? "on" : "waiting",
          f.seen, shown, f.tracked, f.fresh ? "spatialhub" : "none");
  if (!zone || !zone->on) return;
  fprintf(out, "foveated_full = %.4f %.4f %.4f %.4f\nfoveated_outer = %.4f %.4f %.4f %.4f\n", zone->x.c, zone->y.c, zone->x.a, zone->y.a, zone->x.c, zone->y.c,
          zone->x.b, zone->y.b);
  if (steer) fprintf(out, "foveated_point = %.4f %.4f\n", steer->target[0], steer->target[1]);
  if (!active) return;
  for (int k = 0; k < kFaceSlots; k++) {
    const FaceSteer::Slot &s = f.slot[k];
    if (s.used && s.alpha > 0.0) fprintf(out, "face_box%d = %.4f %.4f %.4f %.4f %.3f\n", k, s.box[0], s.box[1], s.box[2], s.box[3], s.alpha);
  }
}

}  // namespace fovea
