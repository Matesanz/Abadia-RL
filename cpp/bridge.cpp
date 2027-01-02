// Bridge between Python and the VIGASOCO engine, within the same process.
//
// The engine has its own infinite loop (Juego::run). We run it in a coroutine
// that yields every time the game is about to read the keyboard, so a frame
// costs two context switches and no copies or requests.
//
// The engine uses singletons: there can only be one game per process.
// Names from the engine itself (elJuego, laLogica, momentoDia...) stay in Spanish.

#include <nanobind/nanobind.h>
#include <nanobind/ndarray.h>
#include <nanobind/stl/string.h>
#include <nanobind/stl/vector.h>

#include <ucontext.h>

#include <chrono>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <initializer_list>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

#include "FileLoader.h"
#include "IAudioPlugin.h"
#include "ICriticalSection.h"
#include "IDrawPlugin.h"
#include "IInputPlugin.h"
#include "IPalette.h"
#include "IThread.h"
#include "ITimer.h"
#include "InputHandler.h"
#include "Vigasoco.h"
#include "abadia/Abad.h"
#include "abadia/Juego.h"
#include "abadia/Logica.h"
#include "abadia/MotorGrafico.h"
#include "abadia/Objeto.h"
#include "abadia/Personaje.h"
#include "abadia/RejillaPantalla.h"
#include "abadia/Serializar.h"
#include "abadia/Sprite.h"
#include "systems/cpc6128.h"

namespace nb = nanobind;
using namespace Abadia;

// Globals the engine expects from the original executable.
bool gb_test = false;
std::string g_test;
bool drawPixels = false;

namespace {

constexpr int kCharacters = 8;
constexpr int kObjects = Juego::numObjetos;
constexpr int kGrid = 24;
constexpr int kWidth = 320, kHeight = 200;

ucontext_t ctxGame, ctxPython;
alignas(16) char stack[8 << 20];
bool gameEnded = false;
bool keys[END_OF_INPUTS];

void yieldToPython() { swapcontext(&ctxGame, &ctxPython); }

struct Input final : IInputPlugin {
  bool init() override { return true; }
  void end() override {}
  void acquire() override { yieldToPython(); }
  void unAcquire() override {}
  void process(int *inputs) override {
    for (int i = 0; i < END_OF_INPUTS; i++)
      if (keys[i] && inputs[i] >= 0) inputs[i]++;
  }
  const std::string *getProperties(int *n) const override { *n = 0; return nullptr; }
  const unsigned int *getPropertiesType() const override { return nullptr; }
  void setStringProperty(std::string, std::string) override {}
  void setProperty(std::string, int) override {}
  void setProperty(std::string, int, int) override {}
  std::string getStringProperty(std::string) const override { return ""; }
  int getProperty(std::string) const override { return -1; }
  int getProperty(std::string, int) const override { return -1; }
};

struct Audio final : IAudioPlugin {
  bool init() override { return true; }
  void end() override {}
  bool isInitialized() const override { return true; }
  void Play(int, bool) override {}
  void Pause(int) override {}
  void Stop(int) override {}
  bool LoadWAV(const char *) override { return true; }
  bool LoadWAV(const UINT8 *, const UINT32) override { return true; }
  void acquire() override {}
  void unAcquire() override {}
  void process(int *) override {}
  const std::string *getProperties(int *n) const override { *n = 0; return nullptr; }
  const unsigned int *getPropertiesType() const override { return nullptr; }
  void setProperty(std::string, int) override {}
  void setProperty(std::string, int, int) override {}
  int getProperty(std::string) const override { return 0; }
  int getProperty(std::string, int) const override { return 0; }
};

// The image is read straight from video memory; this draws nothing.
struct Video final : IDrawPlugin {
  bool init(const VideoInfo *, IPalette *) override { return true; }
  void end() override {}
  bool isInitialized() const override { return true; }
  bool isFullScreen() const override { return false; }
  int createBitmap(int, int) override { return 0; }
  void destroyBitmap(int) override {}
  void setActiveBitmap(int) override {}
  void compose(int, int, int) override {}
  void getDimensions(int &w, int &h) const override { w = kWidth; h = kHeight; }
  const Rect *getClipArea() const override { return nullptr; }
  void setClipArea(int, int, int, int) override {}
  void setNoClip() override {}
  void render(bool) override {}
  void setPixel(int, int, int) override {}
  void drawLine(int, int, int, int, int) override {}
  void drawRect(Rect *, int) override {}
  void drawRect(int, int, int, int, int) override {}
  void drawCircle(int, int, int, int) override {}
  void drawEllipse(int, int, int, int, int) override {}
  void fillRect(Rect *, int) override {}
  void fillRect(int, int, int, int, int) override {}
  void fillCircle(int, int, int, int) override {}
  void fillEllipse(int, int, int, int, int) override {}
  void drawGfx(GfxElement *, int, int, int, int, int) override {}
  void drawGfxClip(GfxElement *, int, int, int, int, int) override {}
  void drawGfxTrans(GfxElement *, int, int, int, int, int, int) override {}
  void drawGfxClipTrans(GfxElement *, int, int, int, int, int, int) override {}
  const std::string *getProperties(int *n) const override { *n = 0; return nullptr; }
  const unsigned int *getPropertiesType() const override { return nullptr; }
  void setProperty(std::string, int) override {}
  void setProperty(std::string, int, int) override {}
  int getProperty(std::string) const override { return -1; }
  int getProperty(std::string, int) const override { return -1; }
};

struct Palette256 final : IPalette {
  UINT8 rgb[256 * 3] = {};
  void init(int) override {}
  void end() override {}
  int getTotalColors() const override { return 256; }
  void setColor(int i, UINT8 r, UINT8 g, UINT8 b) override {
    if (i < 0 || i >= 256) return;
    rgb[i * 3] = r; rgb[i * 3 + 1] = g; rgb[i * 3 + 2] = b;
  }
  void getColor(int i, UINT8 &r, UINT8 &g, UINT8 &b) override {
    r = rgb[i * 3]; g = rgb[i * 3 + 1]; b = rgb[i * 3 + 2];
  }
  UINT8 *getRawPalette() override { return rgb; }
};

struct Clock final : ITimer {
  bool init() override { return true; }
  void end() override {}
  INT64 getTime() override {
    return std::chrono::duration_cast<std::chrono::microseconds>(
               std::chrono::steady_clock::now().time_since_epoch()).count();
  }
  INT64 getTicksPerSecond() override { return 1000000; }
  void sleep(UINT32 ms) override { std::this_thread::sleep_for(std::chrono::milliseconds(ms)); }
};

struct NoThread final : IThread {
  bool start() override { return true; }
  void end() override {}
  void pause() override {}
  void resume() override {}
};

struct NoLock final : ICriticalSection {
  void init() override {}
  void destroy() override {}
  void enter() override {}
  void leave() override {}
};

struct Engine final : Vigasoco {
  explicit Engine(std::string path) : path_(std::move(path)) {}
  ICriticalSection *createCriticalSection() override { return new NoLock; }
  std::string error() const { return _errorMsg; }

 protected:
  bool platformSpecificInit() override { return true; }
  void createPalette() override { _palette = new Palette256; }
  void addCustomLoaders(FileLoader *fl) override { fl->addPath(path_); }
  void createDrawPlugin() override { _drawPlugin = new Video; }
  void createAudioPlugin() override { _audioPlugin = new Audio; }
  void addCustomInputPlugins() override { _inputHandler->addInputPlugin(new Input); }
  void createTimer() override { _timer = new Clock; }
  void createAsyncThread() override { _asyncThread = new NoThread; }
  // The engine lives until the process ends, so there is nothing to destroy.
  void destroyAsyncThread() override {}
  void destroyTimer() override {}
  void removeCustomInputPlugins() override {}
  void destroyDrawPlugin() override {}
  void destroyAudioPlugin() override {}
  void removeCustomLoaders(FileLoader *) override {}
  void destroyPalette() override {}
  void platformSpecificEnd() override {}
  bool processEvents() override { return true; }

 private:
  std::string path_;
};

Engine *engine = nullptr;

void gameBody() {
  engine->mainLoop();
  gameEnded = true;
  yieldToPython();
}

void requireEngine() {
  if (!engine) throw std::runtime_error("the engine is not started");
}

void releaseKeys() { std::memset(keys, 0, sizeof keys); }

void frame() {
  if (gameEnded) throw std::runtime_error("the game loop has ended");
  swapcontext(&ctxPython, &ctxGame);
}

void press(std::initializer_list<int> list) {
  releaseKeys();
  for (int t : list) keys[t] = true;
}

void start(const std::string &path) {
  if (engine) return;
  auto *created = new Engine(path);
  if (!created->init("abadia")) {
    // Not deleted: the engine's singleton stays registered and does not allow a second attempt.
    throw std::runtime_error("could not start the engine: " + created->error());
  }
  engine = created;
  releaseKeys();
  getcontext(&ctxGame);
  ctxGame.uc_stack.ss_sp = stack;
  ctxGame.uc_stack.ss_size = sizeof stack;
  ctxGame.uc_link = nullptr;
  makecontext(&ctxGame, gameBody, 0);
  frame();
}

enum Action { NOOP, FORWARD, LEFT_, RIGHT_, ADSO, DROP, QR, YES, NO, NUM_ACTIONS };

// Runs an action for `frames` frames. Returns how many were played.
int step(int action, int frames) {
  requireEngine();
  if (action < 0 || action >= NUM_ACTIONS) throw std::out_of_range("unknown action");
  Logica *l = laLogica;
  const int orientation = l->guillermo->orientacion;
  int i = 0;
  for (; i < frames && !l->haFracasado; i++) {
    releaseKeys();
    switch (action) {
      case FORWARD: keys[P1_UP] = true; break;
      // One turn per action: the key is released as soon as the orientation changes.
      case LEFT_: keys[P1_LEFT] = l->guillermo->orientacion == orientation; break;
      case RIGHT_: keys[P1_RIGHT] = l->guillermo->orientacion == orientation; break;
      case ADSO: keys[P1_DOWN] = true; break;
      case DROP: keys[P1_BUTTON1] = i == 0; break;
      case QR: keys[KEYBOARD_Q] = keys[KEYBOARD_R] = true; break;
      case YES: keys[KEYBOARD_S] = true; break;
      case NO: keys[KEYBOARD_N] = true; break;
      default: break;
    }
    frame();
  }
  releaseKeys();
  return i;
}

void forgetPhrases() {
  while (!elJuego->frases.empty()) elJuego->frases.pop();
}

void reset(unsigned seed) {
  requireEngine();
  // If the final screen has been reached, space is needed to leave it.
  for (int i = 0; laLogica->haFracasado; i++) {
    if (i > 100000) throw std::runtime_error("the game does not leave the final screen");
    // The screen waits for the scoreboard phrase to end, and if someone keeps talking it never leaves. E resets anyway.
    press({i < 1000 || i % 2 ? P1_BUTTON1 : KEYBOARD_E});
    frame();
    releaseKeys();
    frame();
  }
  releaseKeys();
  frame();
  std::srand(seed);  // only decides the Roman numeral of the mirror
  forgetPhrases();
  press({KEYBOARD_E});
  frame();
  releaseKeys();
  frame();
}

// In the library nothing is visible unless Adso is on the screen with the lamp.
bool inDark() {
  const Personaje *adso = elJuego->personajes[1];
  return !elMotorGrafico->pantallaIluminada && !(adso->sprite->esVisible && (adso->objetos & LAMPARA));
}

int currentFloor() {
  return elMotorGrafico->obtenerPlanta(
      elMotorGrafico->obtenerAlturaBasePlanta(elMotorGrafico->personaje->altura));
}

nb::dict state() {
  requireEngine();
  Logica *l = laLogica;
  nb::dict d;
  d["day"] = l->dia;
  d["hour"] = l->momentoDia;
  d["obsequium"] = l->obsequium;
  d["bonus"] = l->bonus;
  d["expelled"] = l->abad->estado == 0x0b;  // the abbot is going after Guillermo to expel him
  d["failed"] = l->haFracasado;
  d["completed"] = l->investigacionCompleta;
  d["screen"] = elJuego->motor->numPantalla;
  d["floor"] = currentFloor();
  d["camera"] = l->numPersonajeCamara;  // 0: Guillermo; after standing still for a while it follows someone else
  d["roman_numeral"] = l->numeroRomano;
  d["in_dark"] = inDark();
  d["on_stairs"] = l->guillermo->enDesnivel;  // takes up 1 cell instead of 4
  // World coordinates of cell [0][0] of the grid and height of its floor.
  const RejillaPantalla *r = elMotorGrafico->rejilla;
  d["grid_x"] = r->minPosX;
  d["grid_y"] = r->minPosY;
  d["grid_height"] = r->minAltura;
  d["guillermo_on_floor"] = elMotorGrafico->obtenerAlturaBasePlanta(l->guillermo->altura) == r->minAltura;
  return d;
}

// One row per character: visible, x, y, height, orientation, objects.
void characters(nb::ndarray<int32_t, nb::shape<kCharacters, 6>, nb::c_contig, nb::device::cpu> a) {
  requireEngine();
  int32_t *p = a.data();
  for (int i = 0; i < kCharacters; i++) {
    Personaje *q = elJuego->personajes[i];
    *p++ = q->sprite->esVisible; *p++ = q->posX; *p++ = q->posY;
    *p++ = q->altura; *p++ = q->orientacion; *p++ = q->objetos;
  }
}

// One row per object: visible on the ground, x, y.
void objects(nb::ndarray<int32_t, nb::shape<kObjects, 3>, nb::c_contig, nb::device::cpu> a) {
  requireEngine();
  int32_t *p = a.data();
  for (int i = 0; i < kObjects; i++) {
    const Objeto *o = elJuego->objetos[i];
    *p++ = o->sprite->esVisible && !o->seHaCogido; *p++ = o->posX; *p++ = o->posY;
  }
}

void grid(nb::ndarray<uint8_t, nb::shape<kGrid, kGrid>, nb::c_contig, nb::device::cpu> a) {
  requireEngine();
  std::memcpy(a.data(), elMotorGrafico->rejilla->bufAlturas, kGrid * kGrid);
}

void image(nb::ndarray<uint8_t, nb::shape<kHeight, kWidth, 3>, nb::c_contig, nb::device::cpu> a) {
  requireEngine();
  const UINT8 *screen = elJuego->cpc6128->screenBuffer;  // 640x200, double pixels in x
  const UINT8 *rgb = engine->getPalette()->getRawPalette();
  uint8_t *p = a.data();
  for (int y = 0; y < kHeight; y++)
    for (int x = 0; x < kWidth; x++, p += 3) std::memcpy(p, rgb + screen[y * 640 + x * 2] * 3, 3);
}

// Numbers of the phrases said since the last call, in order.
std::vector<int> phrases() {
  requireEngine();
  std::vector<int> v;
  auto &phraseStack = elJuego->frases;
  while (!phraseStack.empty()) { v.insert(v.begin(), phraseStack.top()); phraseStack.pop(); }
  return v;
}

void save(const std::string &path) {
  requireEngine();
  std::ofstream f(path);
  f << laLogica;
  if (!f) throw std::runtime_error("could not save the game to " + path);
}

void load(const std::string &path) {
  requireEngine();
  if (!std::ifstream(path)) throw std::runtime_error("there is no saved game at " + path);
  if (laLogica->haFracasado) reset(0);
  static std::string target;
  target = path;
  Juego::savefile[0] = target.c_str();
  releaseKeys();
  frame();
  forgetPhrases();
  // C loads and S confirms. The button keeps a corrupt game from leaving the engine waiting.
  press({KEYBOARD_C, KEYBOARD_S, P1_BUTTON1});
  frame();
  releaseKeys();
  frame();
}

}  // namespace

NB_MODULE(_engine, m) {
  m.def("start", &start, nb::arg("path"));
  m.def("draw", [](bool on) { drawPixels = on; });
  m.def("step", &step, nb::arg("action"), nb::arg("frames"));
  m.def("reset", &reset, nb::arg("seed"));
  m.def("state", &state);
  m.def("characters", &characters);
  m.def("objects", &objects);
  m.def("grid", &grid);
  m.def("image", &image);
  m.def("phrases", &phrases);
  m.def("save", &save);
  m.def("load", &load);
  m.attr("NUM_ACTIONS") = int(NUM_ACTIONS);
}
