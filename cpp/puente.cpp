// Puente entre Python y el motor VIGASOCO, dentro del mismo proceso.
//
// El motor tiene su propio bucle infinito (Juego::run). Lo ejecutamos en una
// corrutina que cede el control cada vez que el juego va a leer el teclado, así
// que un frame cuesta dos cambios de contexto y ninguna copia ni petición.
//
// El motor usa singletons: solo puede haber una partida por proceso.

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

// Globales que el motor espera del ejecutable original.
bool gb_test = false;
std::string g_test;
bool dibujaPixeles = false;

namespace {

constexpr int kPersonajes = 8;
constexpr int kObjetos = Juego::numObjetos;
constexpr int kRejilla = 24;
constexpr int kAncho = 320, kAlto = 200;

ucontext_t ctxJuego, ctxPython;
alignas(16) char pila[8 << 20];
bool juegoTerminado = false;
bool teclas[END_OF_INPUTS];

void cedeAPython() { swapcontext(&ctxJuego, &ctxPython); }

struct Entrada final : IInputPlugin {
  bool init() override { return true; }
  void end() override {}
  void acquire() override { cedeAPython(); }
  void unAcquire() override {}
  void process(int *entradas) override {
    for (int i = 0; i < END_OF_INPUTS; i++)
      if (teclas[i] && entradas[i] >= 0) entradas[i]++;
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

// La imagen se lee directamente de la memoria de vídeo; esto no pinta nada.
struct Video final : IDrawPlugin {
  bool init(const VideoInfo *, IPalette *) override { return true; }
  void end() override {}
  bool isInitialized() const override { return true; }
  bool isFullScreen() const override { return false; }
  int createBitmap(int, int) override { return 0; }
  void destroyBitmap(int) override {}
  void setActiveBitmap(int) override {}
  void compose(int, int, int) override {}
  void getDimensions(int &w, int &h) const override { w = kAncho; h = kAlto; }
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

struct Paleta256 final : IPalette {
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

struct Reloj final : ITimer {
  bool init() override { return true; }
  void end() override {}
  INT64 getTime() override {
    return std::chrono::duration_cast<std::chrono::microseconds>(
               std::chrono::steady_clock::now().time_since_epoch()).count();
  }
  INT64 getTicksPerSecond() override { return 1000000; }
  void sleep(UINT32 ms) override { std::this_thread::sleep_for(std::chrono::milliseconds(ms)); }
};

struct Hilo final : IThread {
  bool start() override { return true; }
  void end() override {}
  void pause() override {}
  void resume() override {}
};

struct Cerrojo final : ICriticalSection {
  void init() override {}
  void destroy() override {}
  void enter() override {}
  void leave() override {}
};

struct Motor final : Vigasoco {
  explicit Motor(std::string ruta) : ruta_(std::move(ruta)) {}
  ICriticalSection *createCriticalSection() override { return new Cerrojo; }
  std::string error() const { return _errorMsg; }

 protected:
  bool platformSpecificInit() override { return true; }
  void createPalette() override { _palette = new Paleta256; }
  void addCustomLoaders(FileLoader *fl) override { fl->addPath(ruta_); }
  void createDrawPlugin() override { _drawPlugin = new Video; }
  void createAudioPlugin() override { _audioPlugin = new Audio; }
  void addCustomInputPlugins() override { _inputHandler->addInputPlugin(new Entrada); }
  void createTimer() override { _timer = new Reloj; }
  void createAsyncThread() override { _asyncThread = new Hilo; }
  // El motor vive hasta que acaba el proceso, así que no hay nada que destruir.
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
  std::string ruta_;
};

Motor *motor = nullptr;

void cuerpoJuego() {
  motor->mainLoop();
  juegoTerminado = true;
  cedeAPython();
}

void exigeMotor() {
  if (!motor) throw std::runtime_error("el motor no está iniciado");
}

void suelta() { std::memset(teclas, 0, sizeof teclas); }

void frame() {
  if (juegoTerminado) throw std::runtime_error("el bucle del juego ha terminado");
  swapcontext(&ctxPython, &ctxJuego);
}

void pulsa(std::initializer_list<int> lista) {
  suelta();
  for (int t : lista) teclas[t] = true;
}

void iniciar(const std::string &ruta) {
  if (motor) return;
  auto *nuevo = new Motor(ruta);
  if (!nuevo->init("abadia")) {
    // No se borra: el singleton del motor queda registrado y no admite un segundo intento.
    throw std::runtime_error("no se pudo iniciar el motor: " + nuevo->error());
  }
  motor = nuevo;
  suelta();
  getcontext(&ctxJuego);
  ctxJuego.uc_stack.ss_sp = pila;
  ctxJuego.uc_stack.ss_size = sizeof pila;
  ctxJuego.uc_link = nullptr;
  makecontext(&ctxJuego, cuerpoJuego, 0);
  frame();
}

enum Accion { NADA, AVANZAR, IZQUIERDA_, DERECHA_, ADSO, DEJAR, QR, SI, NO, NUM_ACCIONES };

// Ejecuta una acción durante `frames` frames. Devuelve los que ha jugado.
int paso(int accion, int frames) {
  exigeMotor();
  if (accion < 0 || accion >= NUM_ACCIONES) throw std::out_of_range("acción desconocida");
  Logica *l = laLogica;
  const int orientacion = l->guillermo->orientacion;
  int i = 0;
  for (; i < frames && !l->haFracasado; i++) {
    suelta();
    switch (accion) {
      case AVANZAR: teclas[P1_UP] = true; break;
      // Un giro por acción: se suelta la tecla en cuanto cambia la orientación.
      case IZQUIERDA_: teclas[P1_LEFT] = l->guillermo->orientacion == orientacion; break;
      case DERECHA_: teclas[P1_RIGHT] = l->guillermo->orientacion == orientacion; break;
      case ADSO: teclas[P1_DOWN] = true; break;
      case DEJAR: teclas[P1_BUTTON1] = i == 0; break;
      case QR: teclas[KEYBOARD_Q] = teclas[KEYBOARD_R] = true; break;
      case SI: teclas[KEYBOARD_S] = true; break;
      case NO: teclas[KEYBOARD_N] = true; break;
      default: break;
    }
    frame();
  }
  suelta();
  return i;
}

void olvidaFrases() {
  while (!elJuego->frases.empty()) elJuego->frases.pop();
}

void reiniciar(unsigned semilla) {
  exigeMotor();
  // Si se ha llegado a la pantalla final, hay que salir de ella con espacio.
  for (int i = 0; laLogica->haFracasado; i++) {
    if (i > 100000) throw std::runtime_error("el juego no sale de la pantalla final");
    // La pantalla espera a que acabe la frase del marcador, y si alguien no deja de hablar no llega a salir. E reinicia igual.
    pulsa({i < 1000 || i % 2 ? P1_BUTTON1 : KEYBOARD_E});
    frame();
    suelta();
    frame();
  }
  suelta();
  frame();
  std::srand(semilla);  // solo decide el número romano del espejo
  olvidaFrases();
  pulsa({KEYBOARD_E});
  frame();
  suelta();
  frame();
}

// En la biblioteca no se ve nada si Adso no está en la pantalla con la lámpara.
bool aOscuras() {
  const Personaje *adso = elJuego->personajes[1];
  return !elMotorGrafico->pantallaIluminada && !(adso->sprite->esVisible && (adso->objetos & LAMPARA));
}

int planta() {
  return elMotorGrafico->obtenerPlanta(
      elMotorGrafico->obtenerAlturaBasePlanta(elMotorGrafico->personaje->altura));
}

nb::dict estado() {
  exigeMotor();
  Logica *l = laLogica;
  nb::dict d;
  d["dia"] = l->dia;
  d["momento"] = l->momentoDia;
  d["obsequium"] = l->obsequium;
  d["bonus"] = l->bonus;
  d["expulsado"] = l->abad->estado == 0x0b;  // el abad va a por Guillermo para echarlo
  d["fracasado"] = l->haFracasado;
  d["completado"] = l->investigacionCompleta;
  d["pantalla"] = elJuego->motor->numPantalla;
  d["planta"] = planta();
  d["camara"] = l->numPersonajeCamara;  // 0: Guillermo; tras un rato quieto sigue a otro
  d["numero_romano"] = l->numeroRomano;
  d["a_oscuras"] = aOscuras();
  d["en_desnivel"] = l->guillermo->enDesnivel;  // ocupa 1 casilla en vez de 4
  // Coordenadas de mundo de la casilla [0][0] de la rejilla y altura de su planta.
  const RejillaPantalla *r = elMotorGrafico->rejilla;
  d["rejilla_x"] = r->minPosX;
  d["rejilla_y"] = r->minPosY;
  d["rejilla_altura"] = r->minAltura;
  d["guillermo_en_planta"] = elMotorGrafico->obtenerAlturaBasePlanta(l->guillermo->altura) == r->minAltura;
  return d;
}

// Una fila por personaje: visible, x, y, altura, orientación, objetos.
void personajes(nb::ndarray<int32_t, nb::shape<kPersonajes, 6>, nb::c_contig, nb::device::cpu> a) {
  exigeMotor();
  int32_t *p = a.data();
  for (int i = 0; i < kPersonajes; i++) {
    Personaje *q = elJuego->personajes[i];
    *p++ = q->sprite->esVisible; *p++ = q->posX; *p++ = q->posY;
    *p++ = q->altura; *p++ = q->orientacion; *p++ = q->objetos;
  }
}

// Una fila por objeto: visible en el suelo, x, y.
void objetos(nb::ndarray<int32_t, nb::shape<kObjetos, 3>, nb::c_contig, nb::device::cpu> a) {
  exigeMotor();
  int32_t *p = a.data();
  for (int i = 0; i < kObjetos; i++) {
    const Objeto *o = elJuego->objetos[i];
    *p++ = o->sprite->esVisible && !o->seHaCogido; *p++ = o->posX; *p++ = o->posY;
  }
}

void rejilla(nb::ndarray<uint8_t, nb::shape<kRejilla, kRejilla>, nb::c_contig, nb::device::cpu> a) {
  exigeMotor();
  std::memcpy(a.data(), elMotorGrafico->rejilla->bufAlturas, kRejilla * kRejilla);
}

void imagen(nb::ndarray<uint8_t, nb::shape<kAlto, kAncho, 3>, nb::c_contig, nb::device::cpu> a) {
  exigeMotor();
  const UINT8 *pantalla = elJuego->cpc6128->screenBuffer;  // 640x200, píxeles dobles en x
  const UINT8 *rgb = motor->getPalette()->getRawPalette();
  uint8_t *p = a.data();
  for (int y = 0; y < kAlto; y++)
    for (int x = 0; x < kAncho; x++, p += 3) std::memcpy(p, rgb + pantalla[y * 640 + x * 2] * 3, 3);
}

// Números de las frases dichas desde la última llamada, en orden.
std::vector<int> frases() {
  exigeMotor();
  std::vector<int> v;
  auto &pilaFrases = elJuego->frases;
  while (!pilaFrases.empty()) { v.insert(v.begin(), pilaFrases.top()); pilaFrases.pop(); }
  return v;
}

void guardar(const std::string &ruta) {
  exigeMotor();
  std::ofstream f(ruta);
  f << laLogica;
  if (!f) throw std::runtime_error("no se pudo guardar la partida en " + ruta);
}

void cargar(const std::string &ruta) {
  exigeMotor();
  if (!std::ifstream(ruta)) throw std::runtime_error("no existe la partida " + ruta);
  if (laLogica->haFracasado) reiniciar(0);
  static std::string destino;
  destino = ruta;
  Juego::savefile[0] = destino.c_str();
  suelta();
  frame();
  olvidaFrases();
  // C carga y S confirma. El botón evita que una partida corrupta deje el motor esperando.
  pulsa({KEYBOARD_C, KEYBOARD_S, P1_BUTTON1});
  frame();
  suelta();
  frame();
}

}  // namespace

NB_MODULE(_motor, m) {
  m.def("iniciar", &iniciar, nb::arg("ruta"));
  m.def("dibujar", [](bool si) { dibujaPixeles = si; });
  m.def("paso", &paso, nb::arg("accion"), nb::arg("frames"));
  m.def("reiniciar", &reiniciar, nb::arg("semilla"));
  m.def("estado", &estado);
  m.def("personajes", &personajes);
  m.def("objetos", &objetos);
  m.def("rejilla", &rejilla);
  m.def("imagen", &imagen);
  m.def("frases", &frases);
  m.def("guardar", &guardar);
  m.def("cargar", &cargar);
  m.attr("NUM_ACCIONES") = int(NUM_ACCIONES);
}
