import warnings

import gymnasium as gym
import numpy as np
import pytest
from gymnasium.utils.env_checker import check_env

import abadia_rl  # noqa: F401
from abadia_rl import AbadiaEnv, Accion, ObservadorImagen, ObservadorVisible, datos
from abadia_rl import frases as texto
from abadia_rl.entorno import progreso

try:
    datos.comprueba()
except FileNotFoundError as e:
    pytest.skip(str(e), allow_module_level=True)


@pytest.fixture
def crea():
    abiertos = []

    def _crea(**kw):
        env = AbadiaEnv(**kw)
        abiertos.append(env)
        return env

    yield _crea
    for env in abiertos:
        env.close()


def juega(env, acciones):
    """Trayectoria comparable: posición, sala y recompensa de cada paso."""
    salida = []
    for a in acciones:
        obs, r, fin, _, info = env.step(a)
        salida.append((obs["estado"].tobytes(), obs["casillas"].tobytes(), r, info["x"], info["y"]))
        if fin:
            break
    return salida


def test_cumple_la_api_de_gymnasium(crea):
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        check_env(crea(), skip_render_check=True)


def test_registrado():
    env = gym.make("Abadia-v0")
    env.reset(seed=0)
    env.close()


def test_avanzar_y_girar(crea):
    env = crea(max_esperas_iniciales=0)
    _, i0 = env.reset(seed=0)
    *_, i1 = env.step(Accion.AVANZAR)
    assert (i1["x"], i1["y"]) == (i0["x"] + 1, i0["y"])
    for esperada in (1, 2, 3, 0):
        *_, i = env.step(Accion.IZQUIERDA)
        assert i["orientacion"] == esperada
    *_, i = env.step(Accion.DERECHA)
    assert i["orientacion"] == 3


@pytest.mark.parametrize("frames", [2, 4, 8])
def test_un_giro_por_accion(crea, frames):
    env = crea(frames_por_accion=frames, max_esperas_iniciales=0)
    env.reset(seed=0)
    *_, i = env.step(Accion.IZQUIERDA)
    assert i["orientacion"] == 1


def test_misma_semilla_misma_partida(crea):
    env = crea()
    acciones = np.random.default_rng(0).choice(9, 3000, p=[0.04, 0.6] + [0.36 / 7] * 7)
    env.reset(seed=3)
    primera = juega(env, acciones)
    env.reset(seed=99)  # otra partida en medio: el reinicio no debe dejar rastro
    juega(env, acciones[::-1])
    env.reset(seed=3)
    assert juega(env, acciones) == primera


def test_perder_termina_y_se_puede_reiniciar(crea):
    env = crea(max_esperas_iniciales=0)
    env.reset(seed=0)
    rng = np.random.default_rng(0)
    for _ in range(20_000):
        _, r, terminado, _, info = env.step(rng.choice([1, 1, 1, 2, 3]))
        if terminado:
            break
    assert terminado and info["fracasado"] and not info["completado"]
    assert r < 0
    _, info = env.reset()
    assert info["obsequium"] == 31 and not info["fracasado"]


def test_guardar_y_cargar(crea):
    env = crea(max_esperas_iniciales=0)
    env.reset(seed=0)
    for _ in range(5):
        env.step(Accion.AVANZAR)
    *_, antes = env.step(Accion.IZQUIERDA)
    partida = env.guarda()
    for _ in range(50):
        env.step(Accion.AVANZAR)
    _, despues = env.reset(options={"partida": partida})
    for k in ("x", "y", "orientacion", "obsequium", "dia", "momento", "objetos", "pantalla"):
        assert despues[k] == antes[k], k


# Posición de cada bloque del vector `estado`.
CAMARA, FRASES, NUMERO, PERSONAJES, OBJETOS = 35, slice(36, 93), slice(93, 96), slice(96, 145), slice(145, 169)
PRIMER_OBJETO = 8 + 7  # en la partida guardada van antes 8 personajes y 7 puertas
PERGAMINO = 3


def coloca(partida, entidad, x, y, altura):
    """Cambia de sitio un personaje u objeto en una partida guardada."""
    lineas = partida.split("\n")
    for campo, valor in (("posX", x), ("posY", y), ("altura", altura)):
        donde = [n for n, linea in enumerate(lineas) if linea.endswith(f"// {campo}")]
        lineas[donde[entidad]] = f"{valor}// {campo}"
    return "\n".join(lineas)


@pytest.mark.parametrize("ventana, lado", [(15, 15), (7, 7), (None, 24)])
def test_tamano_de_la_ventana(crea, ventana, lado):
    env = crea(observador=ObservadorVisible(ventana))
    obs, _ = env.reset(seed=0)
    assert obs["casillas"].shape == (2, lado, lado) and obs["estado"].shape == (169,)
    assert env.observation_space.contains(obs)


@pytest.mark.parametrize("ventana", [0, 14, -3])
def test_ventana_no_valida(ventana):
    with pytest.raises(ValueError, match="impar"):
        ObservadorVisible(ventana)


def test_la_ventana_dice_si_se_puede_avanzar(crea):
    """Las dos casillas de delante, giradas, deben coincidir con lo que hace el motor."""
    env = crea()
    obs, info = env.reset(seed=0)
    rng = np.random.default_rng(0)
    vistos = set()
    for _ in range(20_000):
        accion = rng.choice([Accion.AVANZAR, Accion.IZQUIERDA, Accion.DERECHA], p=[0.7, 0.15, 0.15])
        (a, b), ocupadas = obs["casillas"][:, 6, 6:8]
        antes, orientacion = (info["x"], info["y"]), info["orientacion"]
        comprobable = accion == Accion.AVANZAR and not info["en_desnivel"] and not ocupadas.any()
        obs, _, fin, _, info = env.step(accion)
        if comprobable and info["camara"] == 0:
            libre = a == b != 2
            avanza = (info["x"], info["y"]) != antes
            # Al revés no: un personaje puede ponerse delante durante la acción.
            assert libre or not avanza
            vistos.add((bool(libre), avanza, orientacion))
        if fin:
            obs, info = env.reset()
    assert vistos >= {(v, v, o) for v in (True, False) for o in range(4)}


def test_girar_no_cambia_lo_que_rodea_a_guillermo(crea):
    env = crea(max_esperas_iniciales=0)
    obs, _ = env.reset(seed=0)
    suelo = obs["casillas"][0]
    girado = env.step(Accion.IZQUIERDA)[0]["casillas"][0]
    # El cuerpo ocupa 4 casillas, así que el centro se desplaza una al girar.
    assert np.array_equal(np.rot90(suelo, -1)[:-1], girado[1:])


def test_ultima_frase(crea):
    env = crea(max_esperas_iniciales=0)
    obs, _ = env.reset(seed=0)
    assert obs["estado"][FRASES].argmax() == 56  # ninguna
    rng, ultima = np.random.default_rng(0), 56
    for _ in range(3_000):
        obs, _, fin, _, info = env.step(rng.choice([1, 1, 1, 2, 3]))
        ultima = info["frases"][-1] if info["frases"] else ultima
        assert obs["estado"][FRASES].sum() == 1 and obs["estado"][FRASES].argmax() == ultima
        if fin:
            break
    assert ultima != 56
    assert env.reset()[0]["estado"][FRASES].argmax() == 56


def test_significado_de_las_frases():
    t, l = len(texto.TIPOS), len(texto.LUGARES)
    tipos, lugares, objetos = np.split(texto.SIGNIFICADO, [t, t + l], axis=1)
    assert texto.SIGNIFICADO.shape == (57, t + l + len(texto.OBJETOS))
    assert (tipos[:56].sum(1) == 1).all() and not texto.SIGNIFICADO[56].any()
    assert lugares.sum(1).max() == 1 and objetos.sum(1).max() == 1


def test_frases_por_significado(crea):
    """Solo cambia el bloque de la frase; todo lo demás va igual, y en el mismo orden."""
    acciones = np.random.default_rng(0).choice([1, 1, 1, 2, 3], 1_500)

    def vectores(frases):
        env = crea(max_esperas_iniciales=0, observador=ObservadorVisible(frases=frases))
        obs, _ = env.reset(seed=0)
        lista, ultimas, ultima = [obs["estado"]], [56], 56
        for a in acciones:
            obs, _, fin, _, info = env.step(a)
            ultima = info["frases"][-1] if info["frases"] else ultima
            assert env.observation_space.contains(obs)
            lista.append(obs["estado"])
            ultimas.append(ultima)
            if fin:
                break
        env.close()
        return np.array(lista), ultimas

    (numero, ultimas), (significado, _) = vectores("numero"), vectores("significado")
    n = texto.SIGNIFICADO.shape[1]
    assert len(set(ultimas)) > 2
    assert np.array_equal(significado[:, 36 : 36 + n], texto.SIGNIFICADO[ultimas])
    assert np.array_equal(significado[:, :36], numero[:, :36])
    assert np.array_equal(significado[:, 36 + n :], numero[:, 93:])


def test_codificacion_desconocida():
    with pytest.raises(ValueError):
        ObservadorVisible(frases="texto")


def test_objetos_y_numero_del_pergamino(crea):
    env = crea(max_esperas_iniciales=0)
    _, i = env.reset(seed=0)
    # Guillermo mira hacia +x y lleva las gafas: el pergamino, tres casillas por delante.
    partida = coloca(env.guarda(), PRIMER_OBJETO + PERGAMINO, i["x"] + 3, i["y"], i["altura"])
    numeros = set()
    for semilla in range(12):
        obs, _ = env.reset(seed=semilla, options={"partida": partida})
        visto = obs["estado"][OBJETOS].reshape(8, 3)[PERGAMINO]
        assert visto == pytest.approx([1, 0, -3 / 40])  # delante es «arriba»
        assert not obs["estado"][NUMERO].any()
        for _ in range(5):
            obs, *_, info = env.step(Accion.AVANZAR)
        assert 0 in info["frases"] or obs["estado"][FRASES].argmax() == 0
        assert not obs["estado"][OBJETOS].reshape(8, 3)[PERGAMINO].any()
        assert obs["estado"][NUMERO].sum() == 1
        numeros.add((semilla, int(obs["estado"][NUMERO].argmax())))
    assert len({n for _, n in numeros}) > 1
    # La misma semilla da el mismo número.
    env.reset(seed=0, options={"partida": partida})
    for _ in range(5):
        obs, *_ = env.step(Accion.AVANZAR)
    assert (0, int(obs["estado"][NUMERO].argmax())) in numeros


def test_a_oscuras_no_se_ve_nada(crea):
    env = crea(max_esperas_iniciales=0)
    env.reset(seed=0)
    partida = coloca(env.guarda(), 0, 0x68, 0x58, 0x18)  # biblioteca, sin lámpara
    partida = coloca(partida, 1, 0x6B, 0x58, 0x18)
    obs, info = env.reset(options={"partida": partida})
    assert info["planta"] == 2 and info["a_oscuras"]
    assert (obs["casillas"][0] == 2).all() and not obs["casillas"][1].any()
    assert not obs["estado"][PERSONAJES].any() and not obs["estado"][OBJETOS].any()


def test_imagen(crea):
    env = crea(render_mode="rgb_array", observador=ObservadorImagen())
    obs, _ = env.reset(seed=0)
    assert env.observation_space.contains(obs)
    imagen = env.render()
    assert imagen.shape == (200, 320, 3) and imagen.std() > 10


def test_espacio_de_acciones_a_medida(crea):
    env = crea(acciones=(Accion.AVANZAR, Accion.IZQUIERDA), max_esperas_iniciales=0)
    assert env.action_space.n == 2
    env.reset(seed=0)
    *_, i = env.step(1)
    assert i["orientacion"] == 1


def test_una_partida_por_proceso(crea):
    crea()
    with pytest.raises(RuntimeError, match="Ya hay una partida"):
        AbadiaEnv()


def test_progreso():
    e = {"dia": 2, "momento": 3, "bonus": 0b101, "completado": False}
    assert progreso(e) == 7 + 3 + 8
