"""Acciones que entiende el motor y conjunto que ve el agente por defecto."""

from enum import IntEnum


class Accion(IntEnum):
    """Acciones del puente en C++ (mismo orden que `enum Accion` en cpp/puente.cpp)."""

    NADA = 0
    AVANZAR = 1
    IZQUIERDA = 2
    DERECHA = 3
    ADSO = 4  # mueve a Adso en la dirección en la que mira Guillermo
    DEJAR = 5  # deja un objeto; se cogen solos al pasar
    QR = 6  # Q+R a la vez: abre el espejo
    SI = 7
    NO = 8


# Provisional. Para probar otro espacio basta con pasar otra tupla a AbadiaEnv(acciones=...).
ACCIONES = tuple(Accion)
