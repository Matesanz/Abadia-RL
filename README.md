# La Abadía del Crimen RL

Entorno de [Gymnasium](https://gymnasium.farama.org/) para jugar y entrenar agentes de aprendizaje por refuerzo en La Abadía del Crimen (Opera Soft, 1987).

El juego corre dentro del proceso de Python, sin emulador ni HTTP. Usa el motor [VigasocoSDL-AI](https://github.com/LaAbadIAdelCrimen/VigasocoSDL-AI), que se descarga y parchea al instalar.

## Instalar

Hace falta Linux, Python 3.10 o posterior, git y un compilador de C++17.

```bash
pip install ".[entrenar,dev]"
abadia-datos   # descarga los datos originales del juego a ~/.cache/abadia-rl
pytest
```

Con [uv](https://docs.astral.sh/uv/) basta con esto, que instala también lo necesario para entrenar, con PyTorch para GPU de NVIDIA:

```bash
uv sync
uv run abadia-datos
uv run pytest
```

Si ya tienes los datos, apunta `ABADIA_ROMS` a tu carpeta `roms` (con `abadia/abadia.dsk`, `abadia/GraficosVGA` y `abadia/GraficosCPC` dentro).

## Usar

```python
import gymnasium as gym
import abadia_rl

env = gym.make("Abadia-v0", render_mode="rgb_array")
obs, info = env.reset(seed=0)
obs, recompensa, terminado, cortado, info = env.step(abadia_rl.Accion.AVANZAR)
```

Solo cabe **una partida por proceso**, porque el motor usa variables globales. Para jugar varias a la vez usa `SubprocVecEnv` o `AsyncVectorEnv`.

```bash
python ejemplos/entrenar_ppo.py --pasos 1000000 --procesos 8 --memoria
python ejemplos/velocidad.py --procesos 4
```

## Entrenar en tu ordenador

Primero, mide cuántas partidas a la vez convienen y si la GPU ayuda. Al acabar escribe la orden más rápida para tu ordenador:

```bash
uv run ejemplos/medir_entrenamiento.py
```

Después entrena con los valores que te haya dado:

```bash
uv run ejemplos/entrenar_curiosidad.py --nombre prueba --partidas 32 --pasos 10000000
uv run ejemplos/evaluar.py modelos/prueba/final.zip
```

- Con Ctrl+C se para, y la misma orden con `--seguir` continúa desde ahí. También se guarda solo cada 500.000 pasos.
- En `modelos/prueba/` quedan los modelos y `registro.txt`, con una línea cada 200.000 pasos.
- `--partidas` cambia la velocidad, no cada cuánto aprende la red: siempre lo hace cada `--tanda` pasos (8.192) sumando todas las partidas.

Los resultados varían mucho según la semilla. Para entrenar varias redes a la vez y compararlas al acabar:

```bash
uv run ejemplos/varias_semillas.py --nombre prueba --semillas 1 2 3 4 5 6 --partidas 64
```

Para entrenar por generaciones, elige la mejor y saca de ella las siguientes copias. Cada una sigue por su lado y la original no se toca. `--pasos` es el total, contando los que ya llevaba:

```bash
uv run ejemplos/varias_semillas.py --nombre gen2 --desde modelos/prueba-s2 --semillas 1 2 3 4 5 6 --partidas 64 --pasos 20000000
```

Con `--foco 0 0.75` cada semilla se entrena dos veces: una imitando por igual todas sus partidas buenas y otra dedicando el 75 % de lo que imita a las que más lejos llegan. `--entropia 0.02 0.04` hace lo mismo con cuánto se empuja a la red a probar acciones distintas, y `--descubre 0 0.5` con cuánto imita lo que hicieron, tras su último avance, las partidas que más zonas nuevas pisaron.

Con `--arranque 2 3` la mitad de las partidas de entrenamiento empieza en la sexta del día 2, en alguna zona a la que ya haya llegado la propia red, más a menudo en las poco visitadas. Con `--arranque 2 3 2 5` se reparten entre la sexta y las vísperas. Con `--curriculo 0.5` también cuenta que desde esa zona a veces avance y a veces no, y con `--tramos 0.5` la mitad de lo que imita sale de las que avanzan, repartidas por zona de salida. La evaluación siempre es desde el principio.

Para seguir con una red más grande sin empezar de cero, primero se le enseña a copiar a la entrenada y luego se parte de ella con las mismas neuronas:

```bash
uv run ejemplos/copia_red.py --desde modelos/gen2-s1 --nombre gen2-s1-256 --neuronas 256 --arranque 2 3
uv run ejemplos/varias_semillas.py --nombre gen3 --desde modelos/gen2-s1-256 --neuronas 256 --dispositivo cuda --semillas 1 2 --partidas 32 --pasos 30000000
```

La copia también puede juntar en una sola red lo que hacen mejor varias (`--maestra` y `--relevo`, explicados en `copia_red.py --help`).

La red no tiene memoria y no sabe cuánto lleva el momento del día. Con `--reloj` lo ve; a una ya entrenada se le añade sin que cambie cómo juega:

```bash
uv run ejemplos/anade_reloj.py --desde modelos/gen3-s1 --nombre gen3-s1-reloj --neuronas 256
uv run ejemplos/varias_semillas.py --nombre gen4 --desde modelos/gen3-s1-reloj --neuronas 256 --reloj --semillas 1 2 --pasos 40000000
```

Para saber por qué una red pierde la misa de vísperas: `uv run ejemplos/por_que_misa.py modelos/gen2-s1/final.zip`.

Cada red con 64 partidas ocupa unos 2 GB de memoria. También se para con Ctrl+C y continúa con `--seguir`.

La recompensa es la general de `entrenar_curiosidad.py`: avanzar en la historia, conservar el obsequium y no perder, más la curiosidad por zonas nuevas y la imitación de sus propias partidas buenas.

`abadia_rl.paralelo.PartidasParalelas` sustituye a `SubprocVecEnv`: da exactamente los mismos datos, pero por memoria compartida.

## Ganar la partida imitando a una guía

Lo de arriba aprende solo, por refuerzo. En `imitacion/` está lo que ha conseguido terminar el juego, y es otra cosa: una guía programada a mano, que conoce el mapa y sabe qué toca en cada momento, le enseña a una red, que después juega sola y solo con lo que ve (`ObservadorVisible`, sin reloj).

```bash
uv run imitacion/maestro.py 20     # juega solo la guía
imitacion/rondas.sh 5              # entrena a la alumna, ronda a ronda
uv run imitacion/mide_alumna.py modelos/guia/5.pt --partidas 180
uv run imitacion/repite_ganadas.py modelos/ganadas/*.json
```

1. `maestro.py` es la guía. Busca los caminos con las reglas de andar del motor (`mapa.py`) y sobre los datos de `pistas/`: las alturas del suelo de la abadía y tres caminos sacados de partidas anteriores.
2. `recoge.py` apunta qué hace la guía en partidas enteras. Desde la segunda ronda la alumna juega a ratos y la guía la corrige desde donde la deja (DAgger, Ross et al. 2011).
3. `estudia.py` enseña a la red (`alumna.py`) a hacer lo mismo que la guía. Conviene una GPU.
4. `mide_alumna.py` juega partidas enteras desde el principio solo con la red, y guarda las que gana.

La guía sola gana 86 de 90 partidas. La mejor red gana 160 de 180 desde el principio, y 169 de otras 180 distintas. La mayoría de las que pierde son en el día 5.

Esa red no está en el repositorio (ocupa 63 MB). Salió de varias rondas seguidas mientras la guía se iba corrigiendo, así que `rondas.sh`, que empieza de cero con la guía ya terminada, no repite exactamente aquel entrenamiento.

Con `PROCESOS=6` delante de cualquiera de las órdenes juega 6 partidas a la vez; por defecto, los núcleos del ordenador menos dos. Cada ronda guarda en `modelos/guia/` en torno a 1 GB, y `estudia.py` carga en la GPU todas las que se le den: si no caben, con `fichero.npz:0.5` coge la mitad de las partidas.

## Acciones y observaciones

Se cambian sin tocar el entorno:

- **Acciones** (`acciones=`): por defecto, las 9 de `Accion`: nada, avanzar, girar a cada lado, mover a Adso, dejar objeto, Q+R, sí y no. Cada una dura 2 frames, lo que tarda Guillermo en avanzar una casilla. Un giro siempre es de 90°.
- **Observaciones** (`observador=`): por defecto, `ObservadorVisible`, explicado abajo. `ObservadorImagen` da la pantalla en grises. Para otra, escribe una clase con `espacio`, `necesita_imagen` y `observa()`.
- **Recompensas** (`recompensas=`): los pesos de `Recompensas`: progreso de la misión, obsequium, pantallas nuevas, acompañar al abad, escuchar su bienvenida, fracaso y final. Cuando el abad decide expulsar a Guillermo, el juego también avanza el momento del día; ese avance no se paga ni cuenta en `info["progreso"]`.

`ObservadorVisible` da solo lo que un jugador puede ver:

- `casillas`, dos datos por casilla: el suelo respecto a Guillermo (llano, sube o baja un escalón, o bloqueado) y quién la ocupa (nadie, Adso u otro personaje). Es una ventana de 15×15 centrada en Guillermo y girada para que siempre mire hacia arriba. Con `ObservadorVisible(ventana=21)` cambia de tamaño, y con `ventana=None` es la sala entera, de 24×24 y sin girar.
- `estado`, 169 números: Guillermo, los objetos que llevan él y Adso, día, momento, obsequium, planta, la última frase dicha, el número romano del pergamino una vez leído, y los personajes y objetos que están en la pantalla. El reparto exacto está en `observaciones.py`.

En la biblioteca, si Adso no está en la pantalla con la lámpara, no se ve ni la sala ni a nadie. Con la lámpara se da la sala entera, aunque en el juego solo se ilumina un círculo alrededor de Adso.

`info` trae más datos que la observación, útiles para medir pero no para jugar.

Con `env.unwrapped.guarda()` obtienes la partida como texto, y `env.reset(options={"partida": texto})` empieza desde ella.

## Cómo está hecho

- `cpp/puente.cpp`: ejecuta el bucle del juego en una corrutina que cede el control en cada frame.
- `parches/motor.patch`: arreglos del motor. Corrige una variable del espejo que se usaba sin inicializar y dos `assert` que cerraban el proceso al buscar caminos, hace que el número romano del espejo dependa de la semilla y no del reloj, y permite activar el dibujo solo cuando hace falta.
- `src/abadia_rl/`: el entorno de Python.

## Créditos y licencia

El motor es [VIGASOCO](https://github.com/luzbel/VigasocoSDL), de Manuel Abadía y el VIGASOCO Project Team, con el port a SDL de Luzbel y la adaptación para IA del proyecto [AbadIA](https://github.com/LaAbadIAdelCrimen). Su licencia **solo permite uso no comercial**, pide citar a los autores y prohíbe distribuirlo junto a los datos del juego. Por eso ni el motor ni los datos están en este repositorio.

La Abadía del Crimen es obra de Paco Menéndez y Juan Delcán.
