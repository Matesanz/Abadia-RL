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

## Acciones y observaciones

Se cambian sin tocar el entorno:

- **Acciones** (`acciones=`): por defecto, las 9 de `Accion`: nada, avanzar, girar a cada lado, mover a Adso, dejar objeto, Q+R, sí y no. Cada una dura 2 frames, lo que tarda Guillermo en avanzar una casilla. Un giro siempre es de 90°.
- **Observaciones** (`observador=`): por defecto, `ObservadorVisible`, explicado abajo. `ObservadorImagen` da la pantalla en grises. Para otra, escribe una clase con `espacio`, `necesita_imagen` y `observa()`.
- **Recompensas** (`recompensas=`): los pesos de `Recompensas`: progreso de la misión, obsequium, pantallas nuevas, fracaso y final.

`ObservadorVisible` da solo lo que un jugador puede ver:

- `casillas`, dos datos por casilla: el suelo respecto a Guillermo (llano, sube o baja un escalón, o bloqueado) y quién la ocupa (nadie, Adso u otro personaje). Es una ventana de 15×15 centrada en Guillermo y girada para que siempre mire hacia arriba. Con `ObservadorVisible(ventana=21)` cambia de tamaño, y con `ventana=None` es la sala entera, de 24×24 y sin girar.
- `estado`, 169 números: Guillermo, los objetos que llevan él y Adso, día, momento, obsequium, planta, la última frase dicha, el número romano del pergamino una vez leído, y los personajes y objetos que están en la pantalla. El reparto exacto está en `observaciones.py`.
  Con `ObservadorVisible(frases="significado")` la frase no va como un número entre 57, sino como su tipo, lugar y objeto (18 números), y `estado` mide 130. La clasificación está en `frases.py`.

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
