# Pipeline de datos incremental y acotado en memoria

**Estado:** etapas A, B, C y D implementadas y probadas en hardware real (2026-11-29). La etapa D usa una **muestra determinista con presupuesto de bytes** (`--max-train-bytes`), no un BPE exacto de corpus completo: el vocabulario resultante no es idéntico al que produciría el train completo. Con esa salvedad, el CLI ya no materializa el train para aprender merges ni para contar tokens; la codificación completa se hace por streaming. Medición reproducible en [STREAMING-RESULTS.md](STREAMING-RESULTS.md).

## 1. Problema real

El camino actual mantiene simultáneamente varias representaciones:

1. `read_utf8_file` lee el archivo entero como `String`.
2. `BpeTokenizer::encode` produce un `Vec<u32>` para cada split.
3. `TextDataLoader` conserva los vectores completos de tokens.
4. `make_sequences` crea un descriptor por secuencia.
5. `training_order` y `validation_order` crean permutaciones con un índice por secuencia.

El coste crece con el tamaño del corpus y con el número de secuencias. Cambiar solo el paso 1 no resuelve el problema.

También existe un segundo cuello de botella: `BpeTokenizer::train` materializa el corpus en `Vec<Vec<u32>>` y mantiene frecuencias globales de pares. El aprendizaje BPE actual no es incremental ni acotado en memoria. No debe confundirse el streaming de codificación con el streaming de entrenamiento del tokenizador.

## 2. Decisiones e invariantes

- Mantener el camino en memoria para fixtures y corpus pequeños; no romper la API existente por adelantado.
- El nuevo camino debe ser opt-in hasta superar pruebas de equivalencia, recuperación y rendimiento.
- Train, validation y test conservan cachés y manifiestos independientes.
- El tokenizador se aprende solo de train. La codificación de validation/test nunca actualiza vocabulario ni merges.
- Los batches mantienen el contrato actual `SequenceBatch` para que CPU y CUDA no conozcan el almacenamiento.
- No cargar el corpus ni el conjunto completo de IDs/índices en RAM.
- Un fallo durante la preparación nunca debe dejar una caché parcial presentada como válida.
- La reanudación debe comprobar que fuente, split, tokenizer, longitud de secuencia y versión de caché siguen coincidiendo.

## 3. Etapa A: codificación incremental exacta

`BpeTokenizer::encode_reader` lee desde `Read` y escribe IDs como u32 little-endian en un `Write`. Mantiene un solapamiento del tamaño del token más largo del vocabulario (y del token especial más largo) para que ni los merges BPE ni los tokens especiales se corten entre lecturas.

Invariante de equivalencia: para cualquier partición de lectura del mismo flujo de bytes, la secuencia de IDs debe ser idéntica a `encode(bytes)`. Las pruebas deben forzar límites de lectura de 1..N bytes, tokens especiales partidos y merges largos.

Esta etapa elimina la necesidad de tener una copia `String` completa al codificar, pero todavía no elimina la memoria del tokenizador ni implementa lectura de batches desde disco.

## 4. Etapa B: caché tokenizada por split

Formato binario versionado, append-only durante la construcción y publicado solo al finalizar:

- Cabecera con magic/version, ID del split, `seq_len`, tamaño de vocabulario e identidad del tokenizador.
- Metadatos de procedencia: ruta lógica, tamaño, modificación, checksum SHA-256 de fuente y tokenizador.
- IDs u32 little-endian agrupados en registros fijos de `seq_len + 1` tokens; el último token de cada registro es el target del último input.
- Contadores de tokens, secuencias y tokens descartados.
- Manifiesto separado que apunta a la generación completa.

La construcción escribe en un temporal único, vacía buffers y sincroniza el fichero, valida contadores y checksum, y publica el manifiesto atómicamente al final. Las cachés incompletas se ignoran o eliminan; nunca se reanudan como completas.

La generación de caché debe leer la fuente por chunks y pasarla por `encode_reader`. El constructor de registros debe conservar el token pendiente entre lecturas para no perder la ventana `seq_len + 1`.

No se aceptará una caché solo por ruta/tamaño/mtime: se requiere identidad de contenido y tokenizer. El SHA-256 debe calcularse en streaming; no se debe añadir una dependencia de ML para ello.

**Implementación efectiva:** en lugar de un manifiesto separado, cada caché es un único fichero autodescriptivo con cabecera de 256 bytes (magic `MGPTTC01`, versión, `seq_len`, vocabulario, fingerprints SHA-256 de fuente y tokenizador, checksum del payload y `tail_tokens`). El nombre del fichero deriva de fuente, tokenizador y `seq_len`. La publicación usa temporal + `fsync` + rename, y el conjunto caché+loader se publica atómicamente respecto a la reanudación.

### 4.1 Fuentes JSONL

JSONL se procesa como adaptador de importación dentro de la caché y el loader streaming existentes. La detección de formato sigue siendo por extensión (`.jsonl` o `.json`); el selector de texto es explícito y no se infiere.

- Dependencias de borde: `serde_json = 1.0.154` como parser y `serde = 1.0.229` para un visitor que rechaza claves duplicadas; ambas están fijadas en `Cargo.toml`/`Cargo.lock` y aisladas del núcleo.
- `gpt_train` requiere `--cache-dir` y `--jsonl-text-field`; `tokenizer_train` requiere `--jsonl-text-field`. El selector es un JSON Pointer RFC 6901, por ejemplo `/text` o `/message/content`.
- Cada línea debe contener un objeto JSON cuyo selector resuelva a una cadena. JSON inválido, claves duplicadas, UTF-8 inválido, campo ausente, tipo incorrecto y línea vacía fallan con split/ruta y número de línea.
- El límite máximo por registro es 8 MiB. Se aplica mientras se acumula cada línea, no después de cargar el archivo completo.
- Se conserva el orden de los registros y se añade un LF tras cada texto proyectado. No se descartan líneas vacías ni se normalizan campos.
- El SHA-256 y `source_bytes` siguen cubriendo los bytes JSONL originales. El nombre/identidad de caché incorpora versión del lector y selector, por lo que cambiar el campo invalida la caché y el estado reanudable.
- Train y validation conservan cachés independientes y usan el mismo tokenizer/pipeline existente. No se crea un segundo loader ni un formato de caché.
- `tokenizer_train` usa `JsonlTextReader` y puede muestrear el texto proyectado en dos pasadas con `--max-train-bytes`, sin cargar el corpus completo. Con presupuesto `0`, materializa el texto proyectado igual que el camino de texto plano.

Ejemplo de preparación BPE desde un campo anidado:

```bash
tokenizer_train --train-corpus train.jsonl --validation-corpus validation.jsonl \
  --jsonl-text-field /message/content --max-train-bytes 1048576 \
  --vocab-size 8000 --output tokenizer.bpe
```


## 5. Etapa C: cargador por bloques

Un cargador de disco lee registros de tamaño fijo y construye `SequenceBatch` directamente. El acceso a disco queda fuera de kernels y del modelo.

Para evitar una permutación de tamaño O(número de secuencias), el primer diseño usa dos niveles:

1. Particionar registros en bloques/shards contiguos de tamaño configurable (valor inicial a benchmark: 4096 secuencias).
2. Barajar el orden de bloques y barajar los índices dentro del bloque activo.

La RAM queda acotada por el bloque activo, sus índices y el orden de bloques, en lugar de todos los tokens y todos los índices. Validation se recorre secuencialmente y no se baraja.

El tamaño de bloque debe medirse: bloques pequeños empeoran el orden aleatorio y bloques grandes elevan RAM. El valor no es un contrato permanente.

## 6. Estado y recuperación

La versión siguiente del estado de entrenamiento debe incluir:

- versión del cargador y de la caché;
- fingerprints de train, validation y tokenizer;
- generación/manifiesto de cada caché;
- tamaño de bloque, orden de bloques, bloque actual y cursor;
- permutación/cursor del bloque activo;
- estado RNG completo;
- configuración de secuencia y batch.

No se serializará una permutación global de millones de muestras. La lectura de estados antiguos se mantiene mediante migración explícita; nunca se interpreta un checkpoint v1/v2 como si contuviera estado streaming.

La recuperación falla de forma explícita si una caché falta, cambió o no coincide con el checkpoint. No se continúa silenciosamente con datos distintos.

## 7. Etapa D: aprendizaje BPE escalable

El entrenamiento BPE actual sigue siendo el bloqueo para procesar el split train completo con RAM acotada. Hay dos rutas posibles y no deben mezclarse silenciosamente:

- **BPE externo exacto:** frecuencias globales y actualizaciones de merges mediante estructuras temporales en disco/external merge. Preserva el algoritmo actual, pero puede ser intensivo en I/O y requiere benchmarks.
- **Entrenamiento sobre muestra determinista:** presupuesto explícito de bytes/records tomado exclusivamente de train, con semilla y política registradas. Es más sencillo y acotado, pero el vocabulario resultante no es idéntico al BPE aprendido sobre el corpus completo.

No se cambiará el comportamiento por defecto ni se afirmará equivalencia hasta comparar ambos enfoques en corpus pequeños donde el resultado exacto sea verificable.

**Implementación efectiva (2026-11-29):** se eligió la muestra determinista. `--max-train-bytes N` toma 64 bloques equiespaciados del archivo, en orden, sin superar N bytes (se descartan caracteres UTF-8 incompletos en los bordes). El CLI imprime número de bloques, tamaño, paso y SHA-256 de la muestra. BPE aprende solo de esos bytes; la comprobación encode/decode cubre la muestra y validation, y el conteo de tokens del train completo se hace con `encode_reader` y un sink, sin retener IDs. Requiere splits oficiales y un presupuesto mínimo de 64 KiB. El valor por defecto sigue siendo 0 (corpus completo en memoria), así que la ruta acotada es opt-in.

## 8. Plan de implementación y puertas de calidad

1. [x] Verificar `encode_reader` contra `encode` en particiones adversariales y CI.
2. [x] Añadir checksum SHA-256 incremental con vectores de prueba estándar.
3. [x] Implementar formato y constructor atómico de caché tokenizada.
4. [x] Implementar lectura de registros y cargador por bloques.
5. [x] Integrar cargador en CPU/CUDA manteniendo `SequenceBatch`.
6. [x] Versionar checkpoint y probar reanudación exacta en mitad de un bloque y entre bloques.
7. [x] Resolver el entrenamiento BPE acotado en memoria mediante muestra determinista explícita (`--max-train-bytes`).
8. [x] Medir RSS, tiempo de preparación y tokens/s con un recorte determinista de train (64 MiB).
9. [x] Ejecutar TinyStories oficial completo (1,92 GB, 584,8 M tokens en caché, 30 pasos CUDA) con pico de RSS acotado en 538,2 MiB; ver [STREAMING-RESULTS.md](STREAMING-RESULTS.md).

### Pruebas obligatorias

- Equivalencia byte a byte de `encode_reader` y `encode`.
- Tokens especiales y merges atravesando límites de lectura.
- Registros que atraviesan límites de chunk.
- Caché truncada, checksum incorrecto y manifiesto ausente.
- Dos splits con contenidos distintos y sin contaminación cruzada.
- Orden determinista para misma semilla; orden diferente para semillas distintas.
- Reanudación que produce los mismos batches que ejecución continua.
- Lectura de checkpoint antiguo sin reinterpretación del formato.
- Error de disco lleno/escritura fallida sin publicar una caché válida.
- Benchmarks de RSS y throughput, sin asumir que streaming será automáticamente más rápido.
- Muestra BPE determinista, dentro del presupuesto, válida en UTF-8 y con hash estable.
- JSONL: equivalencia de batches con el texto concatenado, escapes, registros inválidos sin publicar caché y fingerprint sobre el archivo crudo.
- Presupuesto cero, presupuesto menor que 64 KiB y uso con `--corpus` legacy rechazados.

## 9. Lo que no se hará en esta etapa

- No introducir Python, PyTorch, Transformers ni frameworks de entrenamiento.
- No añadir Parquet/Arrow antes de tener el pipeline de texto robusto.
- No alterar kernels CUDA ni el contrato `SequenceBatch`.
- No cambiar el BPE actual sin pruebas de equivalencia o una opción de muestreo explícita.
- No lanzar el corpus oficial de 1,92 GB como entrenamiento completo hasta superar las puertas de memoria y recuperación.
