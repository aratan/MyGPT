# Contrato de datasets y pipeline de importación

**Estado:** contrato aprobado como base; texto plano y JSONL implementados en `gpt_train` y `tokenizer_train`. El manifiesto persistente de dataset/split sigue pendiente.  
**Fecha:** 2026-11-30  
**Ámbito:** MyGPT Rust, independiente del modelo GPT y del backend CPU/CUDA.

## 1. Decisión arquitectónica

El entrenamiento no debe conocer el formato original del dataset. Debe recibir batches de tokens/secuencias ya preparados. La frontera de datos termina antes del modelo:

`Fuente → lector → normalización → tokenizador → secuencias/batches → sampler → entrenamiento/evaluación`

Se conservan los componentes existentes:
- `SequenceBatch` es el contrato actual que consume el entrenamiento.
- `SequenceLoader` selecciona loader en memoria o streaming.
- `TextDataLoader` sirve para corpus pequeños.
- `StreamingDataLoader` consume cachés tokenizadas por split y bloques.
- `BpeTokenizer` sigue siendo el primer tokenizador.

No se introduce todavía una jerarquía genérica de traits ni un tipo dinámico universal de `Sample`. El adaptador JSONL ya es el segundo formato real y comparte el pipeline de caché/tokenización. No se introduce una jerarquía genérica de traits: solo se generalizará si un tercer formato lo exige.

## 2. Contrato persistente

El manifiesto describe los datos originales y cómo se transforman. No contiene el dataset ni modifica sus archivos.

### DatasetManifest (propuesta)

| Campo | Tipo conceptual | Regla |
|---|---|---|
| `format_version` | entero | Versión del esquema del manifiesto |
| `dataset_id` | string | Identificador estable elegido por el usuario |
| `revision` | string | Commit, versión o snapshot de origen; obligatorio para datasets versionados |
| `source` | URI/string | URL o referencia local del origen |
| `license` | string | Identificador o texto de licencia; no asumir permisos |
| `splits` | lista de SplitDescriptor | Conservar nombres y roles originales |
| `preprocessing` | descriptor versionado | Configuración explícita, no código arbitrario |
| `created_at` | timestamp UTC | Momento de captura del manifiesto |

### SplitDescriptor (propuesta)

| Campo | Tipo conceptual | Regla |
|---|---|---|
| `name` | string | Nombre original: train, validation, test u otro |
| `role` | enum | train / validation / test / auxiliary |
| `path` | ruta relativa | Debe permanecer dentro del directorio del dataset |
| `size_bytes` | u64 | Tamaño observado |
| `sha256` | 32 bytes / hex | Hash del archivo original |
| `record_count` | opcional u64 | Nulo si no se ha contado |
| `encoding` | string | UTF-8 para los primeros adaptadores |

No se aceptan rutas absolutas dentro del manifiesto portable. Al resolver rutas, rechazar escapes del directorio raíz. Los datos originales son inmutables: cachés y normalizaciones se guardan en un directorio derivado, nunca sobre la fuente.

## 3. Separación de responsabilidades

1. **Importación:** resuelve el origen y valida que los archivos existan, sean legibles y estén dentro del conjunto de formatos admitidos.
2. **Identidad/procedencia:** calcula SHA-256 de cada split, registra revisión y licencia.
3. **Lectura:** entrega registros incrementales; no decide el split ni el objetivo del modelo.
4. **Normalización:** transforma solo con reglas declaradas y versionadas. No elimina campos ni corrige datos silenciosamente.
5. **Tokenización:** recibe bytes/texto del campo configurado. Cada tokenizer declara identidad, versión, vocabulario y tokens especiales.
6. **Secuenciación/batching:** convierte IDs en el `SequenceBatch` actual, con máscara y recuento real de tokens.
7. **Muestreo:** baraja únicamente el split de entrenamiento; validation/test mantienen orden determinista por defecto.
8. **Evaluación:** consume validation/test sin incorporarlos a entrenamiento ni a aprendizaje de merges del tokenizer.

El dataset no depende de GPT, de dimensiones del modelo ni de CUDA. El tokenizador tampoco debe depender del backend de dispositivo.

## 4. Adaptadores y formatos

| Formato | Estado | Primera decisión |
|---|---|---|
| Texto UTF-8 plano | Implementado | Un archivo por split; BPE propio; memoria o caché streaming |
| JSONL UTF-8 | Implementado en `gpt_train` streaming | `serde_json`, selector JSON Pointer explícito, límite 8 MiB y caché por split |
| CSV | Diferido | Solo si hay un dataset real que lo requiera; definir dialecto/codificación antes |
| Parquet / Arrow | Diferido | Evaluar tamaño, acceso columnar y coste de dependencias Rust antes de elegir |
| Hugging Face Datasets | Parcial por exportación | Consumir archivos exportados soportados; no depender del runtime Python |
| Imagen/audio/video | Fuera del primer alcance | Diseñar un descriptor multimodal cuando exista un consumidor concreto |

### JSONL: reglas implementadas

- Detección por extensión `.jsonl` o `.json`; el selector se configura explícitamente mediante `--jsonl-text-field`.
- El selector usa JSON Pointer RFC 6901, por ejemplo `/text` o `/message/content`.
- Cada línea debe contener un objeto JSON válido y el valor seleccionado debe ser una cadena UTF-8.
- Las líneas vacías, objetos JSON inválidos, campos ausentes, tipos incorrectos, UTF-8 inválido y registros de más de 8 MiB producen error con split/ruta y línea; no se omiten registros. La CLI requiere `--cache-dir` para esta ruta.
- Se conserva el orden y se añade un LF entre registros proyectados.
- El parser es `serde_json 1.0.154`, aislado en `src/import/jsonl.rs`; no hay parser JSON propio.
- El fingerprint SHA-256 cubre los bytes originales. La identidad de caché incorpora la versión del lector y el JSON Pointer, invalidándose al cambiar cualquiera de ellos.
- JSONL usa el mismo `build_cache`, `RecordSink`, `AtomicFile` y `StreamingDataLoader`; no hay loader ni formato duplicado.
- `gpt_train` y `tokenizer_train` reutilizan `JsonlTextSelector`/`JsonlTextReader`; no hay parser paralelo.
- `tokenizer_train` admite `--max-train-bytes` mediante dos pasadas sobre el flujo proyectado, con memoria acotada al presupuesto y a una línea. Con presupuesto `0`, materializa el texto extraído igual que el camino de texto plano.

## 5. Splits y prevención de fugas

- Los splits oficiales se preservan como unidades independientes; nunca se vuelven a dividir automáticamente si el manifiesto ya declara train/validation/test.
- `train` es la única fuente para entrenar BPE y modelo.
- `validation` sirve para selección de hiperparámetros y evaluación durante el desarrollo; no se usa para aprender merges ni actualizar pesos.
- `test` queda reservado para evaluación final y no guía decisiones iterativas.
- Los nombres y roles se guardan en el manifiesto y en metadatos de ejecución.
- Rechazar que train y validation sean el mismo archivo, symlink o hardlink. La verificación de identidad también compara SHA-256, no solo rutas.
- No inferir que dos archivos son distintos porque sus nombres difieran.
- El modo legacy `--corpus` sigue disponible para experimentos que necesitan un split interno, pero nunca sustituye a los splits oficiales cuando existen.

## 6. Identidad y reproducibilidad

La identidad lógica de un dataset es la combinación de:
- identificador y revisión del origen;
- nombre/rol de cada split;
- SHA-256 y tamaño de cada archivo fuente;
- versión del lector y del esquema;
- configuración/version de normalización;
- identidad y SHA-256 del tokenizer;
- parámetros de secuenciación (contexto, stride y política de truncado).

Cada entrenamiento debe poder registrar además semilla, batch, acumulación, modelo, precisión, dispositivo, versión del código y argumentos CLI. Los fingerprints de los archivos fuente detectan reemplazos conservando ruta y tamaño.

El estado de entrenamiento v4 ya guarda SHA-256 de train, validation y tokenizer en modo memoria. Streaming ya registra esos hashes en `CacheIdentity`. Los estados legacy v1-v3 se pueden leer, pero no restauran cursores del loader en memoria sin identidad de contenido.

## 7. Streaming y memoria

El loader en memoria conserva tokens y descriptores de todas las secuencias; no es apropiado para corpus que excedan la RAM disponible.

El pipeline streaming actual:
- valida UTF-8 de forma incremental y calcula SHA-256 de la fuente;
- codifica con `BpeTokenizer::encode_reader`;
- publica una caché tokenizada por split con cabecera versionada, checksum y escritura atómica;
- lee bloques contiguos y mantiene en RAM solo el bloque activo y sus permutaciones;
- valida identidad de fuente/tokenizer/caché al reanudar.

Las cachés son derivadas y reconstruibles. Nunca son la fuente de verdad ni sustituyen el manifiesto. El tamaño de bloque y el contexto deben quedar registrados. Una caché corrupta u obsoleta se rechaza y reconstruye; no se reutiliza por coincidencia de nombre o tamaño.

Aprendizaje BPE de corpus grandes es una decisión distinta del streaming del entrenamiento. El modo actual de muestra determinista acotada por bytes es explícito y no equivale a aprender merges del corpus completo. No presentarlo como BPE exacto de todo el dataset.

## 8. Errores y fallos

Las capas deben distinguir, al menos, estos fallos:
- origen no encontrado / sin permisos / ruta fuera del directorio;
- formato no soportado;
- UTF-8 inválido;
- registro JSON inválido, con línea;
- campo requerido ausente o tipo incorrecto;
- split vacío o insuficiente para generar secuencias;
- train/validation duplicados;
- checksum o fingerprint distinto;
- tokenizer incompatible;
- caché corrupta, versión desconocida o escritura interrumpida;
- configuración de preprocesamiento desconocida.

No convertir errores de formato en registros vacíos ni continuar descartando muestras sin contabilizarlas. Los errores recuperables deben informar si se reconstruyó una caché; los errores de integridad deben detener la operación.

## 9. Plan de implementación por etapas

1. **Manifiesto y validación:** parser/serialización versionada del descriptor, hashes y validación de rutas. Sin alterar el entrenamiento.
2. **JSONL mínimo:** **implementado en `gpt_train` streaming**; selector configurable, límites por línea y fixtures negativos.
3. **Normalización versionada:** solo operaciones explícitas y reproducibles; no añadir limpieza automática genérica.
4. **Integración con tokenizer:** JSONL conecta con BPE y caché streaming; `tokenizer_train` aún necesita el adaptador para preparar vocabularios directamente desde JSONL.
5. **Pruebas de aislamiento:** asegurar que train alimenta el tokenizer/modelo y validation/test solo evaluación.
6. **Matriz de rendimiento:** comparar memoria y streaming en el mismo fixture y medir RSS/throughput antes de ampliar formatos.

Cada etapa debe aterrizar en PR independiente, sin implementar todos los formatos en una sola modificación.

## 10. Matriz de pruebas mínima

| Caso | Resultado esperado |
|---|---|
| Manifiesto válido con tres splits | Se conservan nombre y rol |
| Ruta relativa que escapa del root | Rechazo |
| Hash distinto al manifiesto | Rechazo o regeneración explícita de caché |
| Train y validation misma ruta/symlink/hardlink | Rechazo |
| JSONL con línea inválida | Error con número de línea |
| JSONL sin campo configurado | Error; no omitir silenciosamente |
| Corpus vacío o corto | Error explícito antes del entrenamiento |
| Mismo origen y configuración | Misma identidad/cache reutilizable |
| Cambio de normalización o tokenizer | Invalida caché |
| Validation/test | No actualizan tokenizer ni pesos |
| Lectura streaming | Memoria acotada al buffer/bloque configurado |
| Interrupción al publicar caché | No deja una caché parcial considerada válida |

## 11. No objetivos

- No implementar Parquet, Arrow, audio, imagen o video en esta etapa.
- No introducir una jerarquía de traits genérica antes de tener dos adaptadores reales.
- No acoplar manifests a GPT ni a CUDA.
- No modificar los archivos fuente ni versionar datasets grandes en Git.
- No prometer compatibilidad con Hugging Face por el mero hecho de aceptar JSONL.
- No asumir que cambiar tokenizer conserva la compatibilidad de embeddings y pesos.

## 12. Estado actual y siguiente decisión

Implementado: texto UTF-8, splits explícitos, guardas contra archivos duplicados, BPE propio, caché streaming por split, loader por bloques, fingerprints SHA-256 y lector JSONL para `gpt_train`. No implementado: manifiesto persistente común, JSONL directo en `tokenizer_train` y normalización genérica versionada.

**Siguiente paso recomendado:** diseñar el manifiesto persistente de dataset/split (procedencia, licencia, revisión, esquema y hashes). Los dos CLIs ya consumen el mismo adaptador JSONL; no reimplementar esa ruta ni tocar GPT/CUDA.
