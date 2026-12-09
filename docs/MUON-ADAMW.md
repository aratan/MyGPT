# Muon + AdamW híbrido en MyGPT

**Estado:** API CPU implementada en src/muon.rs; todavía no integrada en gpt_train, checkpoints transaccionales ni CUDA. No es aún una opción de entrenamiento de producción.

## Reparto de parámetros

- **Muon:** matrices 2D internas de bloques Transformer seleccionadas por nombre: proyección de salida de atención y proyecciones MLP (gate/up/down SwiGLU o fc1/fc2 legacy).
- **AdamW:** embeddings, LayerNorm, proyecciones Q/K/V, cabeza de vocabulario y parámetros no asignados a Muon.
- La máscara de AdamW impide que una matriz reciba ambos updates.

Esta partición es conservadora. La referencia a una partición tipo Qwen es orientación de diseño; no implica equivalencia exacta con una versión concreta de Qwen ni que todos sus hiperparámetros estén reproducidos.

## Estado y memoria

- AdamW guarda primer y segundo momento para sus parámetros activos.
- Muon guarda un buffer de momentum por matriz asignada, aplica Nesterov opcional y ortogonalización Newton–Schulz.
- En las matrices asignadas, el estado persistente de Muon es un buffer por peso, frente a dos buffers en AdamW.
- No se reduce memoria de pesos, gradientes ni activaciones. La ortogonalización usa matrices temporales y puede elevar la memoria pico de un paso.
- No se publicará una cifra de ahorro global hasta medir RSS/VRAM pico, estado persistente, tiempo por paso y calidad bajo una configuración fija.

## Formato y limitaciones

- AdamW incorpora estado v2 con máscara de parámetros y conserva lectura v1.
- Muon tiene su propio formato versionado con estado AdamW + momentum Muon y validación de dimensiones/asignación.
- El bundle transaccional de entrenamiento aún no distingue AdamW frente a MuonAdamW. No reanudar un entrenamiento híbrido mediante el espejo AdamW: se perdería el momentum Muon.
- gpt_train todavía instancia AdamW directamente. --optimizer muon-adamw no está disponible.
- CUDA no tiene una implementación Muon equivalente ni una ruta híbrida.
- El paso híbrido prepara primero todos los updates Muon (momentum siguiente, ortogonalización y pesos resultantes), valida finitud/dimensiones y solo entonces ejecuta AdamW y confirma los buffers Muon. Los errores detectables antes del commit no modifican pesos ni estados. Se añadió una prueba de regresión que verifica que un paso rechazado deja intactos el estado del optimizador y los parámetros válidos.

## Secuencia de integración

1. Integrar MuonAdamW en el bucle CPU de gpt_train y añadir selección explícita del optimizador, conservando el modo AdamW histórico.
2. Introducir un enum de optimizador y un formato de estado discriminado en el bundle transaccional; preservar lectura de checkpoints AdamW históricos.
3. Añadir --optimizer adamw|muon-adamw, hiperparámetros explícitos y restauración fiel del estado híbrido.
4. Añadir tests de reanudación tras interrupción, rechazo de inventarios incompatibles y equivalencia de un paso frente a actualizaciones de referencia.
5. Medir CPU con perfiles pequeños y medianos, matrices rectangulares y datasets reproducibles.
6. Solo después, portar Muon a CUDA reutilizando runtime y kernels existentes; validación física RTX 4060 en último lugar.
