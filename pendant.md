# Lightformer · cobertura y modelos pendientes

Seguimiento del recorrido de texto con pesos originales de Hugging Face, desde la tokenización hasta la generación greedy en FP32. Los checkpoints de referencia son `Xenova/llama2.c-stories15M`, `HuggingFaceTB/SmolLM2-135M` y `Qwen/Qwen3.5-0.8B`. Los tres coinciden con Transformers en CPU y CUDA para los casos documentados. HIP compila para `gfx1030` y sigue pendiente de ejecución en AMD. [Revisiones, dispositivos y pruebas](native/README.md#generate-text-on-nvidia-or-amd-gpus)

## Componentes disponibles

| Ruta | Qué tenemos |
| --- | --- |
| Entrada y salida compartidas | Lector safetensors de archivo único o shards indexados, tokenización BPE para los perfiles comprobados, embeddings, proyección al vocabulario con pesos compartidos o independientes, selección greedy y parada por EOS. [Carga](native/src/transformers/core_model_loading.c) · [Tokenización](native/src/transformers/tokenization_bpe.c) · [Generación](native/src/transformers/generation/utils.c) |
| Decodificador Llama | RMSNorm, proyecciones Q/K/V y de salida, RoPE estándar, atención causal con caché KV, MLP con compuerta SiLU y conexiones residuales. El número de cabezas de consulta y KV se lee de la configuración. [Decodificador](native/src/transformers/modeling_utils.c) · [Atención](native/src/transformers/modeling_layers.c) |
| Decodificador de texto Qwen3.5 | Reutiliza las proyecciones, el MLP y la caché KV. Añade RMSNorm con escala `1 + peso`, normalización Q/K, RoPE parcial y compuerta de salida en las capas de atención completa. Las capas Gated DeltaNet mantienen su propio historial de convolución y estado recurrente. [Atención completa](native/src/transformers/modeling_layers.c) · [Gated DeltaNet](native/src/transformers/models/qwen3_5/modeling_qwen3_5.c) |

## Seis checkpoints incorporados al recorrido de texto

Cada fila pasó los tres prompts de referencia en CPU y CUDA (RTX 4070 Ti). En cada ejecución coincidieron los IDs del prompt, todos los IDs generados y el texto decodificado. HIP sigue pendiente de ejecución en hardware AMD para las seis filas.

| Checkpoint y configuración de referencia | Componentes que ya tenemos | Qué se comprobó con los pesos originales |
| --- | --- | --- |
| [HuggingFaceTB/SmolLM2-360M](https://huggingface.co/HuggingFaceTB/SmolLM2-360M/blob/f8027fd0eaeea54caa13c31d31b9fdc459c38b49/config.json) | Decodificador Llama, atención agrupada (GQA), embeddings compartidos con la salida. | Generación con pesos BF16 y caché para 15 cabezas de consulta y 5 KV. |
| [HuggingFaceTB/SmolLM2-135M-Instruct](https://huggingface.co/HuggingFaceTB/SmolLM2-135M-Instruct/blob/12fd25f77366fa6b3b4b768ec3050bf629380bac/config.json) | Decodificador del 135M, BPE y parada por EOS configurable. | Pesos BF16. Un prompt adicional con la plantilla oficial renderizada por Transformers produjo `2 + 2 = 4` y EOS (ID 2) en el octavo token en ambos backends. El CLI recibe el prompt ya formateado. |
| [TinyLlama/TinyLlama-1.1B-intermediate-step-1431k-3T](https://huggingface.co/TinyLlama/TinyLlama-1.1B-intermediate-step-1431k-3T/blob/59f6f375b26bde864a6ca194a9a3044570490064/config.json) | Llama con GQA, carga de embeddings y de `lm_head.weight` independientes. | Dos tensores FP32 independientes de forma `[32000, 2048]`. Coincidencia de tokenización y generación con 32 cabezas de consulta y 4 KV, incluidos acentos y espacios repetidos. |
| [Qwen/Qwen3.5-0.8B-Base](https://huggingface.co/Qwen/Qwen3.5-0.8B-Base/blob/dc7cdfe2ee4154fa7e30f5b51ca41bfa40174e68/config.json) | Decodificador híbrido del 0.8B, convolución causal, Gated DeltaNet y atención completa. | Decodificación incremental con los pesos Base (BF16 y FP32 en el decodificador), historial de convolución, estado recurrente y caché KV. |
| [HuggingFaceTB/SmolLM2-1.7B](https://huggingface.co/HuggingFaceTB/SmolLM2-1.7B/blob/effd688a12921b4cc83e3312b6feb579f70f9c71/config.json) | Llama con RoPE configurable y atención con una cabeza KV por cabeza de consulta (MHA). | Pesos BF16 promovidos a FP32 y generación con las 32 cabezas de consulta y 32 KV. |
| [Qwen/Qwen3.5-2B](https://huggingface.co/Qwen/Qwen3.5-2B/blob/15852e8c16360a2fea060d615a32b45270f8a8fc/config.json) | Gated DeltaNet, atención completa, normalización y proyecciones del decodificador Qwen3.5. | Ancho oculto 2048, pesos BF16 y FP32 del decodificador, proyecciones y estados de las capas híbridas durante la generación. |

## Integridad de los pesos y memoria

Se verificaron pesos, configuración, índice de shards y archivos de tokenización contra la revisión enlazada de cada repositorio. El verificador compara los archivos LFS mediante SHA-256 y los demás mediante su identificador de blob Git. Los seis checkpoints tienen un archivo de pesos cada uno. [Verificador](native/tests/verify_checkpoint.py) · [Comandos](native/README.md#reproduce-a-pinned-checkpoint-comparison)

| Checkpoint | SHA-256 del archivo de pesos |
| --- | --- |
| SmolLM2-360M | `7aaff6661428bed033abba9522bec81938678642cca3181fe752b6ca9e1e540f` |
| SmolLM2-135M-Instruct | `5af571cbf074e6d21a03528d2330792e532ca608f24ac70a143f6b369968ab8c` |
| TinyLlama-1.1B-intermediate-step-1431k-3T | `9dc1c1a8c6b29e153dea7aaf2ed6c4d242163489add0e7c14c23889745437be4` |
| Qwen3.5-0.8B-Base | `c2b1e5a17d9c1e27685d92ed9b382911ebb99955ecd89052d1721241adfbab6c` |
| SmolLM2-1.7B | `1193528982f4ac0c0b707ce36fd7dc03a0ef6f3e1a432deb886dce2e90c300c0` |
| Qwen3.5-2B | `aa33250c4fc64891ddfaba3a314fd9542ea371843c387178b425fbcc5ed680b1` |

Máximos observados durante los tres prompts con hasta 16 tokens nuevos. RAM corresponde a la marca máxima de memoria residente del proceso CPU. VRAM corresponde al uso total de la tarjeta informado por `nvidia-smi`, incluido el escritorio. Muestreo aproximado cada 250 ms.

| Modelo | RAM del ejecutable CPU | VRAM total observada |
| --- | ---: | ---: |
| SmolLM2-1.7B | 6.40 GiB | 8.32 GiB |
| Qwen3.5-2B | 7.08 GiB | 8.97 GiB |

**Componentes pendientes de alcance más amplio.** Para entrada multimodal en Qwen3.5 faltan el procesamiento de imágenes o vídeo, el codificador visual y la integración de sus representaciones en la secuencia. Para repartir cualquiera de estos modelos entre CPU y GPU falta el offloading por capas. La generación de texto actual mantiene el decodificador completo en el dispositivo elegido.

## Cuándo marcar un checkpoint como verificado

Registrar por separado la revisión exacta de los pesos, el backend y el dispositivo. Comparar con Transformers los IDs del prompt, los IDs generados y el texto decodificado en los tres prompts documentados, con hasta 16 tokens nuevos. Ejecutar también las pruebas de EOS y límite de contexto. Al incorporar un checkpoint, repetir la regresión de los anteriores. [Comparación con Transformers](native/tests/check_generation.py) · [Pruebas de generación](native/tests/test_generate_cli.py) · [Comandos reproducibles](native/README.md#generate-text-on-nvidia-or-amd-gpus)
