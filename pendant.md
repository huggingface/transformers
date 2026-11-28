# Lightformer · cobertura y modelos pendientes

Seguimiento del recorrido de texto con pesos originales de Hugging Face, desde la tokenización hasta la generación greedy en FP32. Los checkpoints de referencia son `Xenova/llama2.c-stories15M`, `HuggingFaceTB/SmolLM2-135M` y `Qwen/Qwen3.5-0.8B`. Los tres coinciden con Transformers en CPU y CUDA para los casos documentados. HIP compila para `gfx1030` y sigue pendiente de ejecución en AMD. [Revisiones, dispositivos y pruebas](native/README.md#generate-text-on-nvidia-or-amd-gpus)

## Componentes disponibles

| Ruta | Qué tenemos |
| --- | --- |
| Entrada y salida compartidas | Lector safetensors de archivo único o shards indexados, tokenización BPE para los perfiles comprobados, embeddings, proyección al vocabulario con pesos compartidos o independientes, selección greedy y parada por EOS. [Carga](native/src/transformers/core_model_loading.c) · [Tokenización](native/src/transformers/tokenization_bpe.c) · [Generación](native/src/transformers/generation/utils.c) |
| Decodificador Llama | RMSNorm, proyecciones Q/K/V y de salida, RoPE estándar, atención causal con caché KV, MLP con compuerta SiLU y conexiones residuales. El número de cabezas de consulta y KV se lee de la configuración. [Decodificador](native/src/transformers/modeling_utils.c) · [Atención](native/src/transformers/modeling_layers.c) |
| Decodificador de texto Qwen3.5 | Reutiliza las proyecciones, el MLP y la caché KV. Añade RMSNorm con escala `1 + peso`, normalización Q/K, RoPE parcial y compuerta de salida en las capas de atención completa. Las capas Gated DeltaNet mantienen su propio historial de convolución y estado recurrente. [Atención completa](native/src/transformers/modeling_layers.c) · [Gated DeltaNet](native/src/transformers/models/qwen3_5/modeling_qwen3_5.c) |

## Seis checkpoints pendientes, en orden de incorporación

Para los seis queda pendiente la prueba con sus pesos reales en **CPU, CUDA e HIP**. La configuración indica qué componentes reutilizar. La columna final identifica la comprobación que aporta cada incorporación o la funcionalidad adicional que requiere.

| Checkpoint y configuración de referencia | Componentes que ya tenemos | Qué queda por cerrar |
| --- | --- | --- |
| [HuggingFaceTB/SmolLM2-360M](https://huggingface.co/HuggingFaceTB/SmolLM2-360M/blob/f8027fd0eaeea54caa13c31d31b9fdc459c38b49/config.json) | Decodificador Llama, atención agrupada (GQA), embeddings compartidos con la salida. | Verificar proyecciones y caché con 15 cabezas de consulta y 5 KV durante varios pasos. |
| [HuggingFaceTB/SmolLM2-135M-Instruct](https://huggingface.co/HuggingFaceTB/SmolLM2-135M-Instruct/blob/12fd25f77366fa6b3b4b768ec3050bf629380bac/config.json) | Decodificador del 135M, BPE y parada por EOS configurable. | Comparar tokens especiales y parada con los pesos Instruct. Para admitir mensajes de chat falta aplicar y probar la plantilla del checkpoint. |
| [TinyLlama/TinyLlama-1.1B-intermediate-step-1431k-3T](https://huggingface.co/TinyLlama/TinyLlama-1.1B-intermediate-step-1431k-3T/blob/59f6f375b26bde864a6ca194a9a3044570490064/config.json) | Llama con GQA, carga de embeddings y de `lm_head.weight` independientes. | Comprobar ambos tensores con pesos reales, atención con 32 cabezas de consulta y 4 KV, y tokenización de acentos y espacios repetidos. |
| [Qwen/Qwen3.5-0.8B-Base](https://huggingface.co/Qwen/Qwen3.5-0.8B-Base/blob/dc7cdfe2ee4154fa7e30f5b51ca41bfa40174e68/config.json) | Decodificador híbrido del 0.8B, convolución causal, Gated DeltaNet y atención completa. | Validar con los pesos Base que el historial de convolución, el estado recurrente y la caché KV se conservan del prompt al último token. |
| [HuggingFaceTB/SmolLM2-1.7B](https://huggingface.co/HuggingFaceTB/SmolLM2-1.7B/blob/effd688a12921b4cc83e3312b6feb579f70f9c71/config.json) | Llama con RoPE configurable y atención con una cabeza KV por cabeza de consulta (MHA). | Probar las 32 cabezas de consulta y 32 KV con estos pesos y registrar la memoria necesaria en FP32 para el contexto ensayado. |
| [Qwen/Qwen3.5-2B](https://huggingface.co/Qwen/Qwen3.5-2B/blob/15852e8c16360a2fea060d615a32b45270f8a8fc/config.json) | Gated DeltaNet, atención completa, normalización y proyecciones del decodificador Qwen3.5. | Validar dimensiones y estados con ancho oculto 2048, comparar la generación y registrar el consumo de memoria. |

**Componentes pendientes de alcance más amplio.** Para entrada multimodal en Qwen3.5 faltan el procesamiento de imágenes o vídeo, el codificador visual y la integración de sus representaciones en la secuencia. Para repartir cualquiera de estos modelos entre CPU y GPU falta el offloading por capas. La generación de texto actual mantiene el decodificador completo en el dispositivo elegido.

## Cuándo marcar un checkpoint como verificado

Registrar por separado la revisión exacta de los pesos, el backend y el dispositivo. Comparar con Transformers los IDs del prompt, los IDs generados y el texto decodificado en los tres prompts documentados, con hasta 16 tokens nuevos. Ejecutar también las pruebas de EOS y límite de contexto. Al incorporar un checkpoint, repetir la regresión de los anteriores. [Comparación con Transformers](native/tests/check_generation.py) · [Pruebas de generación](native/tests/test_generate_cli.py) · [Comandos reproducibles](native/README.md#generate-text-on-nvidia-or-amd-gpus)
